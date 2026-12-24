"""Track 2 & Track 3: MAESTRO-6/8/10 Multimodal Evaluation & DTU->MAESTRO Transfer.

Rebuilt strictly around verified repository components (`GEMINI.md` Section 5):
  - Model (MAESTRO tracks): `s64.build_h1b_model` (`ref_c`, `direction="centred"`, `norm_mode="group"`,
    `SegmentedCouplingHead`, `n_segments=5`, `audio_n_bands=8`) — the exact architecture that
    delivers +17..18 pp over chance on 4-speaker and +17+ pp on 2-speaker MAESTRO.
  - Fast VRAM training: `s80._fast_pure_coupling_forward`, `s80._make_fused_adamw`,
    `s80._run_jobs_lockfree`, `s80.verify_disjoint_indices`, `s80.compute_4way_and_2way_metrics`
    across all available GPUs with multiple CUDA streams (`--streams-per-gpu 2`).
  - Verified Mode-B inputs (zero `.flac` downloads, zero CPU Gammatone extraction):
      * `b2_packed_8000.npz` (`(8000, 4, 640, 8)` audio + 6-ch CAR reference EEG)
      * `stage3_6_oof_predictions.npz` (true `y_all`, `subjects`, `trial_ids`)
      * `stage3_8_gaze_cache.npz` + `imu_seq_64hz_v1.npz` (synchronized Gaze/IMU sequences)
      * Window-contained `equalize_modulation_4_8_hz` + `quantile_match_multiband_candidates`
        across all 4 candidate speakers so negative controls stay at chance (4-way ~25%, 2-way ~50%).
  - Physical MAESTRO-10 EEG extraction (when HF access is available):
      * Prefetches ONLY `["metadata/trials.csv", "data/eeg/**", "media/timing/**"]`.
      * Orders trials strictly via `metadata/trials.csv` (`kind == "main"`, 100 rows x 16 subjects = 1,600 trials)
        and hard-asserts 1-to-1 `(subject, attended_speaker - 1)` parity against `oof_predictions.npz`.
      * Maps timestamps via `map_eeg_to_unix` + `parse_timing_json`, applies 0.5 s pre-anchor warmup
        and `StatefulCausalEEGPreprocessor(..., ref_mode="external_mastoid", ref_channels=("M1", "M2"),
        norm_mode="rolling_30s")`, finalizing 5 windows at `(640, 960, 1280, 1600, 1920)`.
      * Hard-asserts Pearson r >= 0.85 between 6-ch CAR of `eeg_10[:50, :, MAESTRO_6]` and `b2_eeg_ref[:50]`.
  - Never fabricates missing electrodes (TP7/TP8/FT7/FT8/C5/C6) or passes M1/M2 as model channels:
      * MAESTRO_6 : FC5, T7, CP5 | FC6, T8, CP6
      * MAESTRO_8 : FC5, T7, CP5, P7 | FC6, T8, CP6, P8
      * MAESTRO_10: F7, FC5, T7, CP5, P7 | F8, FC6, T8, CP6, P8
  - Track 3 (`MAESTRO_6_DTU_TRANSFER`):
      * Loads `DTU_6/fold_{s_idx % 6:02d}.pt` into the exact `DTU_6` encoder topology
        (`direction="past"`, `norm_mode="step_layer"`, `use_bilateral=True`), asserts >=15 matched
        encoder tensors, reinitializes `head.*`, and fine-tunes on MAESTRO training subjects only.
  - Calibrated 2-speaker multimodal LOSO fusion (`tgt` vs `(tgt + 2) % 4`):
      * Out-of-fold L2-regularized logistic regression (`scipy.optimize.minimize(..., method="BFGS")`)
        fit strictly on training subjects (`subjects != s_test`) for `eeg_only`, `gaze_only`,
        `imu_only`, `eeg_gaze`, `eeg_imu`, `eeg_gaze_imu` at both `10s` and `30s`.

Usage:
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --smoke-only
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --epochs 25
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import importlib
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW
from src.preprocessing.montage import MAESTRO_32_CHANNELS
from src.preprocessing.multiband_audio import (
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)
from src.synchronization.clock_alignment import map_eeg_to_unix
from src.synchronization.timing_parser import parse_timing_json

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")

MAESTRO_MONTAGES: dict[str, tuple[str, ...]] = {
    "MAESTRO_6": ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
    "MAESTRO_8": ("FC5", "T7", "CP5", "P7", "FC6", "T8", "CP6", "P8"),
    "MAESTRO_10": ("F7", "FC5", "T7", "CP5", "P7", "F8", "FC6", "T8", "CP6", "P8"),
}
MAESTRO_10_IDX: dict[str, int] = {ch: i for i, ch in enumerate(MAESTRO_MONTAGES["MAESTRO_10"])}
MONTAGE_INDICES: dict[str, list[int]] = {
    name: [MAESTRO_10_IDX[ch] for ch in chs] for name, chs in MAESTRO_MONTAGES.items()
}
PINNED_MAESTRO_REV = "534710be3a1132a83774bb6a80b7bf3f69a6d511"
WINDOW_ENDPOINTS_64: tuple[int, ...] = (640, 960, 1280, 1600, 1920)
_FAST_IDX: dict[str, int] = {c: i for i, c in enumerate(FAST_CHANNELS)}
_SLOW_IDX: dict[str, int] = {c: i for i, c in enumerate(SLOW_CHANNELS)}

# Feature indices inside `compute_candidate_relative_features(..., include_gaze_free_yaw=True)` (16 dims)
_GAZE_REL_IDX = [0, 1, 2, 3, 4, 5, 11]
_IMU_REL_IDX = [6, 7, 8, 9, 10, 13, 14, 15]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [MAESTRO-MM] {msg}", flush=True)


def _available_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _resolve_hf_token_silent() -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        s = UserSecretsClient().get_secret("HF_TOKEN")
        if s and s.strip():
            os.environ["HF_TOKEN"] = s.strip()
            return s.strip()
    except Exception:
        pass
    try:
        from huggingface_hub import get_token

        t = get_token()
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    return None


def _discover_dtu_ckpt_dir(explicit: Path | None, search_root: Path) -> Path | None:
    if explicit is not None and (explicit / "fold_00.pt").exists():
        return explicit
    for base in (Path("/kaggle/working"), search_root):
        if not base.exists():
            continue
        for fp in sorted(base.rglob("fold_00.pt")):
            if fp.parent.name.upper() == "DTU_6":
                return fp.parent
    return None


def _discover_inputs(search_root: Path) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {"oof_npz": None, "b2_npz": None, "gaze_npz": None, "imu_npz": None}
    if not search_root.exists():
        return found
    for fp in sorted(search_root.rglob("*.npz")):
        nl = fp.name.lower()
        if found["oof_npz"] is None and "oof_predictions" in nl:
            found["oof_npz"] = fp
        elif found["b2_npz"] is None and "b2_packed" in nl:
            found["b2_npz"] = fp
        elif found["gaze_npz"] is None and "gaze_cache" in nl:
            found["gaze_npz"] = fp
        elif found["imu_npz"] is None and "imu_seq_64hz" in nl:
            found["imu_npz"] = fp
    return found


def _build_dtu_transfer_model(n_classes: int = 4) -> RefCAADModel:
    """Exact DTU_6 encoder topology used by `scripts/114` for Track 3 checkpoint loading."""
    return RefCAADModel(
        n_eeg_ch=6,
        D_eeg=16,
        D_common=16,
        layers=5,
        direction="past",
        dropout=0.1,
        adversary=False,
        n_classes=int(n_classes),
        norm_mode="step_layer",
        eeg_backbone="ref_c",
        n_segments=5,
        use_onset_audio=False,
        use_multilag=False,
        use_bilateral=True,
        audio_n_bands=8,
    )


def _load_dtu_encoder_weights(model: RefCAADModel, ckpt_path: Path, device: torch.device) -> int:
    ck = torch.load(str(ckpt_path), map_location=device)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    own = model.state_dict()
    filtered = {
        k: v
        for k, v in sd.items()
        if k in own and own[k].shape == v.shape and not k.startswith("head.")
    }
    if len(filtered) < 15:
        raise AssertionError(
            f"DTU_6 transfer loaded only {len(filtered)} matching encoder tensors from {ckpt_path} (expected >= 15)"
        )
    model.load_state_dict(filtered, strict=False)
    return len(filtered)


def run_smoke_gate() -> dict[str, Any]:
    """Verify montages, M1/M2 referencing parity, H1b model (centred/group), DTU_6 topology, and BFGS logistic solver."""
    t0 = time.perf_counter()
    _log("Running Stage 0 pre-flight smoke gate ...")

    m32_upper = {c.upper() for c in MAESTRO_32_CHANNELS}
    for name, chs in MAESTRO_MONTAGES.items():
        for c in chs:
            assert c.upper() in m32_upper, f"{name} channel {c} missing from MAESTRO_32_CHANNELS"
            assert c.upper() not in ("M1", "M2"), f"{name} must not include reference {c}"

    rng = np.random.default_rng(7)
    raw_500 = (15.0 * rng.standard_normal((1500, len(MAESTRO_32_CHANNELS)))).astype(np.float64)
    p6 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_6"],
        fs_in=500,
        notch_hz=60.0,
        ref_mode="external_mastoid",
        ref_channels=("M1", "M2"),
    )
    p10 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
        fs_in=500,
        notch_hz=60.0,
        ref_mode="external_mastoid",
        ref_channels=("M1", "M2"),
    )
    y6 = p6.process_chunk(raw_500)
    y10 = p10.process_chunk(raw_500)
    assert float(np.max(np.abs(y6 - y10[:, MONTAGE_INDICES["MAESTRO_6"]]))) < 1e-6

    for name, chs in MAESTRO_MONTAGES.items():
        m = s64.build_h1b_model(n_eeg_ch=len(chs), n_segments=5, audio_n_bands=8).eval()
        with torch.no_grad():
            e_z = torch.zeros(2, 640, len(chs))
            a_bkmt = torch.randn(2, 4, 8, 640)
            lg_z = s80._fast_pure_coupling_forward(m, e_z, a_bkmt)
            assert lg_z.shape == (2, 4), f"{name} bad shape {lg_z.shape}"
            z_max = float(lg_z.abs().max().item())
            assert z_max == 0.0, f"{name} zero_eeg expected 0.0 on centred/group H1b, got {z_max}"

    m_tr = _build_dtu_transfer_model(n_classes=4).eval()
    with torch.no_grad():
        lg_tr = s80._fast_pure_coupling_forward(m_tr, torch.randn(2, 640, 6), torch.randn(2, 4, 8, 640))
        assert lg_tr.shape == (2, 4)

    # Verify BFGS L2 logistic regression smoke
    xs = rng.standard_normal((80, 4))
    ys = (xs[:, 0] > 0).astype(np.float64)
    p = _fit_predict_l2_logreg(xs[:60], ys[:60], xs[60:], lam=10.0)
    assert p.shape == (20,) and np.all(np.isfinite(p))

    elapsed = time.perf_counter() - t0
    _log(f"Stage 0 smoke gate PASSED in {elapsed:.2f}s (zero_eeg_max=0.00e+00 across MAESTRO_6/8/10)")
    return {"passed": True, "elapsed_sec": round(elapsed, 3)}


def _extract_one_maestro_10ch_trial(task: tuple[str, str, str]) -> tuple[str, str, np.ndarray]:
    """Top-level picklable worker: extract `(5, 640, 10)` causal M1/M2-ref rolling_30s EEG."""
    sid, tid, hf_root_str = task
    hf_root = Path(hf_root_str)
    eeg_pq = hf_root / "data" / "eeg" / f"subject={sid}" / f"trial={tid}.parquet"
    timing_fp = hf_root / "media" / "timing" / f"subject={sid}" / f"trial={tid}.json"

    tinfo = parse_timing_json(json.loads(timing_fp.read_text(encoding="utf-8")))
    df = pd.read_parquet(eeg_pq)
    ch_cols = [c for c in df.columns if c.startswith("ch_")]
    ch_names = [c[3:] for c in ch_cols]
    eeg_raw = df[ch_cols].to_numpy(dtype=np.float64)
    t_sec = df["t_sec"].to_numpy(dtype=np.float64)

    anchor = float(tinfo.anchor_unix)
    dur_sec = float(min(tinfo.overlap_sec, 30.0))
    eeg_unix = map_eeg_to_unix(t_sec, tinfo)
    pre_mask = (eeg_unix >= anchor - 0.5) & (eeg_unix < anchor)
    act_mask = (eeg_unix >= anchor) & (eeg_unix <= anchor + dur_sec)

    eeg_pre = np.asarray(eeg_raw[pre_mask], dtype=np.float64)
    eeg_act = np.asarray(eeg_raw[act_mask], dtype=np.float64)
    target_act = int(round(dur_sec * EEG_FS_RAW))
    if eeg_act.shape[0] > target_act:
        eeg_act = eeg_act[:target_act]
    elif 0 < target_act - eeg_act.shape[0] <= EEG_FS_RAW:
        pad_n = target_act - eeg_act.shape[0]
        eeg_act = np.concatenate([eeg_act, np.zeros((pad_n, eeg_act.shape[1]), dtype=np.float64)], axis=0)

    eeg_prep = StatefulCausalEEGPreprocessor(
        ch_names,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
        fs_in=EEG_FS_RAW,
        fs_out=64,
        notch_hz=60.0,
        norm_mode="rolling_30s",
        ref_mode="external_mastoid",
        ref_channels=("M1", "M2"),
    )
    if eeg_pre.shape[0] > 0:
        eeg_prep.process_chunk(eeg_pre, emit_64hz=False)

    e64_chunks = []
    step = 250  # 500 ms chunks at 500 Hz
    for s0 in range(0, eeg_act.shape[0], step):
        c_out = eeg_prep.process_chunk(eeg_act[s0 : s0 + step], emit_64hz=True)
        if c_out.shape[0] > 0:
            e64_chunks.append(c_out)
    if not e64_chunks:
        raise RuntimeError(f"Empty 64 Hz EEG emitted for {sid} {tid}")
    e64 = np.concatenate(e64_chunks, axis=0)
    if e64.shape[0] < WINDOW_ENDPOINTS_64[-1]:
        raise RuntimeError(f"Short 64 Hz EEG ({e64.shape[0]} < {WINDOW_ENDPOINTS_64[-1]}) for {sid} {tid}")

    wins = np.empty((len(WINDOW_ENDPOINTS_64), 640, 10), dtype=np.float32)
    last_end = 0
    for wi, end_64 in enumerate(WINDOW_ENDPOINTS_64):
        raw_w = e64[end_64 - 640 : end_64]
        hop_w = e64[last_end:end_64]
        last_end = end_64
        norm_w, _ = eeg_prep.finalize_window(raw_w, new_hop_64hz_tc=hop_w, end_sample_64=end_64)
        wins[wi] = norm_w
    return sid, tid, wins


def build_or_load_maestro_10ch_8000(
    *,
    oof_subjects: np.ndarray,
    oof_y4: np.ndarray,
    cache_path: Path,
    hf_cache_dir: Path,
) -> np.ndarray | None:
    """Build or load `(8000, 640, 10)` causal M1/M2-referenced MAESTRO EEG aligned 1-to-1 with `oof_predictions`.

    Returns `None` only if HuggingFace download/extraction fails.
    """
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if "eeg_10" in z.files and z["eeg_10"].shape == (len(oof_y4), 640, 10):
                _log(f"Loaded cached 10-ch MAESTRO EEG: {cache_path} shape={z['eeg_10'].shape}")
                return z["eeg_10"].astype(np.float32)

    try:
        from huggingface_hub import snapshot_download

        tok = _resolve_hf_token_silent()
        _log("Prefetching MAESTRO metadata/EEG/timing only (zero .flac downloads) ...")
        t_dl0 = time.perf_counter()
        hf_root = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                revision=PINNED_MAESTRO_REV,
                allow_patterns=["metadata/trials.csv", "data/eeg/**", "media/timing/**"],
                local_dir=str(hf_cache_dir),
                max_workers=32,
                token=tok,
            )
        )
        _log(f"HF prefetch complete in {time.perf_counter() - t_dl0:.1f}s -> {hf_root}")

        trials_df = pd.read_csv(hf_root / "metadata" / "trials.csv")
        trials_df = trials_df[trials_df["kind"] == "main"].copy()
        subj_list = [f"S{i:02d}" for i in range(1, 17)]
        expected_n = len(subj_list) * len(trials_df) * len(WINDOW_ENDPOINTS_64)
        if expected_n != len(oof_y4):
            raise RuntimeError(
                f"Expected {expected_n} windows from {len(subj_list)}x{len(trials_df)} main trials, got oof len={len(oof_y4)}"
            )

        # Hard 1-to-1 alignment check against `stage3_6_oof_predictions.npz` BEFORE extracting 1,600 trials
        tasks: list[tuple[str, str, str]] = []
        t_ctr = 0
        for sid in subj_list:
            s_int = int(sid.lstrip("S"))
            for _, row in trials_df.iterrows():
                tid = str(row["trial_id"])
                att_spk = int(row["attended_speaker"]) - 1
                base = t_ctr * len(WINDOW_ENDPOINTS_64)
                for w in range(len(WINDOW_ENDPOINTS_64)):
                    if int(oof_subjects[base + w]) != s_int or int(oof_y4[base + w]) != att_spk:
                        raise RuntimeError(
                            f"1-to-1 trials.csv vs oof_predictions mismatch at trial {t_ctr} ({sid} {tid} w={w}): "
                            f"trials.csv=({s_int}, {att_spk}) vs oof=({int(oof_subjects[base + w])}, {int(oof_y4[base + w])})"
                        )
                tasks.append((sid, tid, str(hf_root)))
                t_ctr += 1
        _log(f"Verified exact 1-to-1 alignment across all {t_ctr} main trials ({len(oof_y4)} windows).")

        n_workers = min(4, os.cpu_count() or 4)
        _log(f"Extracting {len(tasks)} raw MAESTRO-10 EEG trials across {n_workers} CPU processes ...")
        t_ex0 = time.perf_counter()
        pair_to_slot = {(s, t): idx for idx, (s, t, _) in enumerate(tasks)}
        eeg_10 = np.empty((len(oof_y4), 640, 10), dtype=np.float32)

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_extract_one_maestro_10ch_trial, tk) for tk in tasks]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                sid, tid, wins = fut.result()
                slot = pair_to_slot[(sid, tid)]
                eeg_10[slot * 5 : (slot + 1) * 5] = wins
                if done_i % 200 == 0 or done_i == len(tasks):
                    _log(f"  Extracted {done_i}/{len(tasks)} EEG trials in {time.perf_counter() - t_ex0:.1f}s")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, eeg_10=eeg_10)
        _log(f"Saved 10-ch MAESTRO EEG cache -> {cache_path}")
        return eeg_10
    except Exception as exc:
        _log(f"HF MAESTRO-10 EEG build failed ({type(exc).__name__}: {exc}); falling back to B2 6-ch only:")
        traceback.print_exc()
        return None


def _verify_eeg10_vs_b2_ref(eeg_10: np.ndarray, b2_eeg_ref: np.ndarray, n_check: int = 50) -> float:
    """Verify Pearson correlation >= 0.85 between 6-ch CAR of `eeg_10` and `b2_eeg_ref`."""
    idx6 = MONTAGE_INDICES["MAESTRO_6"]
    x6 = np.asarray(eeg_10[:n_check, :, idx6], dtype=np.float64)
    x6_car = x6 - x6.mean(axis=-1, keepdims=True)
    ref = np.asarray(b2_eeg_ref[:n_check], dtype=np.float64)
    ref_car = ref - ref.mean(axis=-1, keepdims=True)

    a = x6_car.reshape(-1)
    b = ref_car.reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    corr = float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    _log(f"EEG-10 (MAESTRO_6 slice, 6-ch CAR) vs b2_eeg_ref Pearson r = {corr:.4f} (n_check={n_check})")
    if not np.isfinite(corr) or corr < 0.85:
        raise AssertionError(
            f"MAESTRO-10 vs b2_eeg_ref alignment check FAILED: Pearson r={corr:.4f} < 0.85!"
        )
    return corr


def _load_verified_b2_and_mm_caches(inputs: dict[str, Path | None]) -> dict[str, np.ndarray]:
    """Load verified Mode-B 8,000-window caches and apply 4-candidate modeq4_8 + qmatch."""
    assert inputs["b2_npz"] and inputs["gaze_npz"] and inputs["imu_npz"] and inputs["oof_npz"]
    _log("Loading verified Mode-B caches (`b2_packed`, `stage3_6_oof`, `stage3_8_gaze_cache`, `imu_seq_64hz_v1`) ...")
    t0 = time.perf_counter()

    zb = np.load(str(inputs["b2_npz"]), allow_pickle=False)
    zo = np.load(str(inputs["oof_npz"]), allow_pickle=True)
    zg = np.load(str(inputs["gaze_npz"]), allow_pickle=False)
    zi = np.load(str(inputs["imu_npz"]), allow_pickle=False)

    b2_eeg = zb["eeg"].astype(np.float32)  # (8000, 640, 6)
    aud_4_raw = zb["audio"].astype(np.float32)  # (8000, 4, 640, 8)
    y4 = np.asarray(zo["y_all"], dtype=np.int64)
    subjects = np.asarray(zo["subjects"], dtype=np.int64)
    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    contents = np.asarray(zo["contents"], dtype=np.int64) if "contents" in zo.files else trial_ids

    assert b2_eeg.shape[0] == len(y4) == aud_4_raw.shape[0], "Cache length mismatch across b2_packed and oof_predictions"

    _log(f"Applying 4-candidate modeq4_8 + qmatch across {len(aud_4_raw)} windows ...")
    t_eq = time.perf_counter()
    a_eq = equalize_modulation_4_8_hz(aud_4_raw, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    a_qm = quantile_match_multiband_candidates(a_eq, chunk=1000)
    aud_bkmt = np.ascontiguousarray(np.transpose(a_qm, (0, 1, 3, 2)), dtype=np.float32)  # (N, 4, 8, 640)
    _log(f"4-candidate modeq4_8 + qmatch finished in {time.perf_counter() - t_eq:.1f}s")

    seq_g = zg["seq_causal"].astype(np.float32)
    imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
    imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
    has_imu = zi["has_imu"].astype(bool)

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_g)
    imu_gyro = np.deg2rad(
        imu_fast[:, :, [_FAST_IDX["gx_corr_s"], _FAST_IDX["gy_corr_s"], _FAST_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    imu_acc = (
        imu_fast[:, :, [_FAST_IDX["acc_dyn_x_s"], _FAST_IDX["acc_dyn_y_s"], _FAST_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    imu_val = (imu_slow[:, :, _SLOW_IDX["sample_valid"]] > 0.5).astype(np.float32)
    imu_val[~has_imu] = 0.0

    # Precompute 16D candidate-relative Gaze/IMU features for all 4 speakers once
    n_win = len(y4)
    az_4 = np.tile(np.asarray(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32)[None, :], (n_win, 1))
    c_dirs = azimuth_deg_to_head_unit_vec(az_4)  # (N, 4, 3)
    doa_c = np.ones((n_win, 4), dtype=np.float32)
    rel16_4 = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(imu_gyro),
        imu_acc_head=torch.from_numpy(imu_acc),
        imu_valid=torch.from_numpy(imu_val.astype(np.float32)),
        fs=64.0,
        validate_linear_acc=False,
        include_gaze_free_yaw=True,
    ).numpy().astype(np.float32)  # (N, 4, 16)

    # Balanced 2-speaker pairing: tgt vs (tgt + 2) % 4
    s0 = np.empty(n_win, dtype=np.int64)
    s1 = np.empty(n_win, dtype=np.int64)
    y2 = np.empty(n_win, dtype=np.int64)
    for i in range(n_win):
        tgt = int(y4[i])
        comp = (tgt + 2) % 4
        flip = ((int(subjects[i]) + int(trial_ids[i])) % 2) == 1
        if flip:
            s0[i], s1[i], y2[i] = comp, tgt, 1
        else:
            s0[i], s1[i], y2[i] = tgt, comp, 0

    _log(
        f"Caches ready in {time.perf_counter() - t0:.1f}s | windows={n_win} "
        f"| subjects={len(np.unique(subjects))} | trials={len(set(zip(subjects.tolist(), trial_ids.tolist())))}"
    )
    return {
        "b2_eeg": b2_eeg,
        "aud_bkmt": aud_bkmt,
        "rel16_4": rel16_4,
        "y4": y4,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "contents": contents,
        "s0": s0,
        "s1": s1,
        "y2": y2,
    }


def _train_eval_4way_loso_vram(
    *,
    cond_name: str,
    eeg_np: np.ndarray,
    aud_bkmt_np: np.ndarray,
    y4_np: np.ndarray,
    subjects_np: np.ndarray,
    trial_ids_np: np.ndarray,
    contents_np: np.ndarray,
    devices: list[str],
    n_folds: int,
    epochs: int,
    patience: int,
    batch_size: int,
    streams_per_gpu: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    dtu_ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Run lock-free multi-GPU multi-stream LOSO training & negative controls for one condition."""
    t0 = time.perf_counter()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        n_win = len(y4_np)
        n_ch = eeg_np.shape[2]
        uniq_subjs = sorted(int(s) for s in np.unique(subjects_np))
        n_subj = len(uniq_subjs)
        use_full_16 = int(n_folds) >= n_subj
        fold_groups = [[s] for s in uniq_subjs] if use_full_16 else [uniq_subjs[i::int(n_folds)] for i in range(int(n_folds))]
        actual_folds = len(fold_groups)

        # VRAM banks per GPU (fp16 EEG + fp16 pre-transposed audio + int64 y4)
        vram_banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        worker_slots: list[tuple[str, Any]] = []
        for d in devices:
            dev = torch.device(d)
            dt = torch.float16 if dev.type == "cuda" else torch.float32
            vram_banks[d] = (
                torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(aud_bkmt_np)).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(y4_np)).to(device=dev, dtype=torch.long),
            )
            if dev.type == "cuda":
                for _ in range(max(1, int(streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                worker_slots.append((d, None))

        oof_lg4 = np.zeros((n_win, 4), dtype=np.float32)
        zero_lg4 = np.zeros((n_win, 4), dtype=np.float32)
        shuf_lg4 = np.zeros((n_win, 4), dtype=np.float32)
        mis_lg4 = np.zeros((n_win, 4), dtype=np.float32)
        n_done_list: list[int] = [0] * actual_folds
        transfer_counts: list[int] = [0] * actual_folds

        _log(
            f"[{cond_name}] Launching {actual_folds}-fold LOSO (ch={n_ch}, slots={len(worker_slots)} on {devices}, "
            f"epochs={epochs}, bs={batch_size}, transfer={dtu_ckpt_dir is not None}) ..."
        )

        def _job(f_idx: int, dev_str: str, stream_obj: Any) -> None:
            dev = torch.device(dev_str)
            use_cuda = dev.type == "cuda"
            stream_ctx = torch.cuda.stream(stream_obj) if (use_cuda and stream_obj is not None) else nullcontext()

            te_subjs = set(fold_groups[f_idx])
            if use_full_16:
                n_val_s = 2 if n_subj >= 6 else 1
                va_subjs = {uniq_subjs[(f_idx + 1 + k) % n_subj] for k in range(n_val_s)}
            else:
                va_subjs = set(fold_groups[(f_idx + 1) % actual_folds])

            te_idx = np.where(np.isin(subjects_np, list(te_subjs)))[0]
            va_idx = np.where(np.isin(subjects_np, list(va_subjs)))[0]
            tr_idx = np.where((~np.isin(subjects_np, list(te_subjs))) & (~np.isin(subjects_np, list(va_subjs))))[0]
            s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects_np, contents_np, require_content_disjoint=False)

            eeg_d, aud_d, y_d = vram_banks[dev_str]
            f_seed = int(seed + f_idx * 13 + n_ch)

            with stream_ctx:
                if use_cuda:
                    torch.cuda.set_device(dev)
                gen = torch.Generator(device=dev)
                gen.manual_seed(f_seed)
                torch.manual_seed(f_seed)

                if dtu_ckpt_dir is not None:
                    model = _build_dtu_transfer_model(n_classes=4).to(dev)
                    ck_path = dtu_ckpt_dir / f"fold_{f_idx % 6:02d}.pt"
                    transfer_counts[f_idx] = _load_dtu_encoder_weights(model, ck_path, dev)
                else:
                    model = s64.build_h1b_model(n_eeg_ch=n_ch, n_segments=5, audio_n_bands=8).to(dev)

                opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=weight_decay, use_cuda=use_cuda)
                scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

                tr_t = torch.from_numpy(tr_idx).to(device=dev, dtype=torch.long, non_blocking=use_cuda)
                va_t = torch.from_numpy(va_idx).to(device=dev, dtype=torch.long, non_blocking=use_cuda)
                te_t = torch.from_numpy(te_idx).to(device=dev, dtype=torch.long, non_blocking=use_cuda)

                best_score = (-1.0, -1e9)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
                n_tr = tr_t.numel()

                for _ in range(int(epochs)):
                    model.train()
                    perm_order = tr_t[torch.randperm(n_tr, generator=gen, device=dev)]
                    for s0_i in range(0, n_tr, batch_size):
                        b = perm_order[s0_i : s0_i + batch_size]
                        bsz = b.numel()
                        eb = eeg_d[b]
                        ab = aud_d[b]
                        yb = y_d[b]

                        slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=dev), dim=1)
                        inv_perm = torch.argsort(slot_perm, dim=1)
                        ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
                        yp = inv_perm[torch.arange(bsz, device=dev), yb]

                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                            lg = s80._fast_pure_coupling_forward(model, eb.float(), ab_p.float())
                            loss = F.cross_entropy(lg.float(), yp)
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()

                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                        va_outs = [
                            s80._fast_pure_coupling_forward(
                                model, eeg_d[va_t[p : p + 128]].float(), aud_d[va_t[p : p + 128]].float()
                            ).float()
                            for p in range(0, va_t.numel(), 128)
                        ]
                        va_lg = torch.cat(va_outs, dim=0)
                        va_y = y_d[va_t]
                        va_acc = float((va_lg.argmax(dim=1) == va_y).float().mean().item())
                        va_ce = float(F.cross_entropy(va_lg, va_y).item())

                    sc = (round(va_acc, 5), -va_ce)
                    if sc > best_score:
                        best_score = sc
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        bad = 0
                    else:
                        bad += 1
                        if bad >= int(patience):
                            break

                model.load_state_dict(best_state)
                model.eval()

                rng_c = np.random.default_rng(f_seed + 777)
                t_perm = torch.from_numpy(rng_c.permutation(eeg_d.shape[1])).to(device=dev, dtype=torch.long)
                e_perm = te_t[torch.from_numpy(rng_c.permutation(te_t.numel())).to(device=dev, dtype=torch.long)]

                def _forward_batched(e_src: torch.Tensor, a_idx_t: torch.Tensor, use_zero: bool = False, use_tshuf: bool = False) -> np.ndarray:
                    outs = []
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                        for p in range(0, a_idx_t.numel(), 128):
                            ab = aud_d[a_idx_t[p : p + 128]].float()
                            if use_zero:
                                eb = torch.zeros((ab.shape[0], eeg_d.shape[1], n_ch), device=dev, dtype=torch.float32)
                            else:
                                eb = e_src[p : p + 128].float()
                                if use_tshuf:
                                    eb = eb[:, t_perm, :]
                            outs.append(s80._fast_pure_coupling_forward(model, eb, ab).float())
                    return torch.cat(outs, dim=0).cpu().numpy().astype(np.float32)

                te_eeg_sub = eeg_d[te_t]
                oof_lg4[te_idx] = _forward_batched(te_eeg_sub, te_t)
                zero_lg4[te_idx] = _forward_batched(te_eeg_sub, te_t, use_zero=True)
                shuf_lg4[te_idx] = _forward_batched(te_eeg_sub, te_t, use_tshuf=True)
                mis_lg4[te_idx] = _forward_batched(eeg_d[e_perm], te_t)

            if use_cuda and stream_obj is not None:
                stream_obj.synchronize()

            n_done_list[f_idx] = 1
            done_n = sum(n_done_list)
            if done_n % max(1, actual_folds // 4) == 0 or done_n == actual_folds:
                m_f = s80.compute_4way_and_2way_metrics(
                    oof_lg4[te_idx], y4_np[te_idx], subjects_np[te_idx], trial_ids_np[te_idx]
                )
                extra = f" | loaded={transfer_counts[f_idx]}" if dtu_ckpt_dir is not None else ""
                _log(
                    f"  [{cond_name}] fold {f_idx:02d} ({done_n}/{actual_folds}) "
                    f"4w_10s={m_f['acc_4way_10s']:.3f} 4w_30s={m_f['acc_4way_30s']:.3f} "
                    f"2w_10s={m_f['acc_2way_10s']:.3f} 2w_30s={m_f['acc_2way_30s']:.3f}{extra}"
                )

        s80._run_jobs_lockfree(actual_folds, worker_slots, _job)

        m_real = s80.compute_4way_and_2way_metrics(oof_lg4, y4_np, subjects_np, trial_ids_np)
        m_zero = s80.compute_4way_and_2way_metrics(zero_lg4, y4_np, subjects_np, trial_ids_np)
        m_shuf = s80.compute_4way_and_2way_metrics(shuf_lg4, y4_np, subjects_np, trial_ids_np)
        m_mis = s80.compute_4way_and_2way_metrics(mis_lg4, y4_np, subjects_np, trial_ids_np)
        elapsed = time.perf_counter() - t0
        _log(
            f"[{cond_name}] DONE in {elapsed:.1f}s | "
            f"4w_10s={m_real['acc_4way_10s']:.4f} 4w_30s={m_real['acc_4way_30s']:.4f} | "
            f"2w_10s={m_real['acc_2way_10s']:.4f} 2w_30s={m_real['acc_2way_30s']:.4f} | "
            f"zero_4w={m_zero['acc_4way_10s']:.3f} shuf_4w={m_shuf['acc_4way_10s']:.3f} mis_4w={m_mis['acc_4way_10s']:.3f}"
        )

        # Free VRAM banks promptly between conditions
        vram_banks.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "condition": cond_name,
            "n_channels": n_ch,
            "n_folds": actual_folds,
            "transfer": dtu_ckpt_dir is not None,
            "elapsed_sec": round(elapsed, 1),
            "metrics_real": m_real,
            "metrics_zero": m_zero,
            "metrics_shuf": m_shuf,
            "metrics_mis": m_mis,
            "oof_lg4": oof_lg4,
            "zero_lg4": zero_lg4,
            "shuf_lg4": shuf_lg4,
        }
    finally:
        torch.set_num_threads(prev_threads)


def _fit_predict_l2_logreg(
    x_tr: np.ndarray,
    y_tr_01: np.ndarray,
    x_te: np.ndarray,
    *,
    lam: float = 20.0,
) -> np.ndarray:
    """Fit L2-regularized logistic regression via BFGS on training subjects and return P(y=1) on test."""
    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.maximum(np.std(x_tr, axis=0, keepdims=True), 1e-6)
    xtr = np.asarray((x_tr - mu) / sd, dtype=np.float64)
    xte = np.asarray((x_te - mu) / sd, dtype=np.float64)
    y_pm = np.where(np.asarray(y_tr_01) > 0.5, 1.0, -1.0)
    n, d = xtr.shape
    lam_n = float(lam) / max(1.0, float(n))

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = xtr @ w + b
        yz = y_pm * z
        # Numerically stable softplus(-yz)
        loss = float(np.mean(np.logaddexp(0.0, -yz)) + 0.5 * lam_n * np.dot(w, w))
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(yz, -30.0, 30.0)))
        coeff = (-y_pm * sig_neg) / max(1.0, float(n))
        gw = xtr.T @ coeff + lam_n * w
        gb = float(np.sum(coeff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="BFGS")
    w_hat, b_hat = res.x[:d], float(res.x[d])
    z_te = np.clip(xte @ w_hat + b_hat, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_te))


def _evaluate_2spk_multimodal_loso(
    *,
    lg4: np.ndarray,
    zero_lg4: np.ndarray,
    shuf_lg4: np.ndarray,
    rel16_4: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    y2: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
) -> dict[str, float]:
    """Calibrated 2-speaker LOSO fusion (`tgt` vs `(tgt+2)%4`) using L2 logistic regression."""
    n = len(y2)
    idx_n = np.arange(n)
    y_slot0 = (y2 == 0).astype(np.float64)  # 1 if slot 0 is attended

    de_real = (lg4[idx_n, s0] - lg4[idx_n, s1])[:, None]
    de_zero = (zero_lg4[idx_n, s0] - zero_lg4[idx_n, s1])[:, None]
    de_shuf = (shuf_lg4[idx_n, s0] - shuf_lg4[idx_n, s1])[:, None]
    dg = rel16_4[idx_n, s0][:, _GAZE_REL_IDX] - rel16_4[idx_n, s1][:, _GAZE_REL_IDX]
    di = rel16_4[idx_n, s0][:, _IMU_REL_IDX] - rel16_4[idx_n, s1][:, _IMU_REL_IDX]

    feat_map = {
        "eeg_only": de_real,
        "gaze_only": dg,
        "imu_only": di,
        "eeg_gaze": np.hstack([de_real, dg]),
        "eeg_imu": np.hstack([de_real, di]),
        "eeg_gaze_imu": np.hstack([de_real, dg, di]),
        "zero_2spk_ctrl": de_zero,
        "shuf_2spk_ctrl": de_shuf,
    }

    uniq_subjs = sorted(int(s) for s in np.unique(subjects))
    pairs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        pairs.setdefault((int(subjects[i]), int(trial_ids[i])), []).append(i)
    trial_groups = [np.asarray(v, dtype=np.int64) for v in pairs.values()]

    out: dict[str, float] = {}
    for mode, x_all in feat_map.items():
        # Milder penalty for 1D EEG, stronger for multi-dim Gaze/IMU to prevent overfitting
        lam = 5.0 if x_all.shape[1] == 1 else 25.0
        p_oof = np.zeros(n, dtype=np.float64)
        for s_test in uniq_subjs:
            te_m = subjects == s_test
            tr_m = ~te_m
            if mode == "zero_2spk_ctrl":
                # Zero-EEG exact tie check -> 0.5 probability (no bias learned from intercept)
                p_oof[te_m] = np.where(np.abs(x_all[te_m, 0]) <= 1e-6, 0.5, 1.0 / (1.0 + np.exp(-x_all[te_m, 0])))
            else:
                p_oof[te_m] = _fit_predict_l2_logreg(x_all[tr_m], y_slot0[tr_m], x_all[te_m], lam=lam)

        # Window-level 10s accuracy (exact 0.5 ties scored as 0.5 chance credit)
        tie_w = np.abs(p_oof - 0.5) <= 1e-7
        pred_w = np.where(p_oof > 0.5, 1.0, 0.0)
        acc_10s = float(np.mean(np.where(tie_w, 0.5, (pred_w == y_slot0).astype(np.float64))))

        # Trial-level 30s accuracy (mean probability across the 5 windows per trial)
        ok_30s = []
        for idxs in trial_groups:
            pm = float(np.mean(p_oof[idxs]))
            yt = float(y_slot0[idxs[0]])
            if abs(pm - 0.5) <= 1e-7:
                ok_30s.append(0.5)
            else:
                ok_30s.append(1.0 if (pm > 0.5) == (yt > 0.5) else 0.0)
        acc_30s = float(np.mean(ok_30s))

        if mode in ("zero_2spk_ctrl", "shuf_2spk_ctrl"):
            out[mode] = round(acc_10s, 4)
        else:
            out[f"{mode}_10s"] = round(acc_10s, 4)
            out[f"{mode}_30s"] = round(acc_30s, 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/maestro_mm_transfer"))
    ap.add_argument("--dtu-ckpt-dir", type=Path, default=None)
    ap.add_argument("--n-folds", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--streams-per-gpu", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate()
    if args.smoke_only:
        return 0

    inputs = _discover_inputs(args.search_root)
    if inputs["oof_npz"] is None or inputs["b2_npz"] is None:
        raise FileNotFoundError(
            f"Missing required caches (`b2_packed`, `oof_predictions`) under {args.search_root}; found={inputs}"
        )

    dtu_ckpt_dir = _discover_dtu_ckpt_dir(args.dtu_ckpt_dir, args.search_root)
    _log(f"Resolved DTU_6 checkpoint dir for Track 3 transfer: {dtu_ckpt_dir}")

    data = _load_verified_b2_and_mm_caches(inputs)
    eeg_10 = build_or_load_maestro_10ch_8000(
        oof_subjects=data["subjects"],
        oof_y4=data["y4"],
        cache_path=args.out_dir / "cache" / "maestro_eeg10_8000_causal_m1m2.npz",
        hf_cache_dir=args.out_dir / "hf_maestro_eeg_only",
    )

    eeg10_vs_b2_corr: float | None = None
    if eeg_10 is not None:
        # Outside try/except so alignment bugs fail loudly instead of silently falling back
        eeg10_vs_b2_corr = _verify_eeg10_vs_b2_ref(eeg_10, data["b2_eeg"], n_check=50)

    conditions: list[tuple[str, np.ndarray, Path | None]] = [
        ("MAESTRO_6_B2_REF", data["b2_eeg"], None),
    ]
    if eeg_10 is not None:
        conditions.append(("MAESTRO_6", eeg_10[:, :, MONTAGE_INDICES["MAESTRO_6"]], None))
        conditions.append(("MAESTRO_8", eeg_10[:, :, MONTAGE_INDICES["MAESTRO_8"]], None))
        conditions.append(("MAESTRO_10", eeg_10[:, :, MONTAGE_INDICES["MAESTRO_10"]], None))
    if dtu_ckpt_dir is not None:
        m6_src = eeg_10[:, :, MONTAGE_INDICES["MAESTRO_6"]] if eeg_10 is not None else data["b2_eeg"]
        conditions.append(("MAESTRO_6_DTU_TRANSFER", m6_src, dtu_ckpt_dir))

    devices = _available_devices()
    summary_rows: list[dict[str, Any]] = []
    cond_reports: list[dict[str, Any]] = []

    for cond_name, eeg_cond, ck_dir in conditions:
        res = _train_eval_4way_loso_vram(
            cond_name=cond_name,
            eeg_np=eeg_cond,
            aud_bkmt_np=data["aud_bkmt"],
            y4_np=data["y4"],
            subjects_np=data["subjects"],
            trial_ids_np=data["trial_ids"],
            contents_np=data["contents"],
            devices=devices,
            n_folds=args.n_folds,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            streams_per_gpu=args.streams_per_gpu,
            lr=args.lr,
            seed=args.seed,
            dtu_ckpt_dir=ck_dir,
        )
        mm2 = _evaluate_2spk_multimodal_loso(
            lg4=res["oof_lg4"],
            zero_lg4=res["zero_lg4"],
            shuf_lg4=res["shuf_lg4"],
            rel16_4=data["rel16_4"],
            s0=data["s0"],
            s1=data["s1"],
            y2=data["y2"],
            subjects=data["subjects"],
            trial_ids=data["trial_ids"],
        )

        row: dict[str, Any] = {
            "condition": cond_name,
            "n_ch": res["n_channels"],
            "n_folds": res["n_folds"],
            "transfer": res["transfer"],
            "elapsed_sec": res["elapsed_sec"],
            "4w_10s": round(res["metrics_real"]["acc_4way_10s"], 4),
            "4w_30s": round(res["metrics_real"]["acc_4way_30s"], 4),
            "2w_eeg_raw_10s": round(res["metrics_real"]["acc_2way_10s"], 4),
            "2w_eeg_raw_30s": round(res["metrics_real"]["acc_2way_30s"], 4),
            "ctrl_4w_zero": round(res["metrics_zero"]["acc_4way_10s"], 4),
            "ctrl_4w_shuf": round(res["metrics_shuf"]["acc_4way_10s"], 4),
            "ctrl_4w_mis": round(res["metrics_mis"]["acc_4way_10s"], 4),
        }
        row.update(mm2)
        summary_rows.append(row)

        cond_reports.append({k: v for k, v in res.items() if k not in ("oof_lg4", "zero_lg4", "shuf_lg4")})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "smoke": smoke,
        "has_maestro_10ch": eeg_10 is not None,
        "eeg10_vs_b2_pearson_r": eeg10_vs_b2_corr,
        "dtu_ckpt_dir": str(dtu_ckpt_dir) if dtu_ckpt_dir else None,
        "summary": summary_rows,
        "conditions": cond_reports,
    }
    (args.out_dir / "maestro_mm_transfer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "maestro_mm_transfer_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    _log("=== MAESTRO 4-WAY & CALIBRATED 2-SPEAKER MULTIMODAL LOSO SUMMARY ===")
    for r in summary_rows:
        _log(
            f"  {r['condition']:22s} | "
            f"4w_10s={r['4w_10s']:.4f} 4w_30s={r['4w_30s']:.4f} | "
            f"2w_eeg={r['eeg_only_10s']:.3f}/{r['eeg_only_30s']:.3f} "
            f"gaze={r['gaze_only_10s']:.3f}/{r['gaze_only_30s']:.3f} "
            f"imu={r['imu_only_10s']:.3f}/{r['imu_only_30s']:.3f} "
            f"e+g={r['eeg_gaze_10s']:.3f}/{r['eeg_gaze_30s']:.3f} "
            f"e+i={r['eeg_imu_10s']:.3f}/{r['eeg_imu_30s']:.3f} "
            f"all={r['eeg_gaze_imu_10s']:.3f}/{r['eeg_gaze_imu_30s']:.3f} | "
            f"z4={r['ctrl_4w_zero']:.3f} s4={r['ctrl_4w_shuf']:.3f} m4={r['ctrl_4w_mis']:.3f} "
            f"z2={r['zero_2spk_ctrl']:.3f} s2={r['shuf_2spk_ctrl']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
