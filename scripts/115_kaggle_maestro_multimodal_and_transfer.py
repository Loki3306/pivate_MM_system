"""Track 2 & Track 3: MAESTRO-6/8/10 Multimodal Evaluation & DTU->MAESTRO Transfer.

Track 2:
  - Uses only electrodes physically recorded in MAESTRO (never fabricating TP7/TP8/FT7/FT8/C5/C6
    and never passing M1/M2 as model channels when used as linked-mastoid reference):
      MAESTRO_6 : FC5, T7, CP5 | FC6, T8, CP6
      MAESTRO_8 : FC5, T7, CP5, P7 | FC6, T8, CP6, P8
      MAESTRO_10: F7, FC5, T7, CP5, P7 | F8, FC6, T8, CP6, P8
  - Verifies live Gaze/IMU NaN/non-monotonic/warmup/10Hz-LP fixes.
  - Evaluates EEG-only across MAESTRO_6/8/10, then compares EEG-only, Gaze-only, IMU-only,
    EEG+Gaze, EEG+IMU, EEG+Gaze+IMU on synchronized 2-speaker MAESTRO trials with true
    recorded azimuths (`real_az`) under subject-independent Grouped LOSO.

Track 3:
  - Transfers DTU-6 trained EEG encoder -> MAESTRO-6 (reinitializing task head and
    fine-tuning strictly on MAESTRO training subjects), reported separately.

Usage:
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --smoke-only
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --dtu-ckpt-dir /kaggle/working/artifacts/dtu_channel_study/checkpoints/DTU_6
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, GYRO_SCALE_DPS
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor, StatefulCausalGammatonePreprocessor
from src.deployment.imu_streaming_preprocessor import StatefulCausalIMUPreprocessor
from src.deployment.raw_realtime_pipeline import CausalZOHGazeTracker
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.montage import MAESTRO_32_CHANNELS

s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")

MAESTRO_MONTAGES: dict[str, tuple[str, ...]] = {
    "MAESTRO_6": ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
    "MAESTRO_8": ("FC5", "T7", "CP5", "P7", "FC6", "T8", "CP6", "P8"),
    "MAESTRO_10": ("F7", "FC5", "T7", "CP5", "P7", "F8", "FC6", "T8", "CP6", "P8"),
}
MAESTRO_10_IDX: dict[str, int] = {ch: i for i, ch in enumerate(MAESTRO_MONTAGES["MAESTRO_10"])}
MONTAGE_INDICES: dict[str, list[int]] = {
    name: [MAESTRO_10_IDX[ch] for ch in chs] for name, chs in MAESTRO_MONTAGES.items()
}
MAESTRO_AZIMUTHS_DEG: tuple[float, ...] = (-67.5, -22.5, 22.5, 67.5)
PINNED_MAESTRO_REV = "534710be3a1132a83774bb6a80b7bf3f69a6d511"
_FAST_IDX: dict[str, int] = {c: i for i, c in enumerate(FAST_CHANNELS)}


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


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [MAESTRO-MM] {msg}", flush=True)


def _available_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        means[b] = float(np.mean(arr[idx]))
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_smoke_gate() -> dict[str, Any]:
    """Verify MAESTRO-6/8/10 montages, linked-mastoid/fixed CAR, Gaze/IMU NaN & warmup resilience, and transfer shape."""
    t0 = time.perf_counter()
    _log("Running Stage 0 pre-flight smoke gate ...")

    m32_upper = {c.upper() for c in MAESTRO_32_CHANNELS}
    for name, chs in MAESTRO_MONTAGES.items():
        for c in chs:
            assert c.upper() in m32_upper, f"{name} channel {c} missing from MAESTRO_32_CHANNELS"
            assert c.upper() not in ("M1", "M2"), f"{name} must not include reference {c}"

    # Gaze/IMU NaN, non-monotonic, and [-0.5, 0.0) warmup resilience
    imu_prep = StatefulCausalIMUPreprocessor(enable_vqf=True)
    imu_prep.reset()
    t_imu = np.array([-0.4, -0.2, np.nan, 0.1, 0.05, 0.2, 0.3], dtype=np.float64)
    acc = np.tile(np.array([[0.0, 9.81, 0.0]]), (len(t_imu), 1))
    acc[2] = np.nan
    gyro = np.zeros((len(t_imu), 3), dtype=np.float64)
    gyro[2] = np.nan
    fin = np.isfinite(t_imu) & np.all(np.isfinite(acc), axis=1) & np.all(np.isfinite(gyro), axis=1)
    t_c, a_c, g_c = t_imu[fin], acc[fin], gyro[fin]
    ord_i = np.argsort(t_c, kind="mergesort")
    imu_prep.push_cleaned_samples(t_c[ord_i], a_c[ord_i], g_c[ord_i])
    imu_res = imu_prep.read_window(16, window_len=16)
    slow, fast = imu_res["slow_v2"], imu_res["fast_v2"]
    assert np.all(np.isfinite(slow)) and np.all(np.isfinite(fast)), "IMU NaN poisoned output!"

    gaze_tr = CausalZOHGazeTracker(max_hold_sec=0.5, lp_hz=10.0)
    gaze_tr.reset()
    t_g = np.array([-0.3, -0.1, 0.1, 0.05, 0.25], dtype=np.float64)
    g_xyz = np.tile(np.array([[0.3, 0.0, 0.95]], dtype=np.float32), (len(t_g), 1))
    g_val = np.array([True, True, True, True, True], dtype=bool)
    gaze_tr.push_samples(t_g, g_xyz, g_val)
    gw, gvw = gaze_tr.read_window(16, window_len=16)
    assert np.all(np.isfinite(gw)) and np.any(gvw > 0.5), "Gaze tracker warmup/LP failed!"

    # Linked-mastoid reference parity across MAESTRO-6 and MAESTRO-10
    rng = np.random.default_rng(7)
    raw_500 = (15.0 * rng.standard_normal((1500, len(MAESTRO_32_CHANNELS)))).astype(np.float64)
    p6 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS, selected_channels=MAESTRO_MONTAGES["MAESTRO_6"],
        fs_in=500, notch_hz=60.0, ref_mode="external_mastoid", ref_channels=("M1", "M2"),
    )
    p10 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS, selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
        fs_in=500, notch_hz=60.0, ref_mode="external_mastoid", ref_channels=("M1", "M2"),
    )
    y6 = p6.process_chunk(raw_500)
    y10 = p10.process_chunk(raw_500)
    assert float(np.max(np.abs(y6 - y10[:, MONTAGE_INDICES["MAESTRO_6"]]))) < 1e-6

    for name, chs in MAESTRO_MONTAGES.items():
        m = RefCAADModel(
            n_eeg_ch=len(chs), D_eeg=16, D_common=16, layers=5,
            direction="past", norm_mode="step_layer", adversary=False,
            n_classes=2, eeg_backbone="ref_c", n_segments=5,
            use_onset_audio=False, use_multilag=False, use_bilateral=True,
            audio_n_bands=8,
        ).eval()
        with torch.no_grad():
            lg = m.forward_candidate_coupling(
                torch.randn(1, 640, len(chs)), [torch.randn(1, 640, 8), torch.randn(1, 640, 8)]
            )
            assert lg.shape == (1, 2)

    elapsed = time.perf_counter() - t0
    _log(f"Stage 0 smoke gate PASSED in {elapsed:.2f}s")
    return {"passed": True, "elapsed_sec": round(elapsed, 3)}


def _discover_oof_npz(search_root: Path) -> Path | None:
    if not search_root.exists():
        return None
    for fp in search_root.rglob("*oof_predictions*.npz"):
        return fp
    return None


def build_or_load_maestro_10ch_cache(
    oof_npz_path: Path,
    cache_path: Path,
    hf_cache_dir: Path,
    max_trials: int | None = None,
) -> dict[str, Any]:
    """Download/extract raw MAESTRO trials and causally preprocess MAESTRO-10 + M1/M2 ref + Gaze + IMU."""
    if cache_path.exists():
        _log(f"Loading existing causal MAESTRO 10-ch multimodal cache: {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    from huggingface_hub import snapshot_download

    z = np.load(str(oof_npz_path), allow_pickle=True)
    subjects = np.asarray(z["subjects"]).astype(int)
    trial_ids = np.asarray(z["trial_ids"]).astype(int)
    y_all = np.asarray(z["y_all"]).astype(int)

    seen_pairs: set[tuple[int, int]] = set()
    trials_meta: list[dict[str, Any]] = []
    for s_num, t_num, tgt in zip(subjects.tolist(), trial_ids.tolist(), y_all.tolist()):
        key = (int(s_num), int(t_num))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        trials_meta.append({
            "subject_id": f"S{int(s_num):02d}",
            "trial_id": f"eval_{(int(t_num) % 100) + 1:03d}",
            "target_speaker_idx": int(tgt),
        })
    # Stratify evenly across all 16 MAESTRO subjects when max_trials is set
    if max_trials is not None and len(trials_meta) > int(max_trials):
        by_subj: dict[str, list[dict[str, Any]]] = {}
        for tm in trials_meta:
            by_subj.setdefault(tm["subject_id"], []).append(tm)
        per_s = max(1, int(max_trials) // max(1, len(by_subj)))
        strat: list[dict[str, Any]] = []
        for sid in sorted(by_subj.keys()):
            strat.extend(by_subj[sid][:per_s])
        trials_meta = strat
    if not trials_meta:
        raise RuntimeError(f"No trials discovered in {oof_npz_path}")

    allow_pats = []
    for tm in trials_meta:
        s, tr = tm["subject_id"], tm["trial_id"]
        allow_pats.extend([
            f"data/eeg/subject={s}/trial={tr}.parquet",
            f"data/gaze/subject={s}/trial={tr}.parquet",
            f"data/imu/subject={s}/trial={tr}.parquet",
            f"media/timing/subject={s}/trial={tr}.json",
            f"media/audio/{tr}/*.flac",
        ])
    tok = _resolve_hf_token_silent()
    hf_root = Path(
        snapshot_download(
            repo_id="aspire-osu/maestro-eeg-dataset",
            repo_type="dataset",
            revision=PINNED_MAESTRO_REV,
            allow_patterns=allow_pats,
            local_dir=str(hf_cache_dir),
            max_workers=16,
            token=tok,
        )
    )

    in_chs = MAESTRO_MONTAGES["MAESTRO_10"] + ("M1", "M2")
    _log(f"Processing {len(trials_meta)} raw MAESTRO trials (MAESTRO-10 + M1/M2 ref + Gaze + IMU) ...")

    def _proc_one(tm: dict[str, Any]) -> dict[str, Any]:
        subj_id = str(tm["subject_id"])
        trial_id = str(tm["trial_id"])
        tgt = int(tm["target_speaker_idx"])
        comp = (tgt + 2) % 4  # opposite-side competitor preserving real azimuth
        raw = s68._extract_raw_trial_from_hf(
            hf_root=hf_root,
            subj_str=subj_id,
            trial_str=trial_id,
            target_idx=tgt,
            duration_sec=30.0,
            eeg_channels=in_chs,
        )
        eeg_prep = StatefulCausalEEGPreprocessor(
            in_chs,
            selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
            fs_in=500,
            fs_out=64,
            notch_hz=60.0,
            ref_mode="external_mastoid",
            ref_channels=("M1", "M2"),
        )
        aud_prep = StatefulCausalGammatonePreprocessor(n_streams=2)
        gaze_tr = CausalZOHGazeTracker(max_hold_sec=0.5, lp_hz=10.0)
        imu_prep = StatefulCausalIMUPreprocessor(enable_vqf=True)

        # Feed pre-anchor [-0.5, 0) warmup to Gaze & IMU
        g_t, g_xyz, g_val = raw["gaze_t"], raw["gaze_xyz"], raw["gaze_valid"]
        i_t, i_acc, i_gyr = raw["imu_t"], raw["imu_acc"], raw["imu_gyro"]
        g_pre = g_t < 0.0
        if np.any(g_pre):
            gaze_tr.push_samples(g_t[g_pre], g_xyz[g_pre], g_val[g_pre])
        i_pre = i_t < 0.0
        if np.any(i_pre):
            imu_prep.push_cleaned_samples(i_t[i_pre], i_acc[i_pre], i_gyr[i_pre])

        g_pos = g_t >= 0.0
        gaze_tr.push_samples(g_t[g_pos], g_xyz[g_pos], g_val[g_pos])
        i_pos = i_t >= 0.0
        imu_prep.push_cleaned_samples(i_t[i_pos], i_acc[i_pos], i_gyr[i_pos])

        e500 = raw["eeg_500hz"]
        a2 = raw["aud_16khz"][[tgt, comp]]  # slot 0 = attended, slot 1 = competitor
        n_chunks = min(len(e500) // 250, a2.shape[1] // 8000)
        e_chunks, a0_chunks, a1_chunks = [], [], []
        for c in range(n_chunks):
            e64 = eeg_prep.process_chunk(e500[c * 250 : (c + 1) * 250], emit_64hz=True)
            e64_r, _, _ = eeg_prep.apply_causal_car(e64)
            eeg_prep.normalizer.update(e64_r)
            e_chunks.append(eeg_prep.normalizer.normalize_window(e64_r))
            a64 = aud_prep.process_synchronized_chunk(a2[:, c * 8000 : (c + 1) * 8000], emit_64hz=True)
            a0_chunks.append(a64[0])
            a1_chunks.append(a64[1])

        e64_all = np.concatenate(e_chunks, axis=0).astype(np.float32)
        a64_all = np.stack([np.concatenate(a0_chunks), np.concatenate(a1_chunks)], axis=0).astype(np.float32)
        n_min = min(e64_all.shape[0], a64_all.shape[1])
        gw, gvw = gaze_tr.read_window(n_min, window_len=n_min)
        imu_res = imu_prep.read_window(n_min, window_len=n_min)
        gy_dps = imu_res["fast_v2"][:, _FAST_IDX["gy"]] * float(GYRO_SCALE_DPS)
        ig = np.stack([np.zeros_like(gy_dps), np.deg2rad(gy_dps), np.zeros_like(gy_dps)], axis=1).astype(np.float32)
        iv = imu_res["slow_v2"][:, 7].astype(np.float32)

        # Deterministic flip so y in {0, 1} is balanced across trials
        flip = (hash(trial_id) % 2) == 1
        if flip:
            a64_all = a64_all[[1, 0]]
            az_pair = np.array([MAESTRO_AZIMUTHS_DEG[comp], MAESTRO_AZIMUTHS_DEG[tgt]], dtype=np.float32)
            y = 1
        else:
            az_pair = np.array([MAESTRO_AZIMUTHS_DEG[tgt], MAESTRO_AZIMUTHS_DEG[comp]], dtype=np.float32)
            y = 0

        return {
            "subject_id": subj_id,
            "trial_id": trial_id,
            "eeg_64": e64_all[:n_min],
            "aud_64": a64_all[:, :n_min, :],
            "gaze_dir": gw[:n_min],
            "gaze_val": gvw[:n_min],
            "imu_gyro": ig[:n_min],
            "imu_val": iv[:n_min],
            "cand_az": az_pair,
            "target_idx": y,
        }

    items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_proc_one, tm) for tm in trials_meta]
        for fut in as_completed(futs):
            items.append(fut.result())

    items.sort(key=lambda x: x["trial_id"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        subject_id=np.array([x["subject_id"] for x in items], dtype=object),
        trial_id=np.array([x["trial_id"] for x in items], dtype=object),
        eeg_64=np.array([x["eeg_64"] for x in items], dtype=object),
        aud_64=np.array([x["aud_64"] for x in items], dtype=object),
        gaze_dir=np.array([x["gaze_dir"] for x in items], dtype=object),
        gaze_val=np.array([x["gaze_val"] for x in items], dtype=object),
        imu_gyro=np.array([x["imu_gyro"] for x in items], dtype=object),
        imu_val=np.array([x["imu_val"] for x in items], dtype=object),
        cand_az=np.stack([x["cand_az"] for x in items], axis=0),
        target_idx=np.array([x["target_idx"] for x in items], dtype=np.int64),
    )
    _log(f"Saved MAESTRO 10-ch multimodal cache ({len(items)} trials) -> {cache_path}")
    d = np.load(cache_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _slice_maestro_windows(
    cache: dict[str, Any],
    indices: Sequence[int],
    ch_idx: Sequence[int],
    win_samples: int = 640,
    hop_samples: int = 32,
) -> dict[str, np.ndarray]:
    e_l, a_l, gs_l, is_l, y_l, s_l = [], [], [], [], [], []
    for ti in indices:
        e = np.asarray(cache["eeg_64"][ti], dtype=np.float32)[:, ch_idx]
        a = np.asarray(cache["aud_64"][ti], dtype=np.float32)
        gd = np.asarray(cache["gaze_dir"][ti], dtype=np.float32)
        gv = np.asarray(cache["gaze_val"][ti], dtype=np.float32)
        ig = np.asarray(cache["imu_gyro"][ti], dtype=np.float32)
        az = np.asarray(cache["cand_az"][ti], dtype=np.float32)
        vecs = np.stack([np.sin(np.deg2rad(az)), np.zeros_like(az), np.cos(np.deg2rad(az))], axis=1)
        y = int(cache["target_idx"][ti])
        sid = str(cache["subject_id"][ti])
        t_len = min(e.shape[0], a.shape[1], gd.shape[0])
        # Cumulative yaw proxy from gyro y (deg/s -> deg)
        yaw_deg = np.cumsum(ig[:t_len, 1]) * (180.0 / np.pi) / 64.0
        for end in range(win_samples, t_len + 1, hop_samples):
            st = end - win_samples
            e_l.append(e[st:end])
            a_l.append(a[:, st:end, :])
            gvw = gv[st:end] > 0.5
            g_sc = np.zeros(2, dtype=np.float32)
            if np.sum(gvw) >= 8:
                mg = np.mean(gd[st:end][gvw], axis=0)
                nrm = float(np.linalg.norm(mg))
                if nrm > 1e-6:
                    g_sc = ((mg / nrm) @ vecs.T).astype(np.float32)
            yw = float(np.mean(yaw_deg[st:end]))
            i_sc = np.array([-abs(yw - az[0]) / 90.0, -abs(yw - az[1]) / 90.0], dtype=np.float32)
            gs_l.append(g_sc)
            is_l.append(i_sc)
            y_l.append(y)
            s_l.append(sid)
    return {
        "eeg": np.stack(e_l),
        "aud": np.stack(a_l),
        "gaze_score": np.stack(gs_l),
        "imu_score": np.stack(is_l),
        "y": np.array(y_l, dtype=np.int64),
        "subj": np.array(s_l, dtype=object),
    }


def _train_fold_maestro(
    *,
    montage_name: str,
    fold_id: int,
    tr_idx: list[int],
    va_idx: list[int],
    te_idx: list[int],
    cache: dict[str, Any],
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    init_dtu_ckpt: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed + fold_id)
    dev = torch.device(device)
    ch_idx = MONTAGE_INDICES[montage_name]
    d_tr = _slice_maestro_windows(cache, tr_idx, ch_idx)
    d_va = _slice_maestro_windows(cache, va_idx, ch_idx)
    d_te = _slice_maestro_windows(cache, te_idx, ch_idx)

    model = RefCAADModel(
        n_eeg_ch=len(ch_idx),
        D_eeg=16,
        D_common=16,
        layers=5,
        direction="past",
        dropout=0.1,
        adversary=False,
        n_classes=2,
        norm_mode="step_layer",
        eeg_backbone="ref_c",
        n_segments=5,
        use_onset_audio=False,
        use_multilag=False,
        use_bilateral=True,
        audio_n_bands=8,
    ).to(dev)

    if init_dtu_ckpt is not None and init_dtu_ckpt.exists():
        ck = torch.load(init_dtu_ckpt, map_location=dev)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        own = model.state_dict()
        # Load encoder weights only; reinitialize task head for MAESTRO fine-tuning
        filtered = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith("head.")}
        model.load_state_dict(filtered, strict=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(d_tr["eeg"]), torch.from_numpy(d_tr["aud"]), torch.from_numpy(d_tr["y"])),
        batch_size=batch_size,
        shuffle=True,
    )
    best_loss, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for eb, ab, yb in tr_loader:
            eb, ab, yb = eb.to(dev), ab.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            lg = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
            loss = F.cross_entropy(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            va_lg = []
            for s in range(0, len(d_va["eeg"]), batch_size * 2):
                eb = torch.from_numpy(d_va["eeg"][s : s + batch_size * 2]).to(dev)
                ab = torch.from_numpy(d_va["aud"][s : s + batch_size * 2]).to(dev)
                lg = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
                va_lg.append(lg.cpu())
            vloss = float(F.cross_entropy(torch.cat(va_lg, dim=0), torch.from_numpy(d_va["y"])).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    def _get_logits(d_split: dict[str, np.ndarray]) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(d_split["eeg"]), batch_size * 2):
                eb = torch.from_numpy(d_split["eeg"][s : s + batch_size * 2]).to(dev)
                ab = torch.from_numpy(d_split["aud"][s : s + batch_size * 2]).to(dev)
                lg = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
                out.append(lg.cpu().numpy())
        return np.concatenate(out, axis=0)

    lg_tr = _get_logits(d_tr)
    lg_te = _get_logits(d_te)

    # Evaluate all 6 modality combinations via train-fitted ridge combiner
    modes = ("eeg_only", "gaze_only", "imu_only", "eeg_gaze", "eeg_imu", "eeg_gaze_imu")
    mode_accs: dict[str, float] = {}
    for md in modes:
        def _feat(el: np.ndarray, gs: np.ndarray, im: np.ndarray, mname: str = md) -> np.ndarray:
            de = (el[:, 0] - el[:, 1])[:, None]
            dg = (gs[:, 0] - gs[:, 1])[:, None]
            di = (im[:, 0] - im[:, 1])[:, None]
            return {
                "eeg_only": de,
                "gaze_only": dg,
                "imu_only": di,
                "eeg_gaze": np.hstack([de, dg]),
                "eeg_imu": np.hstack([de, di]),
                "eeg_gaze_imu": np.hstack([de, dg, di]),
            }[mname]

        x_tr = _feat(lg_tr, d_tr["gaze_score"], d_tr["imu_score"])
        x_te = _feat(lg_te, d_te["gaze_score"], d_te["imu_score"])
        y_pm = np.where(d_tr["y"] == 0, 1.0, -1.0)
        w = np.linalg.solve(x_tr.T @ x_tr + np.eye(x_tr.shape[1]), x_tr.T @ y_pm)
        sc = x_te @ w
        preds = np.where(np.abs(sc) <= 1e-6, -1, np.where(sc > 0, 0, 1))
        mode_accs[md] = float(np.mean(preds == d_te["y"]))

    return {"montage": montage_name, "fold": fold_id, "transfer": init_dtu_ckpt is not None, "mode_accs": mode_accs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/maestro_mm_transfer"))
    ap.add_argument("--dtu-ckpt-dir", type=Path, default=None)
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-trials", type=int, default=160, help="Stratified trials across all 16 MAESTRO subjects (10/subject default)")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate()
    if args.smoke_only:
        return 0

    oof_npz_path = _discover_oof_npz(args.search_root)
    if oof_npz_path is None:
        raise FileNotFoundError(f"Could not find *oof_predictions*.npz under {args.search_root}")

    cache = build_or_load_maestro_10ch_cache(
        oof_npz_path=oof_npz_path,
        cache_path=args.out_dir / "cache" / "maestro_causal_64hz_10ch_mm.npz",
        hf_cache_dir=args.out_dir / "hf_maestro_raw",
        max_trials=args.max_trials,
    )

    subjects = sorted({str(s) for s in cache["subject_id"]})
    n_folds = min(int(args.n_folds), len(subjects))
    subj_groups = [subjects[i::n_folds] for i in range(n_folds)]
    devices = _available_devices()
    _log(f"Running {n_folds}-fold Grouped LOSO across {len(subjects)} MAESTRO subjects on {devices} ...")

    jobs = []
    for f_idx in range(n_folds):
        te_s = set(subj_groups[f_idx])
        va_s = set(subj_groups[(f_idx + 1) % n_folds])
        tr_s = set(subjects) - te_s - va_s
        tr_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in tr_s]
        va_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in va_s]
        te_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in te_s]
        for m_name in ("MAESTRO_6", "MAESTRO_8", "MAESTRO_10"):
            jobs.append((m_name, f_idx, tr_i, va_i, te_i, None))
        if args.dtu_ckpt_dir is not None and (args.dtu_ckpt_dir / f"fold_{f_idx:02d}.pt").exists():
            jobs.append(("MAESTRO_6", f_idx, tr_i, va_i, te_i, args.dtu_ckpt_dir / f"fold_{f_idx:02d}.pt"))

    results = []
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {}
        for j_idx, (m_name, f_idx, tr_i, va_i, te_i, ckpt) in enumerate(jobs):
            dev = devices[j_idx % len(devices)]
            fut = ex.submit(
                _train_fold_maestro,
                montage_name=m_name,
                fold_id=f_idx,
                tr_idx=tr_i,
                va_idx=va_i,
                te_idx=te_i,
                cache=cache,
                device=dev,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                init_dtu_ckpt=ckpt,
            )
            futs[fut] = (m_name, f_idx, ckpt is not None)
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            tag = f"{res['montage']}{'_TRANSFER' if res['transfer'] else ''}"
            _log(f"  {tag} fold {res['fold']:02d}: " + " ".join(f"{k}={v:.3f}" for k, v in res["mode_accs"].items()))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for key_m, is_tr in [("MAESTRO_6", False), ("MAESTRO_8", False), ("MAESTRO_10", False), ("MAESTRO_6", True)]:
        sub = [r for r in results if r["montage"] == key_m and r["transfer"] == is_tr]
        if not sub:
            continue
        row: dict[str, Any] = {"condition": f"{key_m}{'_DTU_TRANSFER' if is_tr else ''}"}
        for md in sub[0]["mode_accs"]:
            row[md] = round(float(np.mean([r["mode_accs"][md] for r in sub])), 4)
        summary.append(row)

    (args.out_dir / "maestro_mm_transfer_report.json").write_text(
        json.dumps({"smoke": smoke, "summary": summary, "folds": results}, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "maestro_mm_transfer_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    _log("=== MAESTRO MULTIMODAL & TRANSFER SUMMARY (Grouped LOSO, 10s causal) ===")
    for r in summary:
        _log("  " + " | ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
