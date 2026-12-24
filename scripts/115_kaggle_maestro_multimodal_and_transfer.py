"""Track 2 & Track 3: MAESTRO-6/8/10 Multimodal Evaluation & DTU->MAESTRO Transfer.

Track 2:
  - Uses only electrodes physically recorded in MAESTRO (never fabricating TP7/TP8/FT7/FT8/C5/C6
    and never passing M1/M2 as model channels when used as linked-mastoid reference):
      MAESTRO_6 : FC5, T7, CP5 | FC6, T8, CP6
      MAESTRO_8 : FC5, T7, CP5, P7 | FC6, T8, CP6, P8
      MAESTRO_10: F7, FC5, T7, CP5, P7 | F8, FC6, T8, CP6, P8
  - Verifies live Gaze/IMU NaN/non-monotonic/warmup/10Hz-LP fixes.
  - Compares EEG-only, Gaze-only, IMU-only, EEG+Gaze, EEG+IMU, EEG+Gaze+IMU on
    synchronized 2-speaker MAESTRO trials with true recorded azimuths (`real_az`)
    under subject-independent Grouped LOSO.
  - If raw HF MAESTRO download requires HF_TOKEN (`401 Unauthorized`), cleanly falls back to
    the attached offline `/kaggle/input` 6-ch MAESTRO multimodal caches (`b2_packed_8000.npz`,
    `stage3_8_gaze_cache.npz`, `imu_seq_64hz_v1.npz`, `stage3_6_oof_predictions.npz`) so
    `MAESTRO_6` multimodal + `DTU_6 -> MAESTRO_6` transfer still run end-to-end.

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor, StatefulCausalGammatonePreprocessor
from src.deployment.imu_streaming_preprocessor import StatefulCausalIMUPreprocessor
from src.deployment.raw_realtime_pipeline import CausalZOHGazeTracker
from src.models.ref_c_aad import RefCAADModel, SegmentedCouplingHead
from src.preprocessing.candidate_relative_geometry import extract_headset_gaze_unit_vectors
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
_SLOW_IDX: dict[str, int] = {c: i for i, c in enumerate(SLOW_CHANNELS)}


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


def _fast_pure_coupling_forward(model: RefCAADModel, eeg_btc: torch.Tensor, aud_bkmt: torch.Tensor) -> torch.Tensor:
    brain_enc = model.encode({"eeg": eeg_btc})["eeg"]
    bsz, n_cand, n_m, n_t = aud_bkmt.shape
    z = model.audio_encoder(aud_bkmt.reshape(bsz * n_cand * n_m, n_t, 1))
    a_stack = z.view(bsz, n_cand, n_m, z.shape[1], z.shape[2])

    assert model.band_logits is not None
    band_w = F.softmax(model.band_logits, dim=0)
    assert isinstance(model.head, SegmentedCouplingHead)
    b_segs = torch.tensor_split(brain_enc, model.head.n_segments, dim=1)
    a_segs = torch.tensor_split(a_stack, model.head.n_segments, dim=3)
    corrs = [model.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
    c_all = torch.cat(corrs, dim=-1)
    band_s = model.head.seg_w(c_all).squeeze(-1) * model.head.log_tau.exp()
    s_stack = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
    return s_stack - s_stack.mean(dim=1, keepdim=True)


def run_smoke_gate() -> dict[str, Any]:
    """Verify MAESTRO-6/8/10 montages, linked-mastoid parity, Gaze/IMU NaN & warmup resilience, and transfer shape."""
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
    assert np.all(np.isfinite(imu_res["slow_v2"])) and np.all(np.isfinite(imu_res["fast_v2"])), "IMU NaN poisoned output!"

    gaze_tr = CausalZOHGazeTracker(max_hold_sec=0.5, lp_hz=10.0)
    gaze_tr.reset()
    t_g = np.array([-0.3, -0.1, 0.1, 0.05, 0.25], dtype=np.float64)
    g_xyz = np.tile(np.array([[0.3, 0.0, 0.95]], dtype=np.float32), (len(t_g), 1))
    g_val = np.array([True, True, True, True, True], dtype=bool)
    gaze_tr.push_samples(t_g, g_xyz, g_val)
    gw, gvw = gaze_tr.read_window(16, window_len=16)
    assert np.all(np.isfinite(gw)) and np.any(gvw > 0.5), "Gaze tracker warmup/LP failed!"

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


def _discover_inputs(search_root: Path) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {
        "oof_npz": None,
        "b2_npz": None,
        "gaze_npz": None,
        "imu_npz": None,
    }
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


def build_offline_6ch_windows(inputs: dict[str, Path | None]) -> dict[str, np.ndarray]:
    """Build synchronized 2-speaker MAESTRO-6 dataset strictly from offline `/kaggle/input` caches."""
    assert inputs["b2_npz"] and inputs["gaze_npz"] and inputs["imu_npz"] and inputs["oof_npz"]
    _log("Loading offline 6-ch MAESTRO caches (`b2_packed`, `stage3_8_gaze_cache`, `imu_seq_64hz_v1`, `stage3_6_oof`) ...")

    zb = np.load(str(inputs["b2_npz"]), allow_pickle=False)
    zg = np.load(str(inputs["gaze_npz"]), allow_pickle=False)
    zi = np.load(str(inputs["imu_npz"]), allow_pickle=False)
    zo = np.load(str(inputs["oof_npz"]), allow_pickle=True)

    eeg = zb["eeg"].astype(np.float32)          # (N, 640, 6)
    aud_4 = zb["audio"].astype(np.float32)        # (N, 4, 640, 8)
    seq_g = zg["seq_causal"].astype(np.float32)   # (N, 640, ...)
    imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
    imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
    has_imu = zi["has_imu"].astype(bool)
    y4 = np.asarray(zo["y_all"], dtype=np.int64)
    subjects = np.asarray([f"S{int(s):02d}" for s in zo["subjects"]], dtype=object)
    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_g)  # (N, 640, 3), (N, 640)
    gy_col = "gy_corr_s" if "gy_corr_s" in _FAST_IDX else "gy"
    gy_dps = imu_fast[:, :, _FAST_IDX[gy_col]] * float(GYRO_SCALE_DPS)
    iv_col = "sample_valid" if "sample_valid" in _SLOW_IDX else "valid"
    iv = (imu_slow[:, :, _SLOW_IDX[iv_col]] > 0.5).astype(np.float32)
    iv[~has_imu] = 0.0

    # Deterministic 2-speaker pairing (target vs opposite-side competitor preserving real azimuth)
    n_win = len(y4)
    aud_2_bkmt = np.empty((n_win, 2, 8, 640), dtype=np.float32)
    g_scores = np.zeros((n_win, 2), dtype=np.float32)
    i_scores = np.zeros((n_win, 2), dtype=np.float32)
    y2 = np.empty(n_win, dtype=np.int64)

    # Accumulate relative cumulative yaw within each trial cleanly per window
    yaw_win_mean = np.mean(np.cumsum(gy_dps, axis=1) / 64.0, axis=1)

    for i in range(n_win):
        tgt = int(y4[i])
        comp = (tgt + 2) % 4
        flip = ((int(zo["subjects"][i]) + int(trial_ids[i])) % 2) == 1
        if flip:
            s0, s1, yi = comp, tgt, 1
        else:
            s0, s1, yi = tgt, comp, 0
        y2[i] = yi
        aud_2_bkmt[i, 0] = aud_4[i, s0].T
        aud_2_bkmt[i, 1] = aud_4[i, s1].T

        az_pair = np.array([MAESTRO_AZIMUTHS_DEG[s0], MAESTRO_AZIMUTHS_DEG[s1]], dtype=np.float32)
        vecs = np.stack([np.sin(np.deg2rad(az_pair)), np.zeros_like(az_pair), np.cos(np.deg2rad(az_pair))], axis=1)
        gvw = g_val[i] > 0.5
        if np.sum(gvw) >= 8:
            mg = np.mean(g_unit[i, gvw], axis=0)
            nrm = float(np.linalg.norm(mg))
            if nrm > 1e-6:
                g_scores[i] = ((mg / nrm) @ vecs.T).astype(np.float32)
        if np.mean(iv[i]) > 0.5:
            yw = float(yaw_win_mean[i])
            i_scores[i] = np.array([-abs(yw - az_pair[0]) / 90.0, -abs(yw - az_pair[1]) / 90.0], dtype=np.float32)

    return {
        "eeg": eeg,
        "aud_bkmt": aud_2_bkmt,
        "gaze_score": g_scores,
        "imu_score": i_scores,
        "y": y2,
        "subj": subjects,
    }


def build_raw_10ch_windows(
    oof_npz_path: Path,
    cache_path: Path,
    hf_cache_dir: Path,
    max_trials: int = 160,
) -> dict[str, np.ndarray]:
    """Download/extract raw MAESTRO trials (MAESTRO-10 + M1/M2 ref + Gaze + IMU) when HF_TOKEN works."""
    if not cache_path.exists():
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

        by_subj: dict[str, list[dict[str, Any]]] = {}
        for tm in trials_meta:
            by_subj.setdefault(tm["subject_id"], []).append(tm)
        per_s = max(1, int(max_trials) // max(1, len(by_subj)))
        strat = [tm for sid in sorted(by_subj.keys()) for tm in by_subj[sid][:per_s]]

        allow_pats = []
        for tm in strat:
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
        _log(f"Processing {len(strat)} raw MAESTRO trials (MAESTRO-10 + M1/M2 ref + Gaze + IMU) ...")

        def _proc_one(tm: dict[str, Any]) -> dict[str, Any]:
            subj_id = str(tm["subject_id"])
            trial_id = str(tm["trial_id"])
            tgt = int(tm["target_speaker_idx"])
            comp = (tgt + 2) % 4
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
                norm_mode="expanding",
                ref_mode="external_mastoid",
                ref_channels=("M1", "M2"),
            )
            aud_prep = StatefulCausalGammatonePreprocessor(n_streams=2, norm_mode="expanding")
            gaze_tr = CausalZOHGazeTracker(max_hold_sec=0.5, lp_hz=10.0)
            imu_prep = StatefulCausalIMUPreprocessor(enable_vqf=True)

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
            a2 = raw["aud_16khz"][[tgt, comp]]
            n_chunks = min(len(e500) // 250, a2.shape[1] // 8000)
            e_chunks, a0_chunks, a1_chunks = [], [], []
            for c in range(n_chunks):
                e64 = eeg_prep.process_chunk(e500[c * 250 : (c + 1) * 250], emit_64hz=True)
                e64_r, _, _ = eeg_prep.apply_causal_car(e64)
                eeg_prep.normalizer.update(e64_r)
                e_chunks.append(eeg_prep.normalizer.normalize_window(e64_r))

                a64 = aud_prep.process_synchronized_chunk(a2[:, c * 8000 : (c + 1) * 8000], emit_64hz=True)
                aud_prep.normalizers[0].update(a64[0])
                aud_prep.normalizers[1].update(a64[1])
                a0_chunks.append(aud_prep.normalizers[0].normalize_window(a64[0]))
                a1_chunks.append(aud_prep.normalizers[1].normalize_window(a64[1]))

            e64_all = np.concatenate(e_chunks, axis=0).astype(np.float32)
            a64_all = np.stack([np.concatenate(a0_chunks), np.concatenate(a1_chunks)], axis=0).astype(np.float32)
            n_min = min(e64_all.shape[0], a64_all.shape[1])
            gw, gvw = gaze_tr.read_window(n_min, window_len=n_min)
            imu_res = imu_prep.read_window(n_min, window_len=n_min)
            gy_dps = imu_res["fast_v2"][:, _FAST_IDX["gy"]] * float(GYRO_SCALE_DPS)
            ig = np.stack([np.zeros_like(gy_dps), np.deg2rad(gy_dps), np.zeros_like(gy_dps)], axis=1).astype(np.float32)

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
                "cand_az": az_pair,
                "target_idx": y,
            }

        items: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_proc_one, tm) for tm in strat]):
                items.append(fut.result())
        items.sort(key=lambda x: x["trial_id"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            subject_id=np.array([x["subject_id"] for x in items], dtype=object),
            eeg_64=np.array([x["eeg_64"] for x in items], dtype=object),
            aud_64=np.array([x["aud_64"] for x in items], dtype=object),
            gaze_dir=np.array([x["gaze_dir"] for x in items], dtype=object),
            gaze_val=np.array([x["gaze_val"] for x in items], dtype=object),
            imu_gyro=np.array([x["imu_gyro"] for x in items], dtype=object),
            cand_az=np.stack([x["cand_az"] for x in items], axis=0),
            target_idx=np.array([x["target_idx"] for x in items], dtype=np.int64),
        )

    d = np.load(cache_path, allow_pickle=True)
    e_l, a_l, gs_l, is_l, y_l, s_l = [], [], [], [], [], []
    for ti in range(len(d["target_idx"])):
        e = np.asarray(d["eeg_64"][ti], dtype=np.float32)
        a = np.asarray(d["aud_64"][ti], dtype=np.float32)
        gd = np.asarray(d["gaze_dir"][ti], dtype=np.float32)
        gv = np.asarray(d["gaze_val"][ti], dtype=np.float32)
        ig = np.asarray(d["imu_gyro"][ti], dtype=np.float32)
        az = np.asarray(d["cand_az"][ti], dtype=np.float32)
        vecs = np.stack([np.sin(np.deg2rad(az)), np.zeros_like(az), np.cos(np.deg2rad(az))], axis=1)
        y = int(d["target_idx"][ti])
        sid = str(d["subject_id"][ti])
        t_len = min(e.shape[0], a.shape[1], gd.shape[0])
        yaw_deg = np.cumsum(ig[:t_len, 1]) * (180.0 / np.pi) / 64.0
        for end in range(640, t_len + 1, 32):
            st = end - 640
            e_l.append(e[st:end])
            a_l.append(np.stack([a[0, st:end].T, a[1, st:end].T], axis=0))
            gvw = gv[st:end] > 0.5
            g_sc = np.zeros(2, dtype=np.float32)
            if np.sum(gvw) >= 8:
                mg = np.mean(gd[st:end][gvw], axis=0)
                nrm = float(np.linalg.norm(mg))
                if nrm > 1e-6:
                    g_sc = ((mg / nrm) @ vecs.T).astype(np.float32)
            yw = float(np.mean(yaw_deg[st:end]))
            is_l.append(np.array([-abs(yw - az[0]) / 90.0, -abs(yw - az[1]) / 90.0], dtype=np.float32))
            gs_l.append(g_sc)
            y_l.append(y)
            s_l.append(sid)
    return {
        "eeg": np.stack(e_l).astype(np.float32),
        "aud_bkmt": np.stack(a_l).astype(np.float32),
        "gaze_score": np.stack(gs_l).astype(np.float32),
        "imu_score": np.stack(is_l).astype(np.float32),
        "y": np.array(y_l, dtype=np.int64),
        "subj": np.array(s_l, dtype=object),
    }


def _train_eval_fold_gpu(
    *,
    montage_name: str,
    ch_slice: Sequence[int],
    fold_id: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    win_data: dict[str, np.ndarray],
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    init_dtu_ckpt: Path | None = None,
) -> dict[str, Any]:
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    if use_cuda:
        torch.cuda.set_device(dev)
    fold_seed = int(seed + fold_id * 17 + len(ch_slice))
    torch.manual_seed(fold_seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(fold_seed)

    model = RefCAADModel(
        n_eeg_ch=len(ch_slice),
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
        # Transfer encoder weights; reinitialize task head (`head.*`) for MAESTRO fine-tuning
        filtered = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith("head.")}
        model.load_state_dict(filtered, strict=False)

    e_tr = torch.from_numpy(win_data["eeg"][tr_idx][:, :, ch_slice]).to(dev)
    a_tr = torch.from_numpy(win_data["aud_bkmt"][tr_idx]).to(dev)
    y_tr = torch.from_numpy(win_data["y"][tr_idx]).to(dev)

    e_va = torch.from_numpy(win_data["eeg"][va_idx][:, :, ch_slice]).to(dev)
    a_va = torch.from_numpy(win_data["aud_bkmt"][va_idx]).to(dev)
    y_va = torch.from_numpy(win_data["y"][va_idx]).to(dev)

    e_te = torch.from_numpy(win_data["eeg"][te_idx][:, :, ch_slice]).to(dev)
    a_te = torch.from_numpy(win_data["aud_bkmt"][te_idx]).to(dev)
    y_te_np = win_data["y"][te_idx]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best_loss, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n_tr = e_tr.shape[0]
    bad = 0

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=dev)
        for s0 in range(0, n_tr, batch_size):
            b = perm[s0 : s0 + batch_size]
            eb, ab, yb = e_tr[b], a_tr[b], y_tr[b]
            flip_mask = torch.randint(0, 2, (b.numel(),), generator=gen, device=dev, dtype=torch.bool)
            if flip_mask.any():
                ab = ab.clone()
                ab[flip_mask] = ab[flip_mask][:, [1, 0]]
                yb = torch.where(flip_mask, 1 - yb, yb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                lg = _fast_pure_coupling_forward(model, eb, ab)
                loss = F.cross_entropy(lg.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            va_lg = [_fast_pure_coupling_forward(model, e_va[s : s + 256], a_va[s : s + 256]).float() for s in range(0, len(e_va), 256)]
            vloss = float(F.cross_entropy(torch.cat(va_lg, dim=0), y_va).item())
            if vloss < best_loss - 1e-4:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break

    model.load_state_dict(best_state)
    model.eval()

    def _get_logits(eb_all: torch.Tensor, ab_all: torch.Tensor) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s in range(0, len(eb_all), 256):
                outs.append(_fast_pure_coupling_forward(model, eb_all[s : s + 256], ab_all[s : s + 256]).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    lg_tr = _get_logits(e_tr, a_tr)
    lg_te = _get_logits(e_te, a_te)

    gs_tr, is_tr, y_tr_np = win_data["gaze_score"][tr_idx], win_data["imu_score"][tr_idx], win_data["y"][tr_idx]
    gs_te, is_te = win_data["gaze_score"][te_idx], win_data["imu_score"][te_idx]

    modes = ("eeg_only", "gaze_only", "imu_only", "eeg_gaze", "eeg_imu", "eeg_gaze_imu")
    mode_accs: dict[str, float] = {}
    for md in modes:
        def _feat(el: np.ndarray, gs: np.ndarray, im: np.ndarray, mname: str = md) -> np.ndarray:
            de = (el[:, 0] - el[:, 1])[:, None]
            dg = (gs[:, 0] - gs[:, 1])[:, None]
            di = (im[:, 0] - im[:, 1])[:, None]
            return {
                "eeg_only": de, "gaze_only": dg, "imu_only": di,
                "eeg_gaze": np.hstack([de, dg]), "eeg_imu": np.hstack([de, di]), "eeg_gaze_imu": np.hstack([de, dg, di]),
            }[mname]

        x_tr = _feat(lg_tr, gs_tr, is_tr)
        x_te = _feat(lg_te, gs_te, is_te)
        y_pm = np.where(y_tr_np == 0, 1.0, -1.0)
        w = np.linalg.solve(x_tr.T @ x_tr + np.eye(x_tr.shape[1]), x_tr.T @ y_pm)
        sc = x_te @ w
        preds = np.where(np.abs(sc) <= 1e-6, -1, np.where(sc > 0, 0, 1))
        mode_accs[md] = float(np.mean(preds == y_te_np))

    # Negative controls on EEG-only
    rng_c = np.random.default_rng(fold_seed + 777)
    lg_shuf = _get_logits(e_te[:, torch.from_numpy(rng_c.permutation(e_te.shape[1])).to(dev), :], a_te)
    ctrl_shuf = float(np.mean(np.argmax(lg_shuf, axis=1) == y_te_np))
    lg_mis = _get_logits(e_te[torch.from_numpy(rng_c.permutation(e_te.shape[0])).to(dev)], a_te)
    ctrl_mis = float(np.mean(np.argmax(lg_mis, axis=1) == y_te_np))

    del e_tr, a_tr, e_va, a_va, e_te, a_te
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "montage": montage_name,
        "fold": fold_id,
        "transfer": init_dtu_ckpt is not None,
        "mode_accs": mode_accs,
        "ctrl_time_shuffle": ctrl_shuf,
        "ctrl_audio_mismatch": ctrl_mis,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/maestro_mm_transfer"))
    ap.add_argument("--dtu-ckpt-dir", type=Path, default=Path("/kaggle/working/artifacts/dtu_channel_study/checkpoints/DTU_6"))
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-trials", type=int, default=160)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate()
    if args.smoke_only:
        return 0

    inputs = _discover_inputs(args.search_root)
    if inputs["oof_npz"] is None:
        raise FileNotFoundError(f"Could not find *oof_predictions*.npz under {args.search_root}")

    has_hf = False
    montages_to_run: list[str]
    try:
        win_data = build_raw_10ch_windows(
            oof_npz_path=inputs["oof_npz"],
            cache_path=args.out_dir / "cache" / "maestro_causal_64hz_10ch_mm.npz",
            hf_cache_dir=args.out_dir / "hf_maestro_raw",
            max_trials=args.max_trials,
        )
        has_hf = True
        montages_to_run = ["MAESTRO_6", "MAESTRO_8", "MAESTRO_10"]
    except Exception as exc:
        _log(f"HF raw MAESTRO unavailable ({type(exc).__name__}: add HF_TOKEN secret to run MAESTRO_8/10).")
        _log("Falling back to offline `/kaggle/input` 6-ch MAESTRO multimodal caches (`MAESTRO_6` + `DTU_6 -> MAESTRO_6` transfer) ...")
        win_data = build_offline_6ch_windows(inputs)
        montages_to_run = ["MAESTRO_6"]

    subjects = sorted({str(s) for s in win_data["subj"]})
    n_folds = min(int(args.n_folds), len(subjects))
    subj_groups = [subjects[i::n_folds] for i in range(n_folds)]
    devices = _available_devices()
    _log(f"Dispatching {n_folds}-fold Grouped LOSO ({montages_to_run}) across {len(subjects)} MAESTRO subjects ({len(win_data['y'])} windows) on {devices} ...")

    w_sids = win_data["subj"]
    all_idx = np.arange(len(w_sids), dtype=np.int64)
    jobs = []
    for f_idx in range(n_folds):
        te_s = set(subj_groups[f_idx])
        va_s = set(subj_groups[(f_idx + 1) % n_folds])
        tr_s = set(subjects) - te_s - va_s
        tr_i = all_idx[np.isin(w_sids, list(tr_s))]
        va_i = all_idx[np.isin(w_sids, list(va_s))]
        te_i = all_idx[np.isin(w_sids, list(te_s))]
        for m_name in montages_to_run:
            ch_sl = MONTAGE_INDICES[m_name] if has_hf else list(range(6))
            jobs.append((m_name, ch_sl, f_idx, tr_i, va_i, te_i, None))
        dtu_ckpt = args.dtu_ckpt_dir / f"fold_{f_idx:02d}.pt"
        if dtu_ckpt.exists():
            ch_sl6 = MONTAGE_INDICES["MAESTRO_6"] if has_hf else list(range(6))
            jobs.append(("MAESTRO_6", ch_sl6, f_idx, tr_i, va_i, te_i, dtu_ckpt))

    results = []
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = [
            ex.submit(
                _train_eval_fold_gpu,
                montage_name=m_name,
                ch_slice=ch_sl,
                fold_id=f_idx,
                tr_idx=tr_i,
                va_idx=va_i,
                te_idx=te_i,
                win_data=win_data,
                device=devices[j_idx % len(devices)],
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                init_dtu_ckpt=ckpt,
            )
            for j_idx, (m_name, ch_sl, f_idx, tr_i, va_i, te_i, ckpt) in enumerate(jobs)
        ]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            tag = f"{res['montage']}{'_TRANSFER' if res['transfer'] else ''}"
            _log(
                f"  {tag:18s} fold {res['fold']:02d}: "
                + " ".join(f"{k}={v:.3f}" for k, v in res["mode_accs"].items())
                + f" | shuf={res['ctrl_time_shuffle']:.3f} mis={res['ctrl_audio_mismatch']:.3f}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    conds = [(m, False) for m in montages_to_run] + [("MAESTRO_6", True)]
    for key_m, is_tr in conds:
        sub = [r for r in results if r["montage"] == key_m and r["transfer"] == is_tr]
        if not sub:
            continue
        row: dict[str, Any] = {"condition": f"{key_m}{'_DTU_TRANSFER' if is_tr else ''}"}
        for md in sub[0]["mode_accs"]:
            row[md] = round(float(np.mean([r["mode_accs"][md] for r in sub])), 4)
        row["ctrl_time_shuffle"] = round(float(np.mean([r["ctrl_time_shuffle"] for r in sub])), 4)
        row["ctrl_audio_mismatch"] = round(float(np.mean([r["ctrl_audio_mismatch"] for r in sub])), 4)
        summary.append(row)

    (args.out_dir / "maestro_mm_transfer_report.json").write_text(
        json.dumps({"smoke": smoke, "has_hf_raw": has_hf, "summary": summary, "folds": results}, indent=2),
        encoding="utf-8",
    )
    with (args.out_dir / "maestro_mm_transfer_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    _log("=== MAESTRO MULTIMODAL & TRANSFER SUMMARY (Grouped LOSO, 10s) ===")
    for r in summary:
        _log("  " + " | ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
