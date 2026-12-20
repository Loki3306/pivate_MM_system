"""EXP-05A–D: Multi-Timescale Prefix-Causal EEG & Transition Evidence Network (TEN) Suite.

Runs the four factorized transition experiments on continuous 30s (`1920`-sample @ 64 Hz)
MAESTRO streams and raw 64 Hz splices (zero synthetic turns) over frozen calibrated V3:
  - EXP-05A: Temporal EEG (`0.5s, 1s, 2s, 5s, 10s`) + Gaze + V3 step-response curves &
             first `>= 2`-hop crossover latency.
  - EXP-05B: Modality-specific transition evidence (`EEG-only`, `Gaze-only`,
             `Gaze-stationary-head |omega_yaw|<5 deg/s`, `IMU-only`, `EEG+Gaze`, `EEG+IMU`, `All`)
             measured via Transition AUROC, AUPRC, and Destination Accuracy.
  - EXP-05C: `TransitionEvidenceNet` (TEN) trained with V3 frozen (`zero_all` verified).
  - EXP-05D: Equalized controller comparison (`v3_argmax`, `shared_sticky_hmm`,
             `transition_hmm`, `ten_dest_hmm_5state`) under identical `simulate_gain_trajectory`.

Usage:
  python -u scripts/104_exp05_transition_suite.py \\
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \\
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \\
      --regime both --out-dir /kaggle/working/v3_exp05_suite
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import contextlib
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import GYRO_SCALE_DPS
from src.deployment.attention_controller import (
    CausalHMMController,
    DestinationAwareHMMController,
    TransitionModulatedHMMController,
    compute_event_switch_metrics,
    simulate_gain_trajectory,
)
from src.models.transition_evidence_net import (
    EEG_MULTISCALE_HORIZONS_64HZ,
    TEN_FEATURE_DIM,
    PrefixCausalMultiScaleEEGNet,
    TransitionEvidenceNet,
    build_ten_features,
    compute_ten_loss,
    make_raw_64hz_spliced_trials,
    stitch_continuous_30s_trials,
)
from src.models.v3_unified_multimodal import (
    _F_IDX,
    _S_IDX,
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)
from src.preprocessing.candidate_relative_geometry import extract_headset_gaze_unit_vectors

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")


def _binary_auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Fast exact rank-based AUROC and step-wise AUPRC (no sklearn dependency)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, float(n_pos / max(1, len(yt)))
    order = np.argsort(-ys, kind="mergesort")
    y_sorted = yt[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    auroc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1)
    auprc = float(np.sum(prec[y_sorted == 1]) / n_pos)
    return auroc, auprc


def _train_multiscale_eeg_fold(
    eeg_tr: np.ndarray,
    aud_tr: np.ndarray,
    y_tr: np.ndarray,
    eeg_va: np.ndarray,
    aud_va: np.ndarray,
    y_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 32,
    seed: int = 42,
) -> PrefixCausalMultiScaleEEGNet:
    """Train `PrefixCausalMultiScaleEEGNet` on continuous 30s `(M, 1920, ...)` trials."""
    torch.manual_seed(int(seed))
    model = PrefixCausalMultiScaleEEGNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4, min_lr=1e-5)

    eeg_tr_t = torch.from_numpy(eeg_tr).to(device=device, dtype=torch.float32)
    aud_tr_t = torch.from_numpy(aud_tr).to(device=device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)

    eeg_va_t = torch.from_numpy(eeg_va).to(device=device, dtype=torch.float32)
    aud_va_t = torch.from_numpy(aud_va).to(device=device, dtype=torch.float32)
    y_va_t = torch.from_numpy(y_va).to(device=device, dtype=torch.long)

    best_loss = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    n_tr = eeg_tr_t.shape[0]
    k_cand = aud_tr_t.shape[1]
    gen = torch.Generator(device=device).manual_seed(int(seed))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_horizons = (64, 128, 320, 640)

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s0 in range(0, n_tr, int(batch_size)):
            b = perm[s0 : s0 + int(batch_size)]
            bsz = int(b.numel())
            slot_perm = torch.argsort(torch.rand((bsz, k_cand), generator=gen, device=device), dim=1)
            inv_perm = torch.argsort(slot_perm, dim=1)
            ab_p = torch.gather(aud_tr_t[b], 1, slot_perm.view(bsz, k_cand, 1, 1).expand(-1, -1, aud_tr_t.shape[2], aud_tr_t.shape[3]))
            yp = inv_perm[torch.arange(bsz, device=device), y_tr_t[b]]

            opt.zero_grad(set_to_none=True)
            sel_hops = [5, 11, 19] if eeg_tr_t.shape[1] <= 640 else [8, 18, 30, 45, 55]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                h_sel = model.forward_all_hops(eeg_tr_t[b], ab_p, hops_to_eval=sel_hops, horizons_64hz=train_horizons)
                yb = yp.unsqueeze(1).unsqueeze(-1).expand(-1, h_sel.shape[1], h_sel.shape[3])
                loss = F.cross_entropy(h_sel.float().permute(0, 1, 3, 2).reshape(-1, h_sel.shape[2]), yb.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            va_hops = [5, 11, 19] if eeg_va_t.shape[1] <= 640 else [15, 25, 35, 45, 55]
            va_mh = []
            for s0 in range(0, eeg_va_t.shape[0], int(batch_size)):
                va_mh.append(model.forward_all_hops(eeg_va_t[s0 : s0 + int(batch_size)], aud_va_t[s0 : s0 + int(batch_size)], hops_to_eval=va_hops, horizons_64hz=train_horizons))
            va_cat = torch.cat(va_mh, dim=0)
            yv = y_va_t.unsqueeze(1).unsqueeze(-1).expand(-1, va_cat.shape[1], va_cat.shape[3])
            vl = float(F.cross_entropy(va_cat.float().permute(0, 1, 3, 2).reshape(-1, va_cat.shape[2]), yv.reshape(-1)).item())
            sch.step(vl)
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 8:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _infer_multiscale_eeg(
    model: PrefixCausalMultiScaleEEGNet,
    eeg_np: np.ndarray,
    aud_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    chunks = []
    use_amp = device.type == "cuda"
    bs = int(batch_size) if use_amp else 8
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for s0 in range(0, len(eeg_np), bs):
            eb = torch.from_numpy(eeg_np[s0 : s0 + bs]).to(device=device, dtype=torch.float32)
            ab = torch.from_numpy(aud_np[s0 : s0 + bs]).to(device=device, dtype=torch.float32)
            chunks.append(model.forward_all_hops(eb, ab).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _crossover_latency_2hop(scores_btk: np.ndarray, y_post: np.ndarray, h_switch: np.ndarray, hop_sec: float = 0.5) -> tuple[float, float]:
    """Return `(median_crossover_sec, miss_rate)` for first `>= 2`-hop argmax == y_post."""
    lats = []
    misses = 0
    for i in range(scores_btk.shape[0]):
        h0 = int(h_switch[i])
        yt = int(y_post[i])
        preds = scores_btk[i, h0:].argmax(axis=-1)
        det = None
        for idx in range(len(preds) - 1):
            if int(preds[idx]) == yt and int(preds[idx + 1]) == yt:
                det = idx
                break
        if det is not None:
            lats.append((det + 1) * hop_sec)
        else:
            misses += 1
    p50 = float(np.median(lats)) if lats else float("nan")
    return p50, float(misses / max(1, scores_btk.shape[0]))


def _train_ten_fold(
    f_tr: np.ndarray,
    y_dest_tr: np.ndarray,
    y_haz_tr: np.ndarray,
    f_va: np.ndarray,
    y_dest_va: np.ndarray,
    y_haz_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 64,
    seed: int = 42,
) -> TransitionEvidenceNet:
    torch.manual_seed(int(seed))
    model = TransitionEvidenceNet(in_dim=int(f_tr.shape[-1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    xtr = torch.from_numpy(f_tr).to(device=device, dtype=torch.float32)
    ydtr = torch.from_numpy(y_dest_tr).to(device=device, dtype=torch.long)
    yhtr = torch.from_numpy(y_haz_tr).to(device=device, dtype=torch.float32)
    xva = torch.from_numpy(f_va).to(device=device, dtype=torch.float32)
    ydva = torch.from_numpy(y_dest_va).to(device=device, dtype=torch.long)
    yhva = torch.from_numpy(y_haz_va).to(device=device, dtype=torch.float32)

    best_loss = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=device).manual_seed(int(seed))
    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(xtr.shape[0], generator=gen, device=device)
        for s0 in range(0, xtr.shape[0], int(batch_size)):
            b = perm[s0 : s0 + int(batch_size)]
            xb = xtr[b].clone()
            # Modality dropout during TEN training so no single sensor becomes a crutch
            drop_r = torch.rand((xb.shape[0], 3), generator=gen, device=device)
            if bool((drop_r[:, 0] < 0.15).any()):
                xb[drop_r[:, 0] < 0.15, :, :, 0:12] = 0.0
            if bool((drop_r[:, 1] < 0.15).any()):
                xb[drop_r[:, 1] < 0.15, :, :, 12:14] = 0.0
            if bool((drop_r[:, 2] < 0.15).any()):
                xb[drop_r[:, 2] < 0.15, :, :, 14:15] = 0.0
            opt.zero_grad(set_to_none=True)
            loss = compute_ten_loss(model(xb), ydtr[b], yhtr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(compute_ten_loss(model(xva), ydva, yhva).item())
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _mask_ten_modalities(x_ten: np.ndarray, arm: str) -> np.ndarray:
    """Zero out modalities cleanly for EXP-05B ablation arms (`16` TEN dims)."""
    out = np.array(x_ten, copy=True)
    if arm == "all_modalities":
        return out
    if arm == "eeg_only":
        out[:, :, :, 12:16] = 0.0
    elif arm in ("gaze_only", "gaze_stationary_head"):
        out[:, :, :, 0:12] = 0.0
        out[:, :, :, 14] = 0.0  # zero head speed
    elif arm == "imu_only":
        out[:, :, :, 0:14] = 0.0
    elif arm == "eeg_plus_gaze":
        out[:, :, :, 14] = 0.0
    elif arm == "eeg_plus_imu":
        out[:, :, :, 12:14] = 0.0
    else:
        raise ValueError(f"Unknown EXP-05B arm: {arm}")
    return out


def run_exp05_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_win: np.ndarray,
    aud_win: np.ndarray,
    g_unit_win: np.ndarray,
    g_val_win: np.ndarray,
    ry_win: np.ndarray,
    ig_yaw_win: np.ndarray,
    iv_win: np.ndarray,
    win_feats_v3: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    ckpt_dir: Path,
    seeds: list[int],
    device: torch.device | None = None,
    devices: list[str] | None = None,
    streams_per_gpu: int = 2,
    eeg_epochs: int = 8,
    ten_epochs: int = 20,
) -> dict[str, Any]:
    """Run EXP-05A, EXP-05B, EXP-05C, and EXP-05D for one CV regime across all available GPUs."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    if devices is None:
        if device is not None:
            devices = [str(device)]
        elif torch.cuda.is_available():
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        else:
            devices = ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            for _ in range(max(1, int(streams_per_gpu))):
                slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    exp5a_keys = ("eeg_0.5s", "eeg_1.0s", "eeg_2.0s", "eeg_5.0s", "eeg_10.0s", "world_gaze", "frozen_v3")
    exp5b_arms = ("eeg_only", "gaze_only", "gaze_stationary_head", "imu_only", "eeg_plus_gaze", "eeg_plus_imu", "all_modalities")
    ctrl_names = ("v3_argmax", "shared_sticky_hmm", "transition_hmm", "ten_dest_hmm_5state")

    fold_results: list[dict[str, Any] | None] = [None] * len(splits)

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fname, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(dev_str)
        t_fold0 = time.perf_counter()
        stream_ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with stream_ctx:
            # Continuous 30s (1920-sample) streams
            eeg_tr, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, tr_idx)
            aud_tr_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, tr_idx)
            aud_tr = np.ascontiguousarray(np.transpose(aud_tr_tkm, (0, 2, 3, 1)))
            eeg_va, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, va_idx)
            aud_va_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, va_idx)
            aud_va = np.ascontiguousarray(np.transpose(aud_va_tkm, (0, 2, 3, 1)))
            eeg_te, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, te_idx)
            aud_te_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, te_idx)
            aud_te = np.ascontiguousarray(np.transpose(aud_te_tkm, (0, 2, 3, 1)))

            gu_tr, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, tr_idx)
            gv_tr, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, tr_idx)
            ry_tr, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, tr_idx)
            ig_tr, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, tr_idx)
            iv_tr, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, tr_idx)

            gu_va, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, va_idx)
            gv_va, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, va_idx)
            ry_va, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, va_idx)
            ig_va, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, va_idx)
            iv_va, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, va_idx)

            gu_te, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, te_idx)
            gv_te, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, te_idx)
            ry_te, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, te_idx)
            ig_te, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, te_idx)
            iv_te, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, te_idx)

            x_tr_v3, y_tr, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, tr_idx)
            x_va_v3, y_va, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, va_idx)
            x_te_v3, y_te, s_te, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, te_idx)

            # Load frozen calibrated V3
            v3_models: list[V3RichLatentUnifiedNet] = []
            for sv in seeds:
                cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
                m = V3RichLatentUnifiedNet().to(dev)
                m.load_state_dict(torch.load(str(cp), map_location=dev, weights_only=True))
                m.eval()
                v3_models.append(m)
            temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

            def _infer_v3(x_arr: np.ndarray) -> np.ndarray:
                chunks = []
                with torch.no_grad():
                    for b0 in range(0, len(x_arr), 256):
                        xt = torch.from_numpy(x_arr[b0 : b0 + 256]).to(device=dev, dtype=torch.float32)
                        chunks.append(np.mean([mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in v3_models], axis=0))
                return np.concatenate(chunks, axis=0)

            # Train prefix-causal multi-scale EEG model on 640-sample windows
            bs_eeg = 64 if dev.type == "cuda" else 8
            aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
            aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
            ms_eeg = _train_multiscale_eeg_fold(
                eeg_win[tr_idx], aud_tr_w, y_all[tr_idx],
                eeg_win[va_idx], aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
            )

            # Raw 64 Hz splices (zero synthetic turns)
            def _splice_bundle(x_v3_a: np.ndarray, y_a: np.ndarray, e_a: np.ndarray, a_a: np.ndarray, gu_a: np.ndarray, gv_a: np.ndarray, ry_a: np.ndarray, ig_a: np.ndarray, iv_a: np.ndarray, seed_s: int):
                yt_t = torch.from_numpy(y_a)
                part = s96._make_partner(yt_t).numpy()
                g = torch.Generator().manual_seed(int(seed_s))
                h_sw_t, _ = s96.sample_switch_params(len(y_a), device=torch.device("cpu"), generator=g)
                h_sw = h_sw_t.numpy().astype(np.int64)
                x_v3_sw, _ = s100.make_raw_spliced_trajectories_no_synth(
                    torch.from_numpy(x_v3_a[part]), yt_t[part], torch.from_numpy(x_v3_a), yt_t, h_sw_t
                )
                return (
                    x_v3_sw.numpy().astype(np.float32),
                    make_raw_64hz_spliced_trials(e_a[part], e_a, h_sw),
                    make_raw_64hz_spliced_trials(a_a[part], a_a, h_sw, time_axis=3),
                    make_raw_64hz_spliced_trials(gu_a[part], gu_a, h_sw),
                    make_raw_64hz_spliced_trials(gv_a[part], gv_a, h_sw),
                    make_raw_64hz_spliced_trials(ry_a[part], ry_a, h_sw),
                    make_raw_64hz_spliced_trials(ig_a[part], ig_a, h_sw),
                    make_raw_64hz_spliced_trials(iv_a[part], iv_a, h_sw),
                    h_sw,
                )

            xv3_tr_sw, eeg_tr_sw, aud_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw, h_tr_sw = _splice_bundle(
                x_tr_v3, y_tr, eeg_tr, aud_tr, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr, 1000 + fold_id
            )
            xv3_va_sw, eeg_va_sw, aud_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw, h_va_sw = _splice_bundle(
                x_va_v3, y_va, eeg_va, aud_va, gu_va, gv_va, ry_va, ig_va, iv_va, 2000 + fold_id
            )
            xv3_te_sw, eeg_te_sw, aud_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw, h_te_sw = _splice_bundle(
                x_te_v3, y_te, eeg_te, aud_te, gu_te, gv_te, ry_te, ig_te, iv_te, 20260 + seeds[0] % 97
            )

            # Infer V3 & Multi-Scale EEG on steady + spliced
            p_tr_st, p_tr_sw = s101.softmax_np(_infer_v3(x_tr_v3), temp_t), s101.softmax_np(_infer_v3(xv3_tr_sw), temp_t)
            p_va_st, p_va_sw = s101.softmax_np(_infer_v3(x_va_v3), temp_t), s101.softmax_np(_infer_v3(xv3_va_sw), temp_t)
            p_te_st, p_te_sw = s101.softmax_np(_infer_v3(x_te_v3), temp_t), s101.softmax_np(_infer_v3(xv3_te_sw), temp_t)

            ms_tr_st, ms_tr_sw = _infer_multiscale_eeg(ms_eeg, eeg_tr, aud_tr, dev), _infer_multiscale_eeg(ms_eeg, eeg_tr_sw, aud_tr_sw, dev)
            ms_va_st, ms_va_sw = _infer_multiscale_eeg(ms_eeg, eeg_va, aud_va, dev), _infer_multiscale_eeg(ms_eeg, eeg_va_sw, aud_va_sw, dev)
            ms_te_st, ms_te_sw = _infer_multiscale_eeg(ms_eeg, eeg_te, aud_te, dev), _infer_multiscale_eeg(ms_eeg, eeg_te_sw, aud_te_sw, dev)

            ten_tr_st = build_ten_features(p_tr_st, ms_tr_st, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr)
            ten_tr_sw = build_ten_features(p_tr_sw, ms_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw)
            ten_va_st = build_ten_features(p_va_st, ms_va_st, gu_va, gv_va, ry_va, ig_va, iv_va)
            ten_va_sw = build_ten_features(p_va_sw, ms_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw)
            ten_te_st = build_ten_features(p_te_st, ms_te_st, gu_te, gv_te, ry_te, ig_te, iv_te)
            ten_te_sw = build_ten_features(p_te_sw, ms_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw)

            f_5a_sw, f_5a_st = {}, {}
            for idx_h, key_h in enumerate(("eeg_0.5s", "eeg_1.0s", "eeg_2.0s", "eeg_5.0s", "eeg_10.0s")):
                f_5a_sw[key_h] = ms_te_sw[:, :, :, idx_h]
                f_5a_st[key_h] = ms_te_st[:, :, :, idx_h]
            f_5a_sw["world_gaze"] = ten_te_sw[:, :, :, 12]
            f_5a_st["world_gaze"] = ten_te_st[:, :, :, 12]
            f_5a_sw["frozen_v3"] = p_te_sw
            f_5a_st["frozen_v3"] = p_te_st

            # Targets for TEN: destination speaker at every hop + transition window [h_sw, h_sw+6)
            def _ten_targets(y_pre_a: np.ndarray, h_arr: np.ndarray, t_hops: int = 60) -> tuple[np.ndarray, np.ndarray]:
                part = s96._make_partner(torch.from_numpy(y_pre_a)).numpy()
                yd = np.zeros((len(y_pre_a), t_hops), dtype=np.int64)
                yh = np.zeros((len(y_pre_a), t_hops), dtype=np.float32)
                for i in range(len(y_pre_a)):
                    h0 = int(h_arr[i])
                    yd[i, :h0] = int(y_pre_a[part[i]])
                    yd[i, h0:] = int(y_pre_a[i])
                    yh[i, h0 : min(t_hops, h0 + 6)] = 1.0
                return yd, yh

            yd_tr_sw, yh_tr_sw = _ten_targets(y_tr, h_tr_sw)
            yd_va_sw, yh_va_sw = _ten_targets(y_va, h_va_sw)
            yd_te_sw, yh_te_sw = _ten_targets(y_te, h_te_sw)

            yd_tr_all = np.concatenate([np.broadcast_to(y_tr[:, None], (len(y_tr), 60)), yd_tr_sw], axis=0)
            yh_tr_all = np.concatenate([np.zeros((len(y_tr), 60), dtype=np.float32), yh_tr_sw], axis=0)
            yd_va_all = np.concatenate([np.broadcast_to(y_va[:, None], (len(y_va), 60)), yd_va_sw], axis=0)
            yh_va_all = np.concatenate([np.zeros((len(y_va), 60), dtype=np.float32), yh_va_sw], axis=0)

            f_tr_all = np.concatenate([ten_tr_st, ten_tr_sw], axis=0)
            f_va_all = np.concatenate([ten_va_st, ten_va_sw], axis=0)
            f_te_all = np.concatenate([ten_te_st, ten_te_sw], axis=0)
            yd_te_all = np.concatenate([np.broadcast_to(y_te[:, None], (len(y_te), 60)), yd_te_sw], axis=0)
            yh_te_all = np.concatenate([np.zeros((len(y_te), 60), dtype=np.float32), yh_te_sw], axis=0)

            # EXP-05B/C: Train 1 modality-dropout TEN model per fold & evaluate all 7 ablation arms
            stat_mask_te = (np.max(f_te_all[:, :, :, 14], axis=-1) < 0.0873)
            ten_full_model = _train_ten_fold(
                f_tr_all, yd_tr_all, yh_tr_all, f_va_all, yd_va_all, yh_va_all,
                device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id,
            )
            f_5b: dict[str, dict[str, np.ndarray]] = {}
            for arm in exp5b_arms:
                te_m = _mask_ten_modalities(f_te_all, arm)
                with torch.no_grad():
                    out_te = ten_full_model(torch.from_numpy(te_m).to(device=dev, dtype=torch.float32))
                    ph = out_te["hazard_prob"].cpu().numpy()
                    pd = out_te["dest_probs"].cpu().numpy()
                f_5b[arm] = {"yh": yh_te_all, "ph": ph, "yd": yd_te_all, "pd": pd, "stat": stat_mask_te}

            with torch.no_grad():
                z_out = ten_full_model(torch.zeros((2, 60, p_te_st.shape[-1], TEN_FEATURE_DIM), device=dev))
                qd = z_out["dest_probs"].cpu().numpy()
                f_zero_spread = float(np.max(np.abs(qd - 0.25)))

                out_st_ten = ten_full_model(torch.from_numpy(ten_te_st).to(device=dev, dtype=torch.float32))
                out_sw_ten = ten_full_model(torch.from_numpy(ten_te_sw).to(device=dev, dtype=torch.float32))
                hz_st, q_st = out_st_ten["hazard_prob"].cpu().numpy(), out_st_ten["dest_probs"].cpu().numpy()
                hz_sw, q_sw = out_sw_ten["hazard_prob"].cpu().numpy(), out_sw_ten["dest_probs"].cpu().numpy()

            # EXP-05D Equalized Controller Comparison
            p_shared_st = s103.compute_shared_posterior_batch(x_te_v3, p_te_st, hz_st)
            p_shared_sw = s103.compute_shared_posterior_batch(xv3_te_sw, p_te_sw, hz_sw)

            def _roll_5state(ps_arr: np.ndarray, hz_arr: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
                pr = np.zeros(ps_arr.shape[:2], dtype=np.int64)
                for bi in range(ps_arr.shape[0]):
                    c5 = DestinationAwareHMMController(k_cand=ps_arr.shape[-1])
                    for ti in range(ps_arr.shape[1]):
                        pr[bi, ti] = int(c5.update(ps_arr[bi, ti], float(hz_arr[bi, ti]), q_arr[bi, ti])["selected"])
                return pr

            f_5d = {
                "v3_argmax": {"st_p": p_te_st.argmax(axis=-1), "sw_p": p_te_sw.argmax(axis=-1)},
                "shared_sticky_hmm": {
                    "st_p": s103._rollout_decision_rule("shared_sticky_hmm", p_shared_st, hz_st),
                    "sw_p": s103._rollout_decision_rule("shared_sticky_hmm", p_shared_sw, hz_sw),
                },
                "transition_hmm": {
                    "st_p": s103._rollout_decision_rule("shared_transition_hmm", p_shared_st, hz_st),
                    "sw_p": s103._rollout_decision_rule("shared_transition_hmm", p_shared_sw, hz_sw),
                },
                "ten_dest_hmm_5state": {"st_p": _roll_5state(p_te_st, hz_st, q_st), "sw_p": _roll_5state(p_te_sw, hz_sw, q_sw)},
            }
            if dev.type == "cuda" and stream_obj is not None:
                stream_obj.synchronize()

            fold_results[fi] = {
                "5a_sw": f_5a_sw, "5a_st": f_5a_st, "5b": f_5b, "5d": f_5d,
                "zero_spread": f_zero_spread, "y_te": y_te, "s_te": s_te, "h_te_sw": h_te_sw,
            }
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{len(splits)} ({dev_str}) done ({time.perf_counter() - t_fold0:.1f}s)")

    s80._log(f"[{regime_name.upper()}] Dispatching {len(splits)} folds across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(len(splits), slots, _fold_job)

    # Deterministic fold-order aggregation
    exp5a_sigs: dict[str, list[np.ndarray]] = {k: [] for k in exp5a_keys}
    exp5a_st_sigs: dict[str, list[np.ndarray]] = {k: [] for k in exp5a_keys}
    exp5b_scores: dict[str, dict[str, list[np.ndarray]]] = {a: {"yh": [], "ph": [], "yd": [], "pd": [], "stat": []} for a in exp5b_arms}
    exp5d_acc: dict[str, dict[str, list[np.ndarray]]] = {c: {"st_p": [], "sw_p": []} for c in ctrl_names}
    all_y_te, all_s_te, all_y_post, all_h_sw = [], [], [], []
    zero_ten_max_spread = 0.0

    for fr in fold_results:
        assert fr is not None
        for k in exp5a_keys:
            exp5a_sigs[k].append(fr["5a_sw"][k])
            exp5a_st_sigs[k].append(fr["5a_st"][k])
        for arm in exp5b_arms:
            for fk in ("yh", "ph", "yd", "pd", "stat"):
                exp5b_scores[arm][fk].append(fr["5b"][arm][fk])
        for cname in ctrl_names:
            exp5d_acc[cname]["st_p"].append(fr["5d"][cname]["st_p"])
            exp5d_acc[cname]["sw_p"].append(fr["5d"][cname]["sw_p"])
        zero_ten_max_spread = max(zero_ten_max_spread, fr["zero_spread"])
        all_y_te.append(fr["y_te"])
        all_s_te.append(fr["s_te"])
        all_y_post.append(fr["y_te"])
        all_h_sw.append(fr["h_te_sw"])

    y_te_cat = np.concatenate(all_y_te)
    s_te_cat = np.concatenate(all_s_te)
    y_post_cat = np.concatenate(all_y_post)
    h_sw_cat = np.concatenate(all_h_sw)

    # Summarize EXP-05A
    exp5a_res = {}
    for sig_k in exp5a_sigs:
        sw_cat = np.concatenate(exp5a_sigs[sig_k], axis=0)
        st_cat = np.concatenate(exp5a_st_sigs[sig_k], axis=0)
        st_acc = float(np.mean(st_cat[:, 20:].argmax(axis=-1) == y_te_cat[:, None]))
        p50_x, miss_x = _crossover_latency_2hop(sw_cat, y_post_cat, h_sw_cat)
        curve = {}
        for dt_s, off_h in (("0.5s", 1), ("1.0s", 2), ("2.0s", 4), ("3.0s", 6), ("5.0s", 10), ("10.0s", 20)):
            hits = [float(sw_cat[i, min(59, int(h_sw_cat[i]) + off_h - 1)].argmax() == int(y_post_cat[i])) for i in range(len(y_post_cat))]
            curve[dt_s] = float(np.mean(hits))
        exp5a_res[sig_k] = {"steady_hop_acc": st_acc, "p50_crossover_sec": p50_x, "miss_rate": miss_x, "curve": curve}

    # Summarize EXP-05B & EXP-05C
    exp5b_res = {}
    for arm in exp5b_arms:
        yh_c = np.concatenate(exp5b_scores[arm]["yh"])
        ph_c = np.concatenate(exp5b_scores[arm]["ph"])
        yd_c = np.concatenate(exp5b_scores[arm]["yd"])
        pd_c = np.concatenate(exp5b_scores[arm]["pd"])
        stat_c = np.concatenate(exp5b_scores[arm]["stat"])
        if arm == "gaze_stationary_head":
            m_sel = stat_c
            yh_e, ph_e, yd_e, pd_e = yh_c[m_sel], ph_c[m_sel], yd_c[m_sel], pd_c[m_sel]
        else:
            yh_e, ph_e, yd_e, pd_e = yh_c.ravel(), ph_c.ravel(), yd_c.reshape(-1), pd_c.reshape(-1, pd_c.shape[-1])
        auroc, auprc = _binary_auroc_auprc(yh_e, ph_e)
        dest_acc = float(np.mean(pd_e.argmax(axis=-1) == yd_e)) if len(yd_e) > 0 else 0.0
        exp5b_res[arm] = {"transition_auroc": auroc, "transition_auprc": auprc, "dest_acc_4way": dest_acc}

    # Summarize EXP-05D
    exp5d_res = {}
    k_cand = int(exp5a_st_sigs["frozen_v3"][0].shape[-1])
    for cname in ctrl_names:
        st_arr = np.concatenate(exp5d_acc[cname]["st_p"], axis=0)
        sw_arr = np.concatenate(exp5d_acc[cname]["sw_p"], axis=0)
        m = compute_event_switch_metrics(st_arr, y_te_cat, sw_arr, y_post_cat, h_sw_cat)
        ci_lo, ci_hi = s103._subject_bootstrap_ci(st_arr, y_te_cat, s_te_cat, n_boot=500, seed=seeds[0])
        g_st = simulate_gain_trajectory(st_arr, k_cand=k_cand)
        g_sw = simulate_gain_trajectory(sw_arr, k_cand=k_cand)
        m["steady_30s_ci95_lo"] = ci_lo
        m["steady_30s_ci95_hi"] = ci_hi
        m["mean_max_channel_gain_step_db_per_hop"] = 0.5 * (g_st["mean_max_channel_gain_step_db_per_hop"] + g_sw["mean_max_channel_gain_step_db_per_hop"])
        exp5d_res[cname] = m

    return {
        "exp05a_step_response": exp5a_res,
        "exp05b_modality_ablation": exp5b_res,
        "exp05c_ten_zero_all_spread": zero_ten_max_spread,
        "exp05d_controllers": exp5d_res,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-05A-D Transition Evidence Network & Step-Response Suite")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--eeg-epochs", type=int, default=35)
    p.add_argument("--ten-epochs", type=int, default=12)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_exp05_suite")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    with np.load(str(args.b2_npz), allow_pickle=True) as zb:
        eeg_win = np.asarray(zb["eeg"], dtype=np.float32)
        aud_raw = np.asarray(zb["audio" if "audio" in zb.files else "aud"], dtype=np.float32)
        aud_win = np.ascontiguousarray(np.transpose(aud_raw, (0, 2, 1, 3)))  # (N, T, K, M) for 30s stitching
    with np.load(str(args.mh_oof)) as zm:
        ea_np = {128: zm["ea_128"].astype(np.float32), 320: zm["ea_320"].astype(np.float32), 640: zm["ea_640"].astype(np.float32)}
    with np.load(str(args.oof_npz), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(args.imu_npz)) as zi:
        imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
        imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
    with np.load(str(args.gaze_npz)) as zg:
        seq_c = zg["seq_causal"].astype(np.float32)

    g_unit_win, g_val_win = extract_headset_gaze_unit_vectors(seq_c)
    ry_win = imu_s[:, :, _S_IDX["rel_yaw_rad"]].astype(np.float32)
    ig_yaw_win = np.deg2rad(imu_f[:, :, _F_IDX["gz_corr_s"]] * float(GYRO_SCALE_DPS)).astype(np.float32)
    iv_win = ((imu_s[:, :, _S_IDX["sample_valid"]] > 0.5) & has_imu[:, None]).astype(bool)

    win_feats_v3 = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=32, validate_linear_acc=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    report: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        s80._log(f"[{rname.upper()}] Running EXP-05A-D suite...")
        res = run_exp05_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win,
            g_unit_win=g_unit_win, g_val_win=g_val_win, ry_win=ry_win, ig_yaw_win=ig_yaw_win, iv_win=iv_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds, devices=devices, streams_per_gpu=2,
            eeg_epochs=args.eeg_epochs, ten_epochs=args.ten_epochs,
        )
        report["regimes"][rname] = res

        print(f"\n=== EXP-05A STEP-RESPONSE [{rname.upper()}] ===")
        for sk, sv in res["exp05a_step_response"].items():
            c = sv["curve"]
            print(f"  {sk:<12} | steady={sv['steady_hop_acc']:.4f} | P50_xover={sv['p50_crossover_sec']:.2f}s miss={100*sv['miss_rate']:.1f}% | 0.5s={c['0.5s']:.3f} 1s={c['1.0s']:.3f} 2s={c['2.0s']:.3f} 5s={c['5.0s']:.3f} 10s={c['10.0s']:.3f}")

        print(f"\n=== EXP-05B/C MODALITY TRANSITION ABLATION [{rname.upper()}] (TEN zero_all spread={res['exp05c_ten_zero_all_spread']:.2e}) ===")
        for ak, av in res["exp05b_modality_ablation"].items():
            print(f"  {ak:<22} | AUROC={av['transition_auroc']:.4f} | AUPRC={av['transition_auprc']:.4f} | DestAcc={av['dest_acc_4way']:.4f}")

        print(f"\n=== EXP-05D CONTROLLERS [{rname.upper()}] ===")
        for ck, cv in res["exp05d_controllers"].items():
            print(f"  {ck:<22} | 30s={cv['steady_acc_30s']:.3f}[{cv['steady_30s_ci95_lo']:.2f},{cv['steady_30s_ci95_hi']:.2f}] | DebFA={cv['debounced_events_per_hour']:6.1f} | Miss={100*cv['miss_rate']:4.1f}% P50={cv['p50_latency_sec']:.2f}s ESD={cv['expected_switch_duration_sec']:.2f}s | Step={cv['mean_max_channel_gain_step_db_per_hop']:.3f}")

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "exp05_transition_suite.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved EXP-05 report to {out_json} ({report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
