"""EXP-06: Strictly Controlled One-Factor-at-a-Time Switching Ablation (06A–06I).

Fixes all methodological & parity requirements over frozen calibrated V3 (`v3_steady_exp01_v2`):
  - **Cross-fitted V3 training inputs**: Every TEN training/val/test trajectory uses strictly
    out-of-sample V3 predictions (`p_oof`) from a V3 model that never trained on that trial.
  - **30s-continuous whitening parity**: `causal_whiten_batch_64hz` is applied to continuous 30s
    streams first, and 10s training windows are sliced from those whitened 30s streams.
  - **True 1-factor-at-a-time arms**:
      06A_base_ten         : 16-dim TEN + hard targets + BCE hazard + 5-state HMM
      06B_alpha_db         : + 17th dim (8-12 Hz alpha change in dB vs preceding 5s-tau EMA)
      06C_short_long_kl    : + 18th dim (1s vs 10s EEG KL divergence)
      06D_soft_dest_3phase : + 3-phase soft dual-encoding destination targets (Carta et al.)
      06E_binary_crf       : + 2-state [STEADY, TRANSITION] binary linear-chain CRF
      06F_causal_whiten    : + 30s-continuous causal_whiten_batch_64hz on EEG
      06G_v2_distill       : + V2 ea_640 KL distillation on whitened PrefixCausalMultiScaleEEGNet
      06H_seq_llr_only     : + leaky sequential log-evidence accumulator (bypass-free seq_only=True)
      06I_combined_ctrl    : + combined 5-state HMM + sequential LLR accumulator

Usage:
  python -u scripts/105_exp06_switching_ablation.py \
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \
      --regime both --out-dir /kaggle/working/v3_exp06_switching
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import GYRO_SCALE_DPS
from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    compute_event_switch_metrics,
    simulate_asymmetric_gain_trajectory,
    simulate_gain_trajectory,
)
from src.deployment.subject_calibration import causal_whiten_batch_64hz
from src.models.transition_evidence_net import (
    PrefixCausalMultiScaleEEGNet,
    TransitionEvidenceNet,
    build_ten_features_v2,
    build_three_phase_dest_targets,
    compute_ten_loss,
    compute_ten_loss_v2,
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
s104 = importlib.import_module("scripts.104_exp05_transition_suite")


def _whiten_30s_and_slice_windows(
    eeg_win: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct continuous 30s trials, apply causal_whiten_batch_64hz, and slice 10s windows.

    Guarantees identical causal whitening state between 10s training windows and 30s inference.
    Returns `(eeg_30s_whitened, eeg_10s_windows_from_30s)`.
    """
    eeg_30s, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, indices)
    eeg_30s_wh = causal_whiten_batch_64hz(eeg_30s)
    # Standard MAESTRO 5 overlapping 10s windows per 30s trial: starts at 0, 320, 640, 960, 1280
    slices = [eeg_30s_wh[:, s0 : s0 + 640, :] for s0 in (0, 320, 640, 960, 1280)]
    eeg_10s_wh = np.stack(slices, axis=1).reshape(-1, 640, eeg_win.shape[-1]).astype(np.float32)
    return eeg_30s_wh, eeg_10s_wh


def _train_distilled_multiscale_eeg(
    eeg_tr: np.ndarray,
    aud_tr: np.ndarray,
    y_tr: np.ndarray,
    ea640_tr: np.ndarray,
    eeg_va: np.ndarray,
    aud_va: np.ndarray,
    y_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 128,
    lambda_distill: float = 0.5,
    distill_temp: float = 1.5,
    seed: int = 42,
) -> PrefixCausalMultiScaleEEGNet:
    """Train PrefixCausalMultiScaleEEGNet with V2 ea_640 KL distillation on 10s horizon."""
    torch.manual_seed(int(seed))
    model = PrefixCausalMultiScaleEEGNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    eeg_tr_t = torch.from_numpy(eeg_tr).to(device=device, dtype=torch.float32)
    aud_tr_t = torch.from_numpy(aud_tr).to(device=device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
    tea_tr_t = torch.from_numpy(ea640_tr).to(device=device, dtype=torch.float32)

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
    temp_d = float(distill_temp)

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
            tea_p = torch.gather(tea_tr_t[b], 1, slot_perm)

            opt.zero_grad(set_to_none=True)
            sel_hops = [5, 11, 19] if eeg_tr_t.shape[1] <= 640 else [8, 18, 30, 45, 55]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                h_sel = model.forward_all_hops(eeg_tr_t[b], ab_p, hops_to_eval=sel_hops, horizons_64hz=train_horizons)
                yb = yp.unsqueeze(1).unsqueeze(-1).expand(-1, h_sel.shape[1], h_sel.shape[3])
                loss_ce = F.cross_entropy(h_sel.float().permute(0, 1, 3, 2).reshape(-1, k_cand), yb.reshape(-1))
                stu_10s = h_sel[:, -1, :, -1].float()
                p_tea = F.softmax(tea_p / temp_d, dim=-1)
                loss_kl = F.kl_div(F.log_softmax(stu_10s / temp_d, dim=-1), p_tea, reduction="batchmean") * (temp_d * temp_d)
                loss = loss_ce + float(lambda_distill) * loss_kl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            va_hops = [5, 11, 19] if eeg_va_t.shape[1] <= 640 else [15, 25, 35, 45, 55]
            va_mh = [
                model.forward_all_hops(
                    eeg_va_t[s0 : s0 + int(batch_size)], aud_va_t[s0 : s0 + int(batch_size)],
                    hops_to_eval=va_hops, horizons_64hz=train_horizons,
                )
                for s0 in range(0, eeg_va_t.shape[0], int(batch_size))
            ]
            va_cat = torch.cat(va_mh, dim=0)
            yv = y_va_t.unsqueeze(1).unsqueeze(-1).expand(-1, va_cat.shape[1], va_cat.shape[3])
            vl = float(F.cross_entropy(va_cat.float().permute(0, 1, 3, 2).reshape(-1, k_cand), yv.reshape(-1)).item())
            sch.step(vl)
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _train_ten_v2_fold(
    f_tr: np.ndarray,
    y_dest_soft_tr: np.ndarray,
    y_haz_tr: np.ndarray,
    f_va: np.ndarray,
    y_dest_soft_va: np.ndarray,
    y_haz_va: np.ndarray,
    *,
    device: torch.device,
    use_crf: bool = True,
    epochs: int = 16,
    batch_size: int = 128,
    seed: int = 42,
) -> TransitionEvidenceNet:
    torch.manual_seed(int(seed))
    model = TransitionEvidenceNet(in_dim=int(f_tr.shape[-1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    xtr = torch.from_numpy(f_tr).to(device=device, dtype=torch.float32)
    ydtr = torch.from_numpy(y_dest_soft_tr).to(device=device, dtype=torch.float32)
    yhtr = torch.from_numpy(y_haz_tr).to(device=device, dtype=torch.float32)
    xva = torch.from_numpy(f_va).to(device=device, dtype=torch.float32)
    ydva = torch.from_numpy(y_dest_soft_va).to(device=device, dtype=torch.float32)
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
            drop_r = torch.rand((xb.shape[0], 3), generator=gen, device=device)
            if bool((drop_r[:, 0] < 0.15).any()):
                xb[drop_r[:, 0] < 0.15, :, :, 0:12] = 0.0
            if bool((drop_r[:, 1] < 0.15).any()):
                xb[drop_r[:, 1] < 0.15, :, :, 12:14] = 0.0
            if bool((drop_r[:, 2] < 0.15).any()):
                xb[drop_r[:, 2] < 0.15, :, :, 14:15] = 0.0
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = compute_ten_loss_v2(out, ydtr[b], yhtr[b], model.crf_trans, use_crf=use_crf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(compute_ten_loss_v2(model(xva), ydva, yhva, model.crf_trans, use_crf=use_crf).item())
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _roll_5state_full(
    ps_arr: np.ndarray,
    hz_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    use_seq_llr: bool = False,
    seq_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, t_hops, k_cand = ps_arr.shape
    preds = np.zeros((bsz, t_hops), dtype=np.int64)
    states = np.empty((bsz, t_hops), dtype=object)
    suspects = np.zeros((bsz, t_hops), dtype=np.int64)
    for bi in range(bsz):
        c5 = DestinationAwareHMMController(k_cand=k_cand, use_seq_llr=use_seq_llr, seq_only=seq_only)
        for ti in range(t_hops):
            res = c5.update(ps_arr[bi, ti], float(hz_arr[bi, ti]), q_arr[bi, ti])
            preds[bi, ti] = int(res["selected"])
            states[bi, ti] = res["state"]
            suspects[bi, ti] = int(res.get("suspect", res["selected"]))
    return preds, states, suspects


def _build_crossfit_v3_cache(
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    win_feats_v3: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    ckpt_dir: Path,
    cal_data: dict[str, Any],
    seeds: list[int],
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    """Compute strictly out-of-sample (cross-fitted) steady & spliced V3 probabilities per held-out fold."""
    oof_by_fold: dict[int, dict[str, Any]] = {}
    for fold_id, _fname, _tr, _va, te_idx in splits:
        x_te_v3, y_te, s_te, t_te = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, te_idx)
        v3_models: list[V3RichLatentUnifiedNet] = []
        for sv in seeds:
            cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
            m = V3RichLatentUnifiedNet().to(device)
            m.load_state_dict(torch.load(str(cp), map_location=device, weights_only=True))
            m.eval()
            v3_models.append(m)
        temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

        def _infer(x_arr: np.ndarray) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for b0 in range(0, len(x_arr), 256):
                    xt = torch.from_numpy(x_arr[b0 : b0 + 256]).to(device=device, dtype=torch.float32)
                    chunks.append(np.mean([mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in v3_models], axis=0))
            return s101.softmax_np(np.concatenate(chunks, axis=0), temp_t)

        yt_t = torch.from_numpy(y_te)
        part = s96._make_partner(yt_t).numpy()
        g = torch.Generator().manual_seed(20260 + fold_id * 97 + seeds[0] % 97)
        h_sw_t, _ = s96.sample_switch_params(len(y_te), device=torch.device("cpu"), generator=g)
        x_sw_v3, _ = s100.make_raw_spliced_trajectories_no_synth(
            torch.from_numpy(x_te_v3[part]), yt_t[part], torch.from_numpy(x_te_v3), yt_t, h_sw_t
        )
        oof_by_fold[fold_id] = {
            "te_idx": te_idx,
            "y": y_te,
            "s": s_te,
            "t": t_te,
            "part": part,
            "h_sw": h_sw_t.numpy().astype(np.int64),
            "p_st": _infer(x_te_v3),
            "p_sw": _infer(x_sw_v3.numpy().astype(np.float32)),
        }
    return oof_by_fold


def run_exp06_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_win: np.ndarray,
    aud_win: np.ndarray,
    ea640_win: np.ndarray,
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
    devices: list[str] | None = None,
    streams_per_gpu: int = 2,
    eeg_epochs: int = 12,
    ten_epochs: int = 16,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Run controlled one-factor-at-a-time EXP-06A-I switching ablation."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            for _ in range(max(1, int(streams_per_gpu))):
                slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    # Precompute strictly out-of-sample cross-fitted V3 steady & spliced predictions
    oof_dev = torch.device(devices[0])
    oof_v3 = _build_crossfit_v3_cache(splits, win_feats_v3, y_all, subjects, trial_ids, ckpt_dir, cal_data, seeds, oof_dev)

    arm_names = (
        "06A_base_ten",
        "06B_alpha_db",
        "06C_short_long_kl",
        "06D_soft_dest_3phase",
        "06E_binary_crf",
        "06F_causal_whiten",
        "06G_v2_distill",
        "06H_seq_llr_only",
        "06I_combined_ctrl",
    )
    run_count = len(splits) if max_folds is None else min(len(splits), max(1, int(max_folds)))
    fold_results: list[dict[str, Any] | None] = [None] * run_count

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fname, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(dev_str)
        t_fold0 = time.perf_counter()
        stream_ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with stream_ctx:
            # Build split bundles using strictly cross-fitted V3 predictions from other folds (when >1 fold)
            def _load_crossfit_split(split_idx: np.ndarray, is_test: bool = False):
                split_trials = set(trial_ids[split_idx].tolist())
                sub_folds = [fold_id] if (is_test or len(splits) == 1) else [fid for fid, *_ in splits if fid != fold_id]
                e_st_l, a_st_l, gu_st_l, gv_st_l, ry_st_l, ig_st_l, iv_st_l = [], [], [], [], [], [], []
                e_sw_l, a_sw_l, gu_sw_l, gv_sw_l, ry_sw_l, ig_sw_l, iv_sw_l = [], [], [], [], [], [], []
                p_st_l, p_sw_l, y_l, y_pre_l, s_l, h_l = [], [], [], [], [], []
                e_wh30_l, e_wh10_l, e_sw_wh_l = [], [], []
                for fid in sub_folds:
                    f_idx = oof_v3[fid]["te_idx"]
                    keep_m = np.ones(len(oof_v3[fid]["t"]), dtype=bool) if (is_test or len(splits) == 1) else np.isin(oof_v3[fid]["t"], list(split_trials))
                    if not np.any(keep_m):
                        continue
                    e30, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, f_idx)
                    a30_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, f_idx)
                    a30 = np.ascontiguousarray(np.transpose(a30_tkm, (0, 2, 3, 1)))
                    gu30, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, f_idx)
                    gv30, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, f_idx)
                    ry30, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, f_idx)
                    ig30, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, f_idx)
                    iv30, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, f_idx)
                    part = oof_v3[fid]["part"]
                    h_sw = oof_v3[fid]["h_sw"]

                    e_sw = make_raw_64hz_spliced_trials(e30[part], e30, h_sw)
                    e30_wh, e10_wh = _whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, f_idx)
                    e_sw_wh = causal_whiten_batch_64hz(e_sw)

                    e_st_l.append(e30[keep_m]); a_st_l.append(a30[keep_m]); gu_st_l.append(gu30[keep_m]); gv_st_l.append(gv30[keep_m])
                    ry_st_l.append(ry30[keep_m]); ig_st_l.append(ig30[keep_m]); iv_st_l.append(iv30[keep_m])
                    e_sw_l.append(e_sw[keep_m])
                    a_sw_l.append(make_raw_64hz_spliced_trials(a30[part], a30, h_sw, time_axis=3)[keep_m])
                    gu_sw_l.append(make_raw_64hz_spliced_trials(gu30[part], gu30, h_sw)[keep_m])
                    gv_sw_l.append(make_raw_64hz_spliced_trials(gv30[part], gv30, h_sw)[keep_m])
                    ry_sw_l.append(make_raw_64hz_spliced_trials(ry30[part], ry30, h_sw)[keep_m])
                    ig_sw_l.append(make_raw_64hz_spliced_trials(ig30[part], ig30, h_sw)[keep_m])
                    iv_sw_l.append(make_raw_64hz_spliced_trials(iv30[part], iv30, h_sw)[keep_m])
                    e_wh30_l.append(e30_wh[keep_m]); e_wh10_l.append(e10_wh); e_sw_wh_l.append(e_sw_wh[keep_m])
                    p_st_l.append(oof_v3[fid]["p_st"][keep_m]); p_sw_l.append(oof_v3[fid]["p_sw"][keep_m])
                    y_l.append(oof_v3[fid]["y"][keep_m]); y_pre_l.append(oof_v3[fid]["y"][part][keep_m])
                    s_l.append(oof_v3[fid]["s"][keep_m]); h_l.append(h_sw[keep_m])
                return {
                    "e_st": np.concatenate(e_st_l), "a_st": np.concatenate(a_st_l),
                    "gu_st": np.concatenate(gu_st_l), "gv_st": np.concatenate(gv_st_l),
                    "ry_st": np.concatenate(ry_st_l), "ig_st": np.concatenate(ig_st_l), "iv_st": np.concatenate(iv_st_l),
                    "e_sw": np.concatenate(e_sw_l), "a_sw": np.concatenate(a_sw_l),
                    "gu_sw": np.concatenate(gu_sw_l), "gv_sw": np.concatenate(gv_sw_l),
                    "ry_sw": np.concatenate(ry_sw_l), "ig_sw": np.concatenate(ig_sw_l), "iv_sw": np.concatenate(iv_sw_l),
                    "e_wh30": np.concatenate(e_wh30_l), "e_wh10": np.concatenate(e_wh10_l), "e_sw_wh": np.concatenate(e_sw_wh_l),
                    "p_st": np.concatenate(p_st_l), "p_sw": np.concatenate(p_sw_l),
                    "y": np.concatenate(y_l), "s": np.concatenate(s_l), "h_sw": np.concatenate(h_l),
                    "y_pre": np.concatenate(y_pre_l),
                }

            tr_b = _load_crossfit_split(tr_idx, is_test=False)
            va_b = _load_crossfit_split(va_idx, is_test=False)
            te_b = _load_crossfit_split(te_idx, is_test=True)

            # 3 EEG models per fold: parallelize across all GPUs when running --fast-gate (run_count == 1)
            bs_eeg = 128 if dev.type == "cuda" else 8
            aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
            aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
            _, eeg_tr_10wh = _whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, tr_idx)
            _, eeg_va_10wh = _whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, va_idx)

            def _run_eeg_branch(kind: str, d_use: torch.device, st_use: Any) -> tuple[Any, ...]:
                tb = time.perf_counter()
                ctx = torch.cuda.stream(st_use) if (d_use.type == "cuda" and st_use is not None) else contextlib.nullcontext()
                with ctx:
                    if kind == "base":
                        mod = s104._train_multiscale_eeg_fold(
                            eeg_win[tr_idx], aud_tr_w, y_all[tr_idx], eeg_win[va_idx], aud_va_w, y_all[va_idx],
                            device=d_use, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
                        )
                        e_args = (tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
                    elif kind == "wh":
                        mod = s104._train_multiscale_eeg_fold(
                            eeg_tr_10wh, aud_tr_w, y_all[tr_idx], eeg_va_10wh, aud_va_w, y_all[va_idx],
                            device=d_use, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
                        )
                        e_args = (tr_b["e_wh30"], tr_b["e_sw_wh"], va_b["e_wh30"], va_b["e_sw_wh"], te_b["e_wh30"], te_b["e_sw_wh"])
                    else:
                        mod = _train_distilled_multiscale_eeg(
                            eeg_tr_10wh, aud_tr_w, y_all[tr_idx], ea640_win[tr_idx], eeg_va_10wh, aud_va_w, y_all[va_idx],
                            device=d_use, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
                        )
                        e_args = (tr_b["e_wh30"], tr_b["e_sw_wh"], va_b["e_wh30"], va_b["e_sw_wh"], te_b["e_wh30"], te_b["e_sw_wh"])
                    outs = (
                        s104._infer_multiscale_eeg(mod, e_args[0], tr_b["a_st"], d_use),
                        s104._infer_multiscale_eeg(mod, e_args[1], tr_b["a_sw"], d_use),
                        s104._infer_multiscale_eeg(mod, e_args[2], va_b["a_st"], d_use),
                        s104._infer_multiscale_eeg(mod, e_args[3], va_b["a_sw"], d_use),
                        s104._infer_multiscale_eeg(mod, e_args[4], te_b["a_st"], d_use),
                        s104._infer_multiscale_eeg(mod, e_args[5], te_b["a_sw"], d_use),
                    )
                    if d_use.type == "cuda" and st_use is not None:
                        st_use.synchronize()
                s80._log(f"[{regime_name.upper()}] Fold {fi + 1} EEG-{kind} ({d_use}) done ({time.perf_counter() - tb:.1f}s)")
                return outs

            eeg_packs: dict[str, tuple[Any, ...]] = {}
            kinds = ("base", "wh", "dist")
            if run_count == 1 and len(slots) > 1:
                def _par_eeg(idx_k: int, d_s: str, st_s: Any) -> None:
                    k_name = kinds[idx_k]
                    eeg_packs[k_name] = _run_eeg_branch(k_name, torch.device(d_s), st_s)
                s88._run_jobs_dynamic(len(kinds), slots, _par_eeg)
            else:
                for k_name in kinds:
                    eeg_packs[k_name] = _run_eeg_branch(k_name, dev, stream_obj)

            mb_tr_st, mb_tr_sw, mb_va_st, mb_va_sw, mb_te_st, mb_te_sw = eeg_packs["base"]
            mw_tr_st, mw_tr_sw, mw_va_st, mw_va_sw, mw_te_st, mw_te_sw = eeg_packs["wh"]
            md_tr_st, md_tr_sw, md_va_st, md_va_sw, md_te_st, md_te_sw = eeg_packs["dist"]

            # Targets
            k_cand = te_b["p_st"].shape[-1]
            def _make_tgts(b_dict):
                y_post, y_pre, h_arr = b_dict["y"], b_dict["y_pre"], b_dict["h_sw"]
                yd_sw = np.zeros((len(y_post), 60), dtype=np.int64)
                yh_sw = np.zeros((len(y_post), 60), dtype=np.float32)
                for i in range(len(y_post)):
                    h0 = int(h_arr[i])
                    yd_sw[i, :h0] = int(y_pre[i])
                    yd_sw[i, h0:] = int(y_post[i])
                    yh_sw[i, h0 : min(60, h0 + 6)] = 1.0
                soft_sw = build_three_phase_dest_targets(y_pre, y_post, h_arr, n_hops=60, k_cand=k_cand, overlap_hops=6)
                soft_st = np.broadcast_to(np.eye(k_cand, dtype=np.float32)[y_post][:, None, :], (len(y_post), 60, k_cand)).copy()
                return (
                    np.concatenate([np.broadcast_to(y_post[:, None], (len(y_post), 60)), yd_sw], axis=0),
                    np.concatenate([np.zeros((len(y_post), 60), dtype=np.float32), yh_sw], axis=0),
                    np.concatenate([soft_st, soft_sw], axis=0),
                )

            yd_tr, yh_tr, soft_tr = _make_tgts(tr_b)
            yd_va, yh_va, soft_va = _make_tgts(va_b)

            def _build_f(b_dict, ms_st, ms_sw, e_st, e_sw, inc_alpha: bool, inc_kl: bool):
                f_tr_st = build_ten_features_v2(b_dict["p_st"], ms_st, b_dict["gu_st"], b_dict["gv_st"], b_dict["ry_st"], b_dict["ig_st"], b_dict["iv_st"], eeg_btc=e_st, include_alpha=inc_alpha, include_kl=inc_kl)
                f_tr_sw = build_ten_features_v2(b_dict["p_sw"], ms_sw, b_dict["gu_sw"], b_dict["gv_sw"], b_dict["ry_sw"], b_dict["ig_sw"], b_dict["iv_sw"], eeg_btc=e_sw, include_alpha=inc_alpha, include_kl=inc_kl)
                return f_tr_st, f_tr_sw

            def _eval_ten_arm(
                inc_alpha: bool, inc_kl: bool, soft_tgts: bool, use_crf: bool,
                ms_pack, e_tr_s, e_tr_w, e_va_s, e_va_w, e_te_s, e_te_w,
            ):
                ms_tr_s, ms_tr_w, ms_va_s, ms_va_w, ms_te_s, ms_te_w = ms_pack
                ftr_s, ftr_w = _build_f(tr_b, ms_tr_s, ms_tr_w, e_tr_s, e_tr_w, inc_alpha, inc_kl)
                fva_s, fva_w = _build_f(va_b, ms_va_s, ms_va_w, e_va_s, e_va_w, inc_alpha, inc_kl)
                fte_s, fte_w = _build_f(te_b, ms_te_s, ms_te_w, e_te_s, e_te_w, inc_alpha, inc_kl)
                x_tr_c, x_va_c = np.concatenate([ftr_s, ftr_w], axis=0), np.concatenate([fva_s, fva_w], axis=0)
                if soft_tgts:
                    mod = _train_ten_v2_fold(x_tr_c, soft_tr, yh_tr, x_va_c, soft_va, yh_va, device=dev, use_crf=use_crf, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
                else:
                    mod = s104._train_ten_fold(x_tr_c, yd_tr, yh_tr, x_va_c, yd_va, yh_va, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
                with torch.no_grad():
                    z_sp = float(np.max(np.abs(mod(torch.zeros((2, 60, k_cand, x_tr_c.shape[-1]), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
                    o_s = mod(torch.from_numpy(fte_s).to(dev))
                    o_w = mod(torch.from_numpy(fte_w).to(dev))
                return z_sp, o_s["hazard_prob"].cpu().numpy(), o_s["dest_probs"].cpu().numpy(), o_w["hazard_prob"].cpu().numpy(), o_w["dest_probs"].cpu().numpy()

            mb_pack = (mb_tr_st, mb_tr_sw, mb_va_st, mb_va_sw, mb_te_st, mb_te_sw)
            mw_pack = (mw_tr_st, mw_tr_sw, mw_va_st, mw_va_sw, mw_te_st, mw_te_sw)
            md_pack = (md_tr_st, md_tr_sw, md_va_st, md_va_sw, md_te_st, md_te_sw)

            zA, hsA, qsA, hwA, qwA = _eval_ten_arm(False, False, False, False, mb_pack, tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
            zB, hsB, qsB, hwB, qwB = _eval_ten_arm(True,  False, False, False, mb_pack, tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
            zC, hsC, qsC, hwC, qwC = _eval_ten_arm(True,  True,  False, False, mb_pack, tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
            zD, hsD, qsD, hwD, qwD = _eval_ten_arm(True,  True,  True,  False, mb_pack, tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
            zE, hsE, qsE, hwE, qwE = _eval_ten_arm(True,  True,  True,  True,  mb_pack, tr_b["e_st"], tr_b["e_sw"], va_b["e_st"], va_b["e_sw"], te_b["e_st"], te_b["e_sw"])
            zF, hsF, qsF, hwF, qwF = _eval_ten_arm(True,  True,  True,  True,  mw_pack, tr_b["e_wh30"], tr_b["e_sw_wh"], va_b["e_wh30"], va_b["e_sw_wh"], te_b["e_wh30"], te_b["e_sw_wh"])
            zG, hsG, qsG, hwG, qwG = _eval_ten_arm(True,  True,  True,  True,  md_pack, tr_b["e_wh30"], tr_b["e_sw_wh"], va_b["e_wh30"], va_b["e_sw_wh"], te_b["e_wh30"], te_b["e_sw_wh"])

            def _pack_ctrl(hs, qs, hw, qw, use_seq_llr: bool = False, seq_only: bool = False):
                st, st_s, st_u = _roll_5state_full(te_b["p_st"], hs, qs, use_seq_llr=use_seq_llr, seq_only=seq_only)
                sw, sw_s, sw_u = _roll_5state_full(te_b["p_sw"], hw, qw, use_seq_llr=use_seq_llr, seq_only=seq_only)
                return {"st": st, "sw": sw, "st_s": st_s, "sw_s": sw_s, "st_u": st_u, "sw_u": sw_u, "qw": qw}

            arms_out = {
                "06A_base_ten": _pack_ctrl(hsA, qsA, hwA, qwA),
                "06B_alpha_db": _pack_ctrl(hsB, qsB, hwB, qwB),
                "06C_short_long_kl": _pack_ctrl(hsC, qsC, hwC, qwC),
                "06D_soft_dest_3phase": _pack_ctrl(hsD, qsD, hwD, qwD),
                "06E_binary_crf": _pack_ctrl(hsE, qsE, hwE, qwE),
                "06F_causal_whiten": _pack_ctrl(hsF, qsF, hwF, qwF),
                "06G_v2_distill": _pack_ctrl(hsG, qsG, hwG, qwG),
                "06H_seq_llr_only": _pack_ctrl(hsG, qsG, hwG, qwG, use_seq_llr=True, seq_only=True),
                "06I_combined_ctrl": _pack_ctrl(hsG, qsG, hwG, qwG, use_seq_llr=True, seq_only=False),
            }

            if dev.type == "cuda" and stream_obj is not None:
                stream_obj.synchronize()

            fold_results[fi] = {
                "arms": arms_out,
                "ms_base_te_st": mb_te_st, "ms_wh_te_st": mw_te_st, "ms_dist_te_st": md_te_st,
                "zero_spread": max(zA, zB, zC, zD, zE, zF, zG),
                "y_te": te_b["y"], "s_te": te_b["s"], "h_te_sw": te_b["h_sw"],
            }
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{len(splits)} ({dev_str}) done ({time.perf_counter() - t_fold0:.1f}s)")

    s80._log(f"[{regime_name.upper()}] Dispatching {run_count} folds across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(run_count, slots, _fold_job)

    y_te_cat = np.concatenate([fr["y_te"] for fr in fold_results if fr is not None])
    s_te_cat = np.concatenate([fr["s_te"] for fr in fold_results if fr is not None])
    h_sw_cat = np.concatenate([fr["h_te_sw"] for fr in fold_results if fr is not None])
    zero_spread = max(fr["zero_spread"] for fr in fold_results if fr is not None)

    mb_cat = np.concatenate([fr["ms_base_te_st"] for fr in fold_results if fr is not None], axis=0)
    mw_cat = np.concatenate([fr["ms_wh_te_st"] for fr in fold_results if fr is not None], axis=0)
    md_cat = np.concatenate([fr["ms_dist_te_st"] for fr in fold_results if fr is not None], axis=0)

    summary: dict[str, Any] = {
        "zero_all_max_spread": zero_spread,
        "eeg_steady_4w": {
            "base_1s": float(np.mean(mb_cat[:, 20:, :, 1].argmax(axis=-1) == y_te_cat[:, None])),
            "base_10s": float(np.mean(mb_cat[:, 20:, :, 4].argmax(axis=-1) == y_te_cat[:, None])),
            "whiten_1s": float(np.mean(mw_cat[:, 20:, :, 1].argmax(axis=-1) == y_te_cat[:, None])),
            "whiten_10s": float(np.mean(mw_cat[:, 20:, :, 4].argmax(axis=-1) == y_te_cat[:, None])),
            "distill_1s": float(np.mean(md_cat[:, 20:, :, 1].argmax(axis=-1) == y_te_cat[:, None])),
            "distill_10s": float(np.mean(md_cat[:, 20:, :, 4].argmax(axis=-1) == y_te_cat[:, None])),
        },
        "arms": {},
    }
    k_cand = int(mb_cat.shape[2])
    for aname in arm_names:
        st_arr = np.concatenate([fr["arms"][aname]["st"] for fr in fold_results if fr is not None], axis=0)
        sw_arr = np.concatenate([fr["arms"][aname]["sw"] for fr in fold_results if fr is not None], axis=0)
        sw_s = np.concatenate([fr["arms"][aname]["sw_s"] for fr in fold_results if fr is not None], axis=0)
        sw_u = np.concatenate([fr["arms"][aname]["sw_u"] for fr in fold_results if fr is not None], axis=0)
        qw_arr = np.concatenate([fr["arms"][aname]["qw"] for fr in fold_results if fr is not None], axis=0)

        m = compute_event_switch_metrics(st_arr, y_te_cat, sw_arr, y_te_cat, h_sw_cat)
        ci_lo, ci_hi = s103._subject_bootstrap_ci(st_arr, y_te_cat, s_te_cat, n_boot=500, seed=seeds[0])
        g_sym = simulate_gain_trajectory(st_arr, k_cand=k_cand)
        g_asym = simulate_asymmetric_gain_trajectory(sw_arr, sw_s, sw_u, y_post=y_te_cat, h_switch=h_sw_cat, k_cand=k_cand)

        # Transition-only destination accuracy over [h_sw, h_sw + 6)
        trans_hits = [
            float(qw_arr[i, int(h_sw_cat[i]) : min(60, int(h_sw_cat[i]) + 6)].argmax(axis=-1) == int(y_te_cat[i]))
            if False else np.mean(qw_arr[i, int(h_sw_cat[i]) : min(60, int(h_sw_cat[i]) + 6)].argmax(axis=-1) == int(y_te_cat[i]))
            for i in range(len(y_te_cat))
        ]
        m["dest_acc_transition_only"] = float(np.mean(trans_hits))
        m["steady_30s_ci95_lo"] = ci_lo
        m["steady_30s_ci95_hi"] = ci_hi
        m["sym_step_db"] = g_sym["mean_max_channel_gain_step_db_per_hop"]
        m["asym_step_db"] = g_asym["mean_max_channel_gain_step_db_per_hop"]
        m["new_target_gain_release_p50_sec"] = g_asym["new_target_gain_release_p50_sec"]
        m["release_miss_rate"] = g_asym["release_miss_rate"]
        summary["arms"][aname] = m
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-06A-I Controlled One-Factor-at-a-Time Switching Ablation")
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
    p.add_argument("--eeg-epochs", type=int, default=12)
    p.add_argument("--ten-epochs", type=int, default=16)
    p.add_argument("--fast-gate", action="store_true", help="Run only Fold 0 (~3-4 min) before full sweep")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_exp06_switching")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    with np.load(str(args.b2_npz), allow_pickle=True) as zb:
        eeg_win = np.asarray(zb["eeg"], dtype=np.float32)
        aud_raw = np.asarray(zb["audio" if "audio" in zb.files else "aud"], dtype=np.float32)
        aud_win = np.ascontiguousarray(np.transpose(aud_raw, (0, 2, 1, 3)))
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
        if args.fast_gate:
            s80._log(f"[{rname.upper()}] --fast-gate active: running Fold 0/{len(splits)} only (~3-4 min)...")
        s80._log(f"[{rname.upper()}] Running EXP-06A-I controlled switching ablation...")
        res = run_exp06_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win, ea640_win=ea_np[640],
            g_unit_win=g_unit_win, g_val_win=g_val_win, ry_win=ry_win, ig_yaw_win=ig_yaw_win, iv_win=iv_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds, devices=devices, streams_per_gpu=2,
            eeg_epochs=(4 if args.fast_gate else args.eeg_epochs),
            ten_epochs=(8 if args.fast_gate else args.ten_epochs),
            max_folds=(1 if args.fast_gate else None),
        )
        report["regimes"][rname] = res
        es = res["eeg_steady_4w"]
        print(f"\n=== EXP-06A-I ABLATION [{rname.upper()}] (zero_all={res['zero_all_max_spread']:.2e} | EEG 1s/10s: base={es['base_1s']:.3f}/{es['base_10s']:.3f} wh={es['whiten_1s']:.3f}/{es['whiten_10s']:.3f} dist={es['distill_1s']:.3f}/{es['distill_10s']:.3f}) ===")
        for aname, av in res["arms"].items():
            print(
                f"  {aname:21s} | 30s={av['steady_acc_30s']:.3f}[{av['steady_30s_ci95_lo']:.2f},{av['steady_30s_ci95_hi']:.2f}] "
                f"| TrDest={av['dest_acc_transition_only']:.3f} | DebFA={av['debounced_events_per_hour']:5.1f} "
                f"| Miss={av['miss_rate']*100:4.1f}% P50={av['p50_latency_sec']:4.2f}s ESD={av['expected_switch_duration_sec']:4.2f}s | RelP50={av['new_target_gain_release_p50_sec']:4.2f}s"
            )
        out_json = args.out_dir / "exp06_switching_ablation.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    s80._log(f"Saved EXP-06 report to {args.out_dir / 'exp06_switching_ablation.json'} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
