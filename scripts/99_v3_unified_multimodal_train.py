"""V3 Rich-Latent Unified Multimodal Training (`V3RichLatentUnifiedNet`).

Trains `V3RichLatentUnifiedNet` (~110k params) over 60-hop (30s at 0.5s hop)
26-dim candidate-relative trajectories on cached OOFs across LOTO, LOSO, or both:
  1. 50% steady 30s trajectories + 50% randomized dynamic-switch trajectories with
     `h_switch ~ U{10..50}` (`5.0s..25.0s`) and `turn_dur_sec ~ U[0.8, 2.2]`.
  2. Modality dropout (`apply_v3_modality_dropout`) during training.
  3. Focal switch detection loss (`sigmoid_focal_loss`), weighted cross-entropy
     (5.0x over post-switch 2.5s window), and V2 KL distillation on steady trials
     when `--cm-ckpt-dir` is provided (or `ea_640` fallback).
  4. Saves `v3_unified_s{seed}_fold{fold}.pt` and `v3_unified_summary.json`.

Usage:
  python -u scripts/99_v3_unified_multimodal_train.py \\
      --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ...
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import importlib
import json
import math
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

from src.models.v3_unified_multimodal import (
    V3_HOP_FEATURE_DIM,
    V3_HOP_FEATURE_NAMES,
    V3RichLatentUnifiedNet,
    _compute_ea_sharpness,
    apply_v3_modality_dropout,
    build_v3_hop_features_from_cache,
    sigmoid_focal_loss,
)
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s91 = importlib.import_module("scripts.91_crossmodal_multimodal_upgrade")
s94 = importlib.import_module("scripts.94_causal_gru_sequence_switcher")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")

HOP_SAMPLES_64HZ = 32
HOPS_PER_10S = 20
HOPS_PER_30S = 60
POST_SWITCH_HOPS = 5

H_SWITCH_MIN = s96.H_SWITCH_MIN
H_SWITCH_MAX = s96.H_SWITCH_MAX
TURN_DUR_MIN_SEC = s96.TURN_DUR_MIN_SEC
TURN_DUR_MAX_SEC = s96.TURN_DUR_MAX_SEC


def build_trial_trajectories_v3(
    win_feats: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 60-hop (30s) steady-state trial trajectories `(M, 60, K, 26)` from windows."""
    groups: dict[tuple[int, int], list[int]] = {}
    for gidx in np.asarray(indices, dtype=np.int64):
        key = (int(subjects[gidx]), int(trial_ids[gidx]))
        groups.setdefault(key, []).append(int(gidx))

    n_trials = len(groups)
    n_cand = int(win_feats.shape[2])
    n_feat = int(win_feats.shape[3])
    x_trials = np.zeros((n_trials, HOPS_PER_30S, n_cand, n_feat), dtype=np.float32)
    y_trials = np.zeros(n_trials, dtype=np.int64)
    subj_trials = np.zeros(n_trials, dtype=np.int64)
    tid_trials = np.zeros(n_trials, dtype=np.int64)

    for ti, ((subj, tid), w_list) in enumerate(sorted(groups.items())):
        m = len(w_list)
        y_trials[ti] = int(y_all[w_list[0]])
        subj_trials[ti] = subj
        tid_trials[ti] = tid
        for h in range(HOPS_PER_30S):
            w_pos = min(m - 1, (h * m) // HOPS_PER_30S)
            lh = h % HOPS_PER_10S
            x_trials[ti, h] = win_feats[w_list[w_pos], lh]

    return x_trials, y_trials, subj_trials, tid_trials


def make_randomized_spliced_trajectories_v3(
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    h_switch: torch.Tensor,
    az_rad: torch.Tensor,
    turn_dur_sec: torch.Tensor | float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 60-hop real spliced switch trajectories `(B, 60, K, 26)` (no synthetic turn injection)."""
    bsz, t_hops, _, _ = x_a.shape
    device = x_a.device
    dtype = x_a.dtype

    h_grid = torch.arange(t_hops, device=device).unsqueeze(0).expand(bsz, t_hops)
    sw_mask = h_grid >= h_switch.unsqueeze(1)
    dt = (h_grid - h_switch.unsqueeze(1) + 0.5).to(dtype) * 0.5

    x_traj = torch.where(sw_mask.unsqueeze(-1).unsqueeze(-1), x_b, x_a).clone()

    # Causal overlap of 2s, 5s, 10s EEG attention scores across switch boundary
    f2 = (dt / 2.0).clamp(0.0, 1.0).unsqueeze(-1)
    f5 = (dt / 5.0).clamp(0.0, 1.0).unsqueeze(-1)
    f10 = (dt / 10.0).clamp(0.0, 1.0).unsqueeze(-1)
    for ch_idx, f_w in ((0, f2), (1, f5), (2, f10)):
        blended = (1.0 - f_w) * x_a[:, :, :, ch_idx] + f_w * x_b[:, :, :, ch_idx]
        x_traj[:, :, :, ch_idx] = torch.where(sw_mask.unsqueeze(-1), blended, x_a[:, :, :, ch_idx])

    # Recompute permutation-invariant EA margin (3) & std (4) from blended s_ea_10s (2)
    ea_margin, ea_std = _compute_ea_sharpness(x_traj[:, :, :, 2])
    x_traj[:, :, :, 3] = ea_margin
    x_traj[:, :, :, 4] = ea_std

    # Update causal 2.0s gaze cosine mean (idx 5) from real spliced s_gaze_cue (idx 24) and gaze_conf (idx 16)
    x_traj[:, :, :, 5] = s94._causal_2s_gaze_torch(x_traj[:, :, :, 24], x_traj[:, :, :, 16])

    y_hops = torch.where(sw_mask, y_b.unsqueeze(1).expand(bsz, t_hops), y_a.unsqueeze(1).expand(bsz, t_hops))
    is_real_switch = (y_a != y_b).unsqueeze(1)
    post_win = is_real_switch & (h_grid >= h_switch.unsqueeze(1)) & (h_grid < (h_switch + POST_SWITCH_HOPS).unsqueeze(1))
    sw_target = post_win.to(dtype)
    ce_weight = torch.where(
        post_win,
        torch.full((bsz, t_hops), 1.5, device=device, dtype=dtype),
        torch.ones((bsz, t_hops), device=device, dtype=dtype),
    )
    return x_traj, y_hops, sw_target, ce_weight


def _build_loto_splits(manifest: dict[str, Any]) -> list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]:
    splits = []
    for f_obj in manifest["folds"]:
        fold_id = int(f_obj["fold"])
        tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
        va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
        te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
        splits.append((fold_id, f"loto_fold{fold_id}", tr_idx, va_idx, te_idx))
    return splits


def _build_loso_splits(
    subjects: np.ndarray,
    group_size: int = 4,
) -> list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]:
    uniq = sorted(np.unique(subjects).tolist())
    eff_g = min(max(1, int(group_size)), max(1, len(uniq) // 3)) if len(uniq) >= 3 else 1
    groups = [uniq[i : i + eff_g] for i in range(0, len(uniq), eff_g)]
    n_grp = len(groups)
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for gi, te_subjs in enumerate(groups):
        te_set = set(te_subjs)
        te_idx = np.where(np.isin(subjects, list(te_set)))[0]
        if n_grp >= 3:
            va_set = set(groups[(gi + 1) % n_grp])
            va_idx = np.where(np.isin(subjects, list(va_set)))[0]
            tr_idx = np.where(~np.isin(subjects, list(te_set | va_set)))[0]
            s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, None, require_content_disjoint=False)
        else:
            rem_idx = np.where(~np.isin(subjects, list(te_set)))[0]
            cut = max(1, len(rem_idx) // 5)
            va_idx = rem_idx[:cut]
            tr_idx = rem_idx[cut:] if len(rem_idx) > cut else rem_idx
        name = f"loso_fold{gi}_S" + "_".join(f"{s:02d}" for s in te_subjs)
        splits.append((gi, name, tr_idx, va_idx, te_idx))
    return splits


def train_v3_unified_fold(
    *,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    z_v2_tr: np.ndarray | None,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    device: torch.device,
    cuda_stream: Any = None,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    lambda_kl: float = 0.8,
    kl_temp: float = 1.5,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    focal_pos_weight: float = 4.0,
    switch_loss_weight: float = 0.35,
    p_drop_eeg: float = 0.10,
    p_drop_gaze: float = 0.20,
    p_drop_imu: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, dict[str, torch.Tensor]]:
    """Train one `(seed, fold)` of `V3RichLatentUnifiedNet`."""
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        model = V3RichLatentUnifiedNet().to(device)
        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=2e-4, use_cuda=use_cuda)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        x_tr_t = torch.from_numpy(x_tr).to(device=device, dtype=torch.float32)
        y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
        z_v2_t = torch.from_numpy(z_v2_tr).to(device=device, dtype=torch.float32) if z_v2_tr is not None else None
        x_va_t = torch.from_numpy(x_va).to(device=device, dtype=torch.float32)
        y_va_t = torch.from_numpy(y_va).to(device=device, dtype=torch.long)
        x_te_t = torch.from_numpy(x_te).to(device=device, dtype=torch.float32)
        y_te_t = torch.from_numpy(y_te).to(device=device, dtype=torch.long)

        n_cand = int(x_tr_t.shape[2])
        az_rad = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], device=device, dtype=torch.float32))
        va_partner = s96._make_partner(y_va_t)
        te_partner = s96._make_partner(y_te_t)

        eval_gen = torch.Generator(device=device)
        eval_gen.manual_seed(20260 + int(seed) % 97)
        h_sw_va, td_va = s96.sample_switch_params(x_va_t.shape[0], device=device, generator=eval_gen)
        h_sw_te, td_te = s96.sample_switch_params(x_te_t.shape[0], device=device, generator=eval_gen)

        n_tr = x_tr_t.shape[0]
        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 997 + ep)
            perm = torch.randperm(n_tr, generator=gen, device=device)

            for s0 in range(0, n_tr, int(batch_size)):
                b_idx = perm[s0 : s0 + int(batch_size)]
                bsz = b_idx.numel()

                # 70% steady + 30% real spliced dynamic switch trajectories
                sw_sample_mask = torch.rand((bsz,), generator=gen, device=device) < 0.30
                if bsz >= 2 and not bool(sw_sample_mask.any()):
                    sw_sample_mask[0] = True
                if bsz >= 2 and bool(sw_sample_mask.all()):
                    sw_sample_mask[0] = False

                x_in = x_tr_t[b_idx].clone()
                y_hops = y_tr_t[b_idx].unsqueeze(1).expand(bsz, HOPS_PER_30S).clone()
                sw_tgt = torch.zeros((bsz, HOPS_PER_30S), device=device, dtype=torch.float32)
                ce_w = torch.ones((bsz, HOPS_PER_30S), device=device, dtype=torch.float32)

                n_sw = int(sw_sample_mask.sum().item())
                a_idx_full = torch.zeros((bsz,), device=device, dtype=torch.long)
                if n_sw > 0:
                    sw_b_idx = b_idx[sw_sample_mask]
                    a_idx = torch.randint(0, n_tr, (n_sw,), generator=gen, device=device)
                    for _ in range(4):
                        same = y_tr_t[a_idx] == y_tr_t[sw_b_idx]
                        if not bool(same.any()):
                            break
                        alt = torch.randint(0, n_tr, (n_sw,), generator=gen, device=device)
                        a_idx = torch.where(same, alt, a_idx)
                    a_idx_full[sw_sample_mask] = a_idx
                    h_sw_b, td_b = s96.sample_switch_params(n_sw, device=device, generator=gen)
                    x_sw_b, y_sw_b, sw_t_b, ce_w_b = make_randomized_spliced_trajectories_v3(
                        x_tr_t[a_idx], y_tr_t[a_idx], x_tr_t[sw_b_idx], y_tr_t[sw_b_idx], h_sw_b, az_rad, td_b
                    )
                    x_in[sw_sample_mask] = x_sw_b
                    y_hops[sw_sample_mask] = y_sw_b
                    sw_tgt[sw_sample_mask] = sw_t_b
                    ce_w[sw_sample_mask] = ce_w_b

                # Modality dropout
                x_in = apply_v3_modality_dropout(
                    x_in,
                    p_eeg=float(p_drop_eeg),
                    p_gaze=float(p_drop_gaze),
                    p_imu=float(p_drop_imu),
                    generator=gen,
                )

                cand_mask = None
                if n_cand >= 3 and rng_ep.random() < 0.4:
                    k_keep = int(rng_ep.choice([2, min(3, n_cand)]))
                    scores = torch.rand((bsz, n_cand), generator=gen, device=device)
                    scores[torch.arange(bsz, device=device), y_tr_t[b_idx]] = 2.0
                    if n_sw > 0:
                        sw_rows = torch.nonzero(sw_sample_mask, as_tuple=False).squeeze(1)
                        scores[sw_rows, y_tr_t[a_idx_full[sw_rows]]] = 1.9
                    topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                    cand_mask = torch.zeros((bsz, n_cand), dtype=torch.bool, device=device)
                    cand_mask.scatter_(1, topk_idx, True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_sequence(x_in, cand_mask=cand_mask)
                    lg = out["logits"].float()
                    ce_raw = F.cross_entropy(
                        lg.reshape(-1, n_cand), y_hops.reshape(-1), reduction="none"
                    ).reshape(bsz, HOPS_PER_30S)
                    ce_loss = (ce_raw * ce_w).sum() / ce_w.sum().clamp(min=1.0)
                    sw_loss = sigmoid_focal_loss(
                        out["switch_logit"].float(),
                        sw_tgt,
                        alpha=float(focal_alpha),
                        gamma=float(focal_gamma),
                        pos_weight=float(focal_pos_weight),
                    )

                    steady_mask = ~sw_sample_mask
                    if z_v2_t is not None and bool(steady_mask.any()) and float(lambda_kl) > 0.0:
                        kl_loss = s96.steady_kl_distillation_loss(
                            lg[steady_mask],
                            z_v2_t[b_idx[steady_mask]],
                            temperature=float(kl_temp),
                            lambda_kl=float(lambda_kl),
                            cand_mask=(cand_mask[steady_mask] if cand_mask is not None else None),
                        )
                    else:
                        kl_loss = lg.new_zeros(())

                    loss = ce_loss + float(switch_loss_weight) * sw_loss + kl_loss

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                va_out = model.forward_sequence(x_va_t)
                va_lg = va_out["logits"].float()
                va_y = y_va_t.unsqueeze(1).expand(x_va_t.shape[0], HOPS_PER_30S)
                va_acc = float((va_lg.argmax(dim=-1) == va_y).float().mean().item())
                va_ce = float(F.cross_entropy(va_lg.reshape(-1, n_cand), va_y.reshape(-1)).item())

                x_va_sw, y_va_sw, _, _ = make_randomized_spliced_trajectories_v3(
                    x_va_t[va_partner], y_va_t[va_partner], x_va_t, y_va_t, h_sw_va, az_rad, td_va
                )
                va_sw_out = model.forward_sequence(x_va_sw)
                va_sw_lg = va_sw_out["logits"].float()
                va_sw_prob = va_sw_out["switch_prob"].float()
                va_st_prob = va_out["switch_prob"].float()
                va_sw_hits, va_post_det = [], []
                for vi in range(x_va_t.shape[0]):
                    h0 = int(h_sw_va[vi].item())
                    va_sw_hits.append(
                        (va_sw_lg[vi, h0 : h0 + POST_SWITCH_HOPS].argmax(dim=-1) == y_va_sw[vi, h0 : h0 + POST_SWITCH_HOPS]).float()
                    )
                    va_post_det.append(va_sw_prob[vi, h0 : h0 + POST_SWITCH_HOPS])
                va_sw_acc = float(torch.cat(va_sw_hits, dim=0).mean().item())
                post_det_t = torch.cat(va_post_det, dim=0)
                tp_v = float((post_det_t >= 0.5).sum().item())
                fp_v = float((va_st_prob >= 0.5).sum().item())
                fn_v = float((post_det_t < 0.5).sum().item())
                va_sw_f1 = (2.0 * tp_v) / max(1.0, 2.0 * tp_v + fp_v + fn_v)
                va_fa = float((va_st_prob >= 0.5).float().mean().item())

            sel = 0.80 * va_acc + 0.15 * va_sw_acc + 0.05 * va_sw_f1 - 0.50 * va_fa
            sch.step(sel)
            sc = (round(sel, 5), -va_ce)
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
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            te_out = model.forward_sequence(x_te_t)
            te_lg = te_out["logits"].float().cpu().numpy().astype(np.float32)
            te_sw_prob = te_out["switch_prob"].float().cpu().numpy().astype(np.float32)

            x_te_sw, _, _, _ = make_randomized_spliced_trajectories_v3(
                x_te_t[te_partner], y_te_t[te_partner], x_te_t, y_te_t, h_sw_te, az_rad, td_te
            )
            te_sw_out = model.forward_sequence(x_te_sw)
            te_sw_lg = te_sw_out["logits"].float().cpu().numpy().astype(np.float32)
            te_sw_prob_sw = te_sw_out["switch_prob"].float().cpu().numpy().astype(np.float32)

        n_params = sum(p.numel() for p in model.parameters())
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_lg, te_sw_prob, te_sw_lg, te_sw_prob_sw, h_sw_te.cpu().numpy().astype(np.int64), n_params, cpu_state


def _run_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    win_feats: np.ndarray,
    ea_np: dict[int, np.ndarray],
    rel_640: np.ndarray | None,
    rel_fast_640: np.ndarray | None,
    rseq_640: np.ndarray | None,
    imuseq_640: np.ndarray | None,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    seeds: list[int],
    cm_seeds: list[int],
    cm_ckpt_dir: Path | None,
    ckpt_dir: Path,
    devices: list[str],
    slots: list[tuple[str, Any]],
    args: argparse.Namespace,
    n_epochs: int,
    patience: int,
) -> tuple[dict[str, float], int]:
    teacher_dev = torch.device(devices[0])
    use_cm_teacher = cm_ckpt_dir is not None and Path(cm_ckpt_dir).exists() and regime_name == "loto"

    fold_data = []
    for fold_id, _fname, tr_idx, va_idx, te_idx in splits:
        x_tr, y_tr, _, _ = build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, s_te, t_te = build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, te_idx)

        cm_models = s96.load_frozen_cm_teacher(cm_ckpt_dir, fold_id, cm_seeds, teacher_dev) if use_cm_teacher else []
        z_v2_tr = s96.compute_teacher_trial_logits(
            cm_models=cm_models,
            ea_np=ea_np,
            rel_640=rel_640 if rel_640 is not None else np.zeros((1, 4, 14), dtype=np.float32),
            rel_fast_640=rel_fast_640 if rel_fast_640 is not None else np.zeros((1, 4, 14), dtype=np.float32),
            rseq_640=rseq_640 if rseq_640 is not None else np.zeros((1, 4, 11, 1), dtype=np.float32),
            imuseq_640=imuseq_640 if imuseq_640 is not None else np.zeros((1, 4, 8, 1), dtype=np.float32),
            imu_s=imu_s,
            imu_f=imu_f,
            has_imu=has_imu,
            subjects=subjects,
            trial_ids=trial_ids,
            indices=tr_idx,
            device=teacher_dev,
        )
        fold_data.append((fold_id, x_tr, y_tr, z_v2_tr, x_va, y_va, x_te, y_te, s_te, t_te))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(fold_data))]
    te_lg_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_swp_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_sw_lg_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_sw_swp_by_sf: dict[tuple[int, int], np.ndarray] = {}
    h_sw_te_by_f: dict[int, np.ndarray] = {}
    n_params_ref = [0]

    def _job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
        si, fi = jobs[j_idx]
        sv = seeds[si]
        fold_id, x_tr, y_tr, z_v2_tr, x_va, y_va, x_te, y_te, _, _ = fold_data[fi]
        te_lg, te_swp, te_sw_lg, te_sw_swp, h_sw_te, n_params, st = train_v3_unified_fold(
            x_tr=x_tr,
            y_tr=y_tr,
            z_v2_tr=z_v2_tr,
            x_va=x_va,
            y_va=y_va,
            x_te=x_te,
            y_te=y_te,
            device=torch.device(dev_str),
            cuda_stream=stream_obj,
            epochs=n_epochs,
            patience=patience,
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            lambda_kl=float(args.lambda_kl),
            kl_temp=float(args.kl_temp),
            focal_alpha=float(args.focal_alpha),
            focal_gamma=float(args.focal_gamma),
            focal_pos_weight=float(args.focal_pos_weight),
            switch_loss_weight=float(args.switch_loss_weight),
            p_drop_eeg=float(args.p_drop_eeg),
            p_drop_gaze=float(args.p_drop_gaze),
            p_drop_imu=float(args.p_drop_imu),
            seed=sv + fold_id * 13,
        )
        n_params_ref[0] = n_params
        te_lg_by_sf[(si, fi)] = te_lg
        te_swp_by_sf[(si, fi)] = te_swp
        te_sw_lg_by_sf[(si, fi)] = te_sw_lg
        te_sw_swp_by_sf[(si, fi)] = te_sw_swp
        h_sw_te_by_f[fi] = h_sw_te
        torch.save(st, ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt")

    s80._log(f"[{regime_name.upper()}] Training V3RichLatentUnifiedNet ({len(jobs)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    all_lg_steady, all_swp_steady, all_lg_sw, all_swp_sw, all_y_te, all_h_sw = [], [], [], [], [], []
    for fi, (_, _, _, _, _, _, _, y_te, _, _) in enumerate(fold_data):
        all_lg_steady.append(np.mean([te_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_steady.append(np.mean([te_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_lg_sw.append(np.mean([te_sw_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_sw.append(np.mean([te_sw_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_y_te.append(y_te)
        all_h_sw.append(h_sw_te_by_f[fi])

    metrics = s96.compute_unified_metrics(
        np.concatenate(all_lg_steady, axis=0),
        np.concatenate(all_swp_steady, axis=0),
        np.concatenate(all_lg_sw, axis=0),
        np.concatenate(all_swp_sw, axis=0),
        np.concatenate(all_y_te, axis=0),
        np.concatenate(all_h_sw, axis=0),
    )
    return metrics, int(n_params_ref[0])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="V3 Rich-Latent Unified Multimodal Training")
    p.add_argument("--mh-oof", type=Path, required=True, help="gammatone_onset_mh_oof.npz")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--cm-ckpt-dir", type=Path, default=None, help="Optional frozen V2 CrossModalDynamicAADNet ckpt dir")
    p.add_argument("--cm-seeds", type=str, default="42,100,2026")
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="loto")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_unified_multimodal")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lambda-kl", type=float, default=0.8)
    p.add_argument("--kl-temp", type=float, default=1.5)
    p.add_argument("--focal-alpha", type=float, default=0.75)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--focal-pos-weight", type=float, default=4.0)
    p.add_argument("--switch-loss-weight", type=float, default=0.35)
    p.add_argument("--p-drop-eeg", type=float, default=0.10)
    p.add_argument("--p-drop-gaze", type=float, default=0.20)
    p.add_argument("--p-drop-imu", type=float, default=0.15)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with np.load(str(args.mh_oof)) as zm:
        ea_np = {
            128: zm["ea_128"].astype(np.float32),
            320: zm["ea_320"].astype(np.float32),
            640: zm["ea_640"].astype(np.float32),
        }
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

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cm_seeds = [int(s.strip()) for s in args.cm_seeds.split(",") if s.strip()]
    n_epochs = 2 if args.smoke else int(args.epochs)
    patience = 2 if args.smoke else int(args.patience)

    s80._log(f"Computing V3 0.5s hop rich features ({V3_HOP_FEATURE_DIM}-dim)...")
    win_feats = build_v3_hop_features_from_cache(
        ea_np,
        seq_c,
        imu_s,
        imu_f,
        has_imu,
        hop_samples=HOP_SAMPLES_64HZ,
        validate_linear_acc=False,
    )

    use_cm_teacher = args.cm_ckpt_dir is not None and Path(args.cm_ckpt_dir).exists() and args.regime in ("loto", "both")
    if use_cm_teacher:
        s80._log("Computing 10s Gaze + 8-ch IMU-rel features for frozen V2 teacher...")
        rel_640, rseq_640, imuseq_640 = s91._compute_all_horizon_features(seq_c, imu_s, imu_f, has_imu, 640)
        rel_fast_640 = s91._compute_trailing_rel_features(seq_c, imu_s, imu_f, has_imu, 640, fast_len=128)
    else:
        s80._log("Using ea_640 fallback as steady teacher logits z_v2 (or no --cm-ckpt-dir for regime).")
        rel_640 = rel_fast_640 = rseq_640 = imuseq_640 = None

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        if dev.type == "cuda":
            for _ in range(3):
                slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            slots.append((d, None))

    regimes_to_run = ["loto", "loso"] if args.regime == "both" else [args.regime]
    regime_results: dict[str, Any] = {}
    n_params_final = 0

    for rname in regimes_to_run:
        splits = _build_loto_splits(manifest) if rname == "loto" else _build_loso_splits(subjects, args.loso_group_size)
        if args.smoke:
            splits = splits[:1]
        sub_ckpt_dir = ckpt_root if (len(regimes_to_run) == 1 or rname == "loto") else (ckpt_root / rname)
        r_metrics, n_params_final = _run_regime(
            regime_name=rname,
            splits=splits,
            win_feats=win_feats,
            ea_np=ea_np,
            rel_640=rel_640,
            rel_fast_640=rel_fast_640,
            rseq_640=rseq_640,
            imuseq_640=imuseq_640,
            imu_s=imu_s,
            imu_f=imu_f,
            has_imu=has_imu,
            y_all=y_all,
            subjects=subjects,
            trial_ids=trial_ids,
            seeds=seeds,
            cm_seeds=cm_seeds,
            cm_ckpt_dir=args.cm_ckpt_dir,
            ckpt_dir=sub_ckpt_dir,
            devices=devices,
            slots=slots,
            args=args,
            n_epochs=n_epochs,
            patience=patience,
        )
        regime_results[rname] = {"n_folds": len(splits), "metrics": r_metrics}

    primary_regime = regimes_to_run[0]
    summary = {
        "model": "V3RichLatentUnifiedNet",
        "n_params": int(n_params_final),
        "feature_dim": int(V3_HOP_FEATURE_DIM),
        "features": list(V3_HOP_FEATURE_NAMES),
        "regime": args.regime,
        "seeds": seeds,
        "lambda_kl": float(args.lambda_kl),
        "kl_temp": float(args.kl_temp),
        "focal_loss": {
            "alpha": float(args.focal_alpha),
            "gamma": float(args.focal_gamma),
            "pos_weight": float(args.focal_pos_weight),
        },
        "modality_dropout": {
            "p_eeg": float(args.p_drop_eeg),
            "p_gaze": float(args.p_drop_gaze),
            "p_imu": float(args.p_drop_imu),
        },
        "h_switch_range": [H_SWITCH_MIN, H_SWITCH_MAX],
        "turn_dur_range_sec": [TURN_DUR_MIN_SEC, TURN_DUR_MAX_SEC],
        "used_cm_teacher": bool(use_cm_teacher),
        "metrics": regime_results[primary_regime]["metrics"],
        "regimes": regime_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v3_unified_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for rname, rinfo in regime_results.items():
        m = rinfo["metrics"]
        print(
            f"\n=== V3 UNIFIED MULTIMODAL [{rname.upper()}] ({n_params_final} params, {summary['elapsed_sec']:.1f}s) ===\n"
            f"  Steady | hop 4w={m['acc_4way_hop']:.4f} 2w={m['acc_2way_hop']:.4f} | "
            f"30s 4w={m['acc_4way_30s']:.4f} 2w={m['acc_2way_30s']:.4f}\n"
            f"  SW2.5s | 4w={m['switch_2_5s_post_4way']:.4f} 2w={m['switch_2_5s_post_2way']:.4f} | "
            f"det_f1={m['switch_det_f1']:.4f} (FA={m['steady_false_alarm_rate']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
