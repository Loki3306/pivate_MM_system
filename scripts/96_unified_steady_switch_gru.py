"""Unified Steady+Switch CausalSwitchGRUHead with V2 KL Distillation.

Trains a strictly causal, candidate-permutation-equivariant 2-layer GRU + SetAttention
sequence switcher (`CausalSwitchGRUHead`) over 60-hop (30s at 0.5s hop) trajectories:
  1. 50% steady 30s trajectories + 50% randomized dynamic-switch trajectories with
     `h_switch` sampled uniformly in `[10, 50]` (`5.0s..25.0s`) and `turn_dur_sec`
     sampled uniformly in `[0.8, 2.2]` seconds.
  2. Frozen `CrossModalDynamicAADNet` teacher steady logits `z_v2` per fold/trial
     (60 hops) with steady-state KL distillation:
     `lambda_kl * T^2 * KL(softmax(z_v2 / T) || softmax(z_gru / T))`
     on steady trajectories (default `lambda_kl=1.0`, `T=1.5`), combined with
     switch-aware CE (3.0x post-switch weight) + `switch_head` BCEWithLogitsLoss.
  3. Evaluates both Steady (hop 4w/2w, 30s 4w/2w, steady FA) and Dynamic Switch
     (SW2.5s 4w/2w across randomized `t_switch` in `[5, 25]s`, `det_f1`), saving
     `gru_unified_s{seed}_fold{fold}.pt` and `unified_gru_summary.json`.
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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.causal_switch_gru import CAUSAL_SWITCH_GRU_FEATURES, CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s91 = importlib.import_module("scripts.91_crossmodal_multimodal_upgrade")
s94 = importlib.import_module("scripts.94_causal_gru_sequence_switcher")

HOP_SAMPLES_64HZ = 32
HOPS_PER_10S = 20
HOPS_PER_30S = 60
POST_SWITCH_HOPS = 5  # 2.5s at 0.5s hop

H_SWITCH_MIN = 10  # 5.0s
H_SWITCH_MAX = 50  # 25.0s (inclusive)
TURN_DUR_MIN_SEC = 0.8
TURN_DUR_MAX_SEC = 2.2


def sample_switch_params(
    bsz: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `h_switch ~ U{10..50}` (5.0s..25.0s) and `turn_dur_sec ~ U[0.8, 2.2]`."""
    h_sw = torch.randint(H_SWITCH_MIN, H_SWITCH_MAX + 1, (bsz,), generator=generator, device=device, dtype=torch.long)
    u_dur = torch.rand((bsz,), generator=generator, device=device, dtype=torch.float32)
    turn_dur = TURN_DUR_MIN_SEC + (TURN_DUR_MAX_SEC - TURN_DUR_MIN_SEC) * u_dur
    return h_sw, turn_dur


def make_randomized_spliced_trajectories(
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    h_switch: torch.Tensor,
    az_rad: torch.Tensor,
    turn_dur_sec: torch.Tensor | float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 60-hop spliced switch trajectories with per-trial `h_switch` and `turn_dur_sec`."""
    bsz, t_hops, n_cand, _ = x_a.shape
    device = x_a.device
    dtype = x_a.dtype

    if isinstance(turn_dur_sec, torch.Tensor):
        td = turn_dur_sec.to(device=device, dtype=dtype).reshape(bsz, 1).clamp(min=0.1)
    else:
        td = torch.full((bsz, 1), max(0.1, float(turn_dur_sec)), device=device, dtype=dtype)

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

    x_traj[:, :, :, 4] = s94._causal_2s_gaze_torch(x_traj[:, :, :, 3], x_traj[:, :, :, 6])

    y_hops = torch.where(sw_mask, y_b.unsqueeze(1).expand(bsz, t_hops), y_a.unsqueeze(1).expand(bsz, t_hops))

    is_real_switch = (y_a != y_b).unsqueeze(1)
    post_win = is_real_switch & (h_grid >= h_switch.unsqueeze(1)) & (h_grid < (h_switch + POST_SWITCH_HOPS).unsqueeze(1))
    sw_target = post_win.to(dtype)
    ce_weight = torch.where(
        post_win,
        torch.full((bsz, t_hops), 5.0, device=device, dtype=dtype),
        torch.ones((bsz, t_hops), device=device, dtype=dtype),
    )
    return x_traj, y_hops, sw_target, ce_weight


def steady_kl_distillation_loss(
    z_gru: torch.Tensor,
    z_v2: torch.Tensor,
    *,
    temperature: float = 1.5,
    lambda_kl: float = 1.0,
    cand_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `lambda_kl * T^2 * KL(softmax(z_v2 / T) || softmax(z_gru / T))`."""
    if float(lambda_kl) <= 0.0:
        return z_gru.new_zeros(())
    t_val = max(0.05, float(temperature))

    zg = z_gru.float()
    zt = z_v2.detach().float()
    if cand_mask is not None:
        m = cand_mask.to(device=zg.device, dtype=torch.bool)
        if m.ndim == 2 and zg.ndim == 3:
            m = m.unsqueeze(1).expand_as(zg)
        zg = zg.masked_fill(~m, -1e4)
        zt = zt.masked_fill(~m, -1e4)
        p_teacher = F.softmax(zt / t_val, dim=-1) * m.to(zg.dtype)
        log_p_student = F.log_softmax(zg / t_val, dim=-1)
        kl_elem = F.kl_div(log_p_student, p_teacher, reduction="none") * m.to(zg.dtype)
        kl_mean = kl_elem.sum(dim=-1).mean()
    else:
        p_teacher = F.softmax(zt / t_val, dim=-1)
        log_p_student = F.log_softmax(zg / t_val, dim=-1)
        kl_mean = F.kl_div(log_p_student, p_teacher, reduction="batchmean")

    return float(lambda_kl) * (t_val ** 2) * kl_mean


def load_frozen_cm_teacher(
    cm_ckpt_dir: Path,
    fold: int,
    seeds: list[int],
    device: torch.device,
) -> list[CrossModalDynamicAADNet]:
    """Load and freeze fold-matched `CrossModalDynamicAADNet` teacher ensemble."""
    models: list[CrossModalDynamicAADNet] = []
    for sv in seeds:
        p_cm = Path(cm_ckpt_dir) / f"crossmodal_mh_s{sv}_fold{int(fold)}.pt"
        if not p_cm.is_file():
            continue
        sd = torch.load(str(p_cm), map_location="cpu", weights_only=True)
        rs_ch = int(sd["base.rel_tcn.stem.weight"].shape[1]) if "base.rel_tcn.stem.weight" in sd else 11
        im_ch = int(sd["base.imu_rel_tcn.stem.weight"].shape[1]) if "base.imu_rel_tcn.stem.weight" in sd else 8
        use_sw = "switch_det_mlp.0.weight" in sd
        m = CrossModalDynamicAADNet(
            rel_dim=14,
            rel_seq_ch=rs_ch,
            imu_rel_seq_ch=im_ch,
            use_switch_head=use_sw,
        )
        m.load_state_dict(sd, strict=True)
        m.to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return models


def compute_teacher_trial_logits(
    cm_models: list[CrossModalDynamicAADNet],
    ea_np: dict[int, np.ndarray],
    rel_640: np.ndarray,
    rel_fast_640: np.ndarray,
    rseq_640: np.ndarray,
    imuseq_640: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute frozen teacher steady logits `(N_trials, 60, 4)` aligned to `_build_trial_trajectories`."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    groups: dict[tuple[int, int], list[int]] = {}
    for gidx in idx_arr:
        key = (int(subjects[gidx]), int(trial_ids[gidx]))
        groups.setdefault(key, []).append(int(gidx))

    uniq_idx = np.unique(idx_arr)
    idx_to_pos = {int(g): pos for pos, g in enumerate(uniq_idx)}
    win_logits = np.zeros((len(uniq_idx), 4), dtype=np.float32)

    if cm_models:
        ea_mh_all = np.stack([ea_np[128], ea_np[320], ea_np[640]], axis=-1)
        with torch.no_grad():
            for s0 in range(0, len(uniq_idx), int(batch_size)):
                sl = uniq_idx[s0 : s0 + int(batch_size)]
                ea_t = torch.from_numpy(ea_np[640][sl]).to(device=device, dtype=torch.float32)
                ea_mh_t = torch.from_numpy(ea_mh_all[sl]).to(device=device, dtype=torch.float32)
                rf_t = torch.from_numpy(rel_640[sl]).to(device=device, dtype=torch.float32)
                rff_t = torch.from_numpy(rel_fast_640[sl]).to(device=device, dtype=torch.float32)
                rs_t = torch.from_numpy(rseq_640[sl]).to(device=device, dtype=torch.float32)
                irs_t = torch.from_numpy(imuseq_640[sl]).to(device=device, dtype=torch.float32)
                ims_t = torch.from_numpy(imu_s[sl]).to(device=device, dtype=torch.float32)
                imf_t = torch.from_numpy(imu_f[sl]).to(device=device, dtype=torch.float32)
                hi_t = torch.from_numpy(has_imu[sl]).to(device=device, dtype=torch.bool)

                preds = []
                for m in cm_models:
                    out = m(
                        ea_logits=ea_t,
                        ea_logits_mh=(ea_mh_t if m.use_switch_head else None),
                        rel_feats=rf_t,
                        rel_feats_fast=(rff_t if m.use_switch_head else None),
                        rel_seq=rs_t,
                        imu_rel_seq=irs_t,
                        imu_slow=ims_t,
                        imu_fast=imf_t,
                        has_imu=hi_t,
                    )
                    preds.append(out["logits"].float())
                win_logits[s0 : s0 + len(sl)] = torch.stack(preds, dim=0).mean(dim=0).cpu().numpy().astype(np.float32)
    else:
        win_logits[:] = ea_np[640][uniq_idx]

    z_trials = np.zeros((len(groups), HOPS_PER_30S, 4), dtype=np.float32)
    for ti, (_, w_list) in enumerate(sorted(groups.items())):
        m_w = len(w_list)
        for h in range(HOPS_PER_30S):
            w_pos = min(m_w - 1, (h * m_w) // HOPS_PER_30S)
            z_trials[ti, h] = win_logits[idx_to_pos[w_list[w_pos]]]
    return z_trials


def compute_unified_metrics(
    lg_steady: np.ndarray,
    sw_prob_steady: np.ndarray,
    lg_switch: np.ndarray,
    sw_prob_switch: np.ndarray,
    y_trials: np.ndarray,
    h_switch_eval: np.ndarray,
) -> dict[str, float]:
    """Compute steady-state and randomized-`t_switch` post-switch 4w/2w accuracy + switch det F1."""
    n_tr = len(y_trials)
    y_hops = np.broadcast_to(y_trials[:, None], (n_tr, HOPS_PER_30S))
    comp = np.where(y_trials == 0, 1, 0)

    acc_4w_hop = float(np.mean(lg_steady.argmax(axis=-1) == y_hops))
    tgt_h = lg_steady[np.arange(n_tr)[:, None], np.arange(HOPS_PER_30S)[None, :], y_trials[:, None]]
    cmp_h = lg_steady[np.arange(n_tr)[:, None], np.arange(HOPS_PER_30S)[None, :], comp[:, None]]
    acc_2w_hop = float(np.mean(tgt_h > cmp_h) + 0.5 * np.mean(tgt_h == cmp_h))

    lg_30s = lg_steady.mean(axis=1)
    acc_4w_30s = float(np.mean(lg_30s.argmax(axis=-1) == y_trials))
    tgt_30 = lg_30s[np.arange(n_tr), y_trials]
    cmp_30 = lg_30s[np.arange(n_tr), comp]
    acc_2w_30s = float(np.mean(tgt_30 > cmp_30) + 0.5 * np.mean(tgt_30 == cmp_30))

    # Post-switch 2.5s (5 hops starting at per-trial randomized h_switch_eval[i])
    post_lg = np.zeros((n_tr, POST_SWITCH_HOPS, 4), dtype=np.float32)
    post_swp = np.zeros((n_tr, POST_SWITCH_HOPS), dtype=np.float32)
    for i in range(n_tr):
        h0 = int(h_switch_eval[i])
        post_lg[i] = lg_switch[i, h0 : h0 + POST_SWITCH_HOPS]
        post_swp[i] = sw_prob_switch[i, h0 : h0 + POST_SWITCH_HOPS]

    post_y = np.broadcast_to(y_trials[:, None], (n_tr, POST_SWITCH_HOPS))
    sw_4w_25s = float(np.mean(post_lg.argmax(axis=-1) == post_y))
    tgt_sw = post_lg[np.arange(n_tr)[:, None], np.arange(POST_SWITCH_HOPS)[None, :], y_trials[:, None]]
    cmp_sw = post_lg[np.arange(n_tr)[:, None], np.arange(POST_SWITCH_HOPS)[None, :], comp[:, None]]
    sw_2w_25s = float(np.mean(tgt_sw > cmp_sw) + 0.5 * np.mean(tgt_sw == cmp_sw))

    y_det = np.concatenate([np.zeros(sw_prob_steady.size), np.ones(post_swp.size)])
    p_det = np.concatenate([sw_prob_steady.ravel(), post_swp.ravel()])
    pred_det = (p_det >= 0.5).astype(np.float64)
    tp = float(np.sum((pred_det == 1) & (y_det == 1)))
    fp = float(np.sum((pred_det == 1) & (y_det == 0)))
    fn = float(np.sum((pred_det == 0) & (y_det == 1)))
    sw_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

    return {
        "n_trials": int(n_tr),
        "acc_4way_hop": acc_4w_hop,
        "acc_2way_hop": acc_2w_hop,
        "acc_4way_30s": acc_4w_30s,
        "acc_2way_30s": acc_2w_30s,
        "switch_2_5s_post_4way": sw_4w_25s,
        "switch_2_5s_post_2way": sw_2w_25s,
        "switch_det_f1": sw_f1,
        "steady_false_alarm_rate": float(np.mean(sw_prob_steady >= 0.5)),
    }


def _make_partner(y_vec: torch.Tensor) -> torch.Tensor:
    n_m = y_vec.numel()
    idx = torch.arange(n_m, device=y_vec.device)
    partner = torch.roll(idx, shifts=max(1, n_m // 3))
    for sh in (1, 2, 5, 11, 23):
        same = y_vec[partner] == y_vec
        if not bool(same.any()):
            break
        alt = torch.roll(idx, shifts=sh % max(1, n_m))
        partner = torch.where(same, alt, partner)
    return partner


def train_unified_gru_fold(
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
    lambda_kl: float = 0.4,
    kl_temp: float = 1.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, dict[str, torch.Tensor]]:
    """Train one `(seed, fold)` of Unified Steady+Switch `CausalSwitchGRUHead`."""
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        model = CausalSwitchGRUHead().to(device)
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

        az_rad = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG, device=device, dtype=torch.float32))
        va_partner = _make_partner(y_va_t)
        te_partner = _make_partner(y_te_t)

        # Deterministic randomized switch timings for val/test evaluation in [5s, 25s], turn [0.8, 2.2]s
        eval_gen = torch.Generator(device=device)
        eval_gen.manual_seed(20260 + int(seed) % 97)
        h_sw_va, td_va = sample_switch_params(x_va_t.shape[0], device=device, generator=eval_gen)
        h_sw_te, td_te = sample_switch_params(x_te_t.shape[0], device=device, generator=eval_gen)

        n_tr = x_tr_t.shape[0]
        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 997 + ep)
            perm = torch.randperm(n_tr, generator=gen, device=device)

            for s0 in range(0, n_tr, batch_size):
                b_idx = perm[s0 : s0 + batch_size]
                bsz = b_idx.numel()

                # 50% steady 30s trajectories + 50% randomized dynamic-switch trajectories
                sw_sample_mask = torch.rand((bsz,), generator=gen, device=device) < 0.5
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
                    h_sw_b, td_b = sample_switch_params(n_sw, device=device, generator=gen)
                    x_sw_b, y_sw_b, sw_t_b, ce_w_b = make_randomized_spliced_trajectories(
                        x_tr_t[a_idx], y_tr_t[a_idx], x_tr_t[sw_b_idx], y_tr_t[sw_b_idx], h_sw_b, az_rad, td_b
                    )
                    x_in[sw_sample_mask] = x_sw_b
                    y_hops[sw_sample_mask] = y_sw_b
                    sw_tgt[sw_sample_mask] = sw_t_b
                    ce_w[sw_sample_mask] = ce_w_b

                cand_mask = None
                if rng_ep.random() < 0.4:
                    k_keep = int(rng_ep.choice([2, 3]))
                    scores = torch.rand((bsz, 4), generator=gen, device=device)
                    scores[torch.arange(bsz, device=device), y_tr_t[b_idx]] = 2.0
                    if n_sw > 0:
                        sw_rows = torch.nonzero(sw_sample_mask, as_tuple=False).squeeze(1)
                        scores[sw_rows, y_tr_t[a_idx_full[sw_rows]]] = 1.9
                    topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                    cand_mask = torch.zeros((bsz, 4), dtype=torch.bool, device=device)
                    cand_mask.scatter_(1, topk_idx, True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_sequence(x_in, cand_mask=cand_mask)
                    lg = out["logits"].float()
                    ce_raw = F.cross_entropy(lg.reshape(-1, 4), y_hops.reshape(-1), reduction="none").reshape(bsz, HOPS_PER_30S)
                    ce_loss = (ce_raw * ce_w).sum() / ce_w.sum().clamp(min=1.0)
                    sw_pos_w = torch.tensor([10.0], device=device, dtype=torch.float32)
                    sw_loss = F.binary_cross_entropy_with_logits(
                        out["switch_logit"].float(),
                        sw_tgt,
                        pos_weight=sw_pos_w,
                    )

                    steady_mask = ~sw_sample_mask
                    if z_v2_t is not None and bool(steady_mask.any()) and float(lambda_kl) > 0.0:
                        kl_loss = steady_kl_distillation_loss(
                            lg[steady_mask],
                            z_v2_t[b_idx[steady_mask]],
                            temperature=float(kl_temp),
                            lambda_kl=float(lambda_kl),
                            cand_mask=(cand_mask[steady_mask] if cand_mask is not None else None),
                        )
                    else:
                        kl_loss = lg.new_zeros(())

                    loss = ce_loss + 1.0 * sw_loss + kl_loss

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
                va_ce = float(F.cross_entropy(va_lg.reshape(-1, 4), va_y.reshape(-1)).item())

                x_va_sw, y_va_sw, _, _ = make_randomized_spliced_trajectories(
                    x_va_t[va_partner], y_va_t[va_partner], x_va_t, y_va_t, h_sw_va, az_rad, td_va
                )
                va_sw_out = model.forward_sequence(x_va_sw)
                va_sw_lg = va_sw_out["logits"].float()
                va_sw_prob = va_sw_out["switch_prob"].float()
                va_st_prob = va_out["switch_prob"].float()
                va_sw_hits = []
                va_post_det = []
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

            sel = 0.45 * va_acc + 0.40 * va_sw_acc + 0.15 * va_sw_f1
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

            x_te_sw, _, _, _ = make_randomized_spliced_trajectories(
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unified Steady+Switch CausalSwitchGRUHead with V2 KL Distillation")
    p.add_argument("--mh-oof", type=Path, required=True, help="gammatone_onset_mh_oof.npz")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--cm-ckpt-dir", type=Path, default=None, help="Directory with frozen CrossModalDynamicAADNet checkpoints")
    p.add_argument("--cm-seeds", type=str, default="42,100,2026")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "unified_gru")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lambda-kl", type=float, default=0.4)
    p.add_argument("--kl-temp", type=float, default=1.5)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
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
    folds = manifest["folds"][:1] if args.smoke else manifest["folds"]
    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cm_seeds = [int(s.strip()) for s in args.cm_seeds.split(",") if s.strip()]
    n_epochs = 2 if args.smoke else int(args.epochs)
    patience = 2 if args.smoke else 10

    s80._log("Computing 0.5s hop candidate features (9-dim)...")
    win_feats = s94._compute_window_hop_features(ea_np, seq_c, imu_s, imu_f, has_imu)

    use_cm_teacher = args.cm_ckpt_dir is not None and Path(args.cm_ckpt_dir).exists()
    if use_cm_teacher:
        s80._log("Computing 10s Gaze + 8-ch IMU-rel features for frozen V2 teacher...")
        rel_640, rseq_640, imuseq_640 = s91._compute_all_horizon_features(seq_c, imu_s, imu_f, has_imu, 640)
        rel_fast_640 = s91._compute_trailing_rel_features(seq_c, imu_s, imu_f, has_imu, 640, fast_len=128)
    else:
        s80._log("No --cm-ckpt-dir provided/found; using ea_640 fallback as steady teacher logits z_v2.")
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

    teacher_dev = torch.device(devices[0])
    fold_data = []
    for f_obj in folds:
        fold_id = int(f_obj["fold"])
        tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
        va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
        te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)

        x_tr, y_tr, _, _ = s94._build_trial_trajectories(win_feats, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = s94._build_trial_trajectories(win_feats, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, s_te, t_te = s94._build_trial_trajectories(win_feats, y_all, subjects, trial_ids, te_idx)

        cm_models = load_frozen_cm_teacher(args.cm_ckpt_dir, fold_id, cm_seeds, teacher_dev) if use_cm_teacher else []
        z_v2_tr = compute_teacher_trial_logits(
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
        te_lg, te_swp, te_sw_lg, te_sw_swp, h_sw_te, n_params, st = train_unified_gru_fold(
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
            seed=sv + fold_id * 13,
        )
        n_params_ref[0] = n_params
        te_lg_by_sf[(si, fi)] = te_lg
        te_swp_by_sf[(si, fi)] = te_swp
        te_sw_lg_by_sf[(si, fi)] = te_sw_lg
        te_sw_swp_by_sf[(si, fi)] = te_sw_swp
        h_sw_te_by_f[fi] = h_sw_te
        torch.save(st, ckpt_dir / f"gru_unified_s{sv}_fold{fold_id}.pt")

    s80._log(f"Training Unified CausalSwitchGRUHead ({len(jobs)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    all_lg_steady, all_swp_steady, all_lg_sw, all_swp_sw, all_y_te, all_h_sw = [], [], [], [], [], []
    for fi, (_, _, _, _, _, _, _, y_te, _, _) in enumerate(fold_data):
        all_lg_steady.append(np.mean([te_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_steady.append(np.mean([te_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_lg_sw.append(np.mean([te_sw_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_sw.append(np.mean([te_sw_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_y_te.append(y_te)
        all_h_sw.append(h_sw_te_by_f[fi])

    metrics = compute_unified_metrics(
        np.concatenate(all_lg_steady, axis=0),
        np.concatenate(all_swp_steady, axis=0),
        np.concatenate(all_lg_sw, axis=0),
        np.concatenate(all_swp_sw, axis=0),
        np.concatenate(all_y_te, axis=0),
        np.concatenate(all_h_sw, axis=0),
    )
    summary = {
        "model": "CausalSwitchGRUHead_Unified",
        "n_params": int(n_params_ref[0]),
        "features": list(CAUSAL_SWITCH_GRU_FEATURES),
        "seeds": seeds,
        "n_folds": len(fold_data),
        "lambda_kl": float(args.lambda_kl),
        "kl_temp": float(args.kl_temp),
        "h_switch_range": [H_SWITCH_MIN, H_SWITCH_MAX],
        "turn_dur_range_sec": [TURN_DUR_MIN_SEC, TURN_DUR_MAX_SEC],
        "used_cm_teacher": bool(use_cm_teacher),
        "metrics": metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "unified_gru_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== UNIFIED STEADY+SWITCH GRU ({n_params_ref[0]} params, {summary['elapsed_sec']:.1f}s) ===\n"
        f"  Steady | hop 4w={metrics['acc_4way_hop']:.4f} 2w={metrics['acc_2way_hop']:.4f} | "
        f"30s 4w={metrics['acc_4way_30s']:.4f} 2w={metrics['acc_2way_30s']:.4f}\n"
        f"  SW2.5s | 4w={metrics['switch_2_5s_post_4way']:.4f} 2w={metrics['switch_2_5s_post_2way']:.4f} | "
        f"det_f1={metrics['switch_det_f1']:.4f} (FA={metrics['steady_false_alarm_rate']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
