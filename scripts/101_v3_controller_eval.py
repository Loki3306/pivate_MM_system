"""EXP-03 & EXP-04: Frozen Calibrated V3 + Independent 4-State Causal Controller Eval.

Loads frozen, validation-calibrated `V3RichLatentUnifiedNet` checkpoints from
EXP-01 (`scripts/99_v3_unified_multimodal_train.py --steady-only`) and evaluates
6 causal decision controllers on MAESTRO steady + MAESTRO raw-splice stress tests:

  1. `v3_argmax`          : Raw calibrated V3 argmax (reference)
  2. `v3_hysteresis`      : Margin + persistence hysteresis baseline
  3. `v3_causal_hmm`      : Sticky causal HMM persistence baseline
  4. `v3_transition_hmm`  : Transition-modulated sticky Bayesian HMM (EEG + Gaze + IMU)
  5. `v3_ctrl_eeg2s`      : 4-state `CausalAttentionController` (fast 2s EEG only)
  6. `v3_ctrl_multimodal` : 4-state `CausalAttentionController` (2s EEG + Gaze + IMU)

For variants 4, 5 & 6, a tiny frozen-backbone transition estimator (~100 params) is
fitted purely on `tr`/`va` trajectories without updating any `V3` weights.

Usage:
  python -u scripts/101_v3_controller_eval.py \\
      --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \\
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01/checkpoints \\
      --regime both --out-dir /kaggle/working/v3_controller_exp03_04
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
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

from src.deployment.attention_controller import (
    AttentionControllerConfig,
    CausalAttentionController,
    CausalHMMController,
    HysteresisBaselineController,
    TransitionModulatedHMMController,
    compute_bounded_gain_update,
    compute_event_switch_metrics,
    compute_normalized_entropy,
)
from src.models.v3_unified_multimodal import (
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def extract_transition_features(
    x_np: np.ndarray,
    p_v3: np.ndarray,
    *,
    include_gaze_imu: bool = True,
) -> np.ndarray:
    """Build causal per-hop transition evidence features `(B, T, D)` from frozen outputs.

    Features are strictly causal (`t` and `t-1` only) and slot-order invariant:
      - `eeg2s_vs_10s_l1` : L1 divergence between fast `s_ea_2s` and slow `s_ea_10s`
      - `eeg2s_top_margin`: top-1 minus top-2 margin of softmax(`s_ea_2s`)
      - `p_v3_tv_delta`   : total-variation change `0.5 * sum(|p_t - p_{t-1}|)`
      - `p_v3_entropy`    : normalized Shannon entropy of `p_t`
    Plus when `include_gaze_imu=True`:
      - `gaze_vs_v3_div`  : `max_k (softmax(s_gaze) - p_t)[k]`
      - `gaze_delta`      : change in candidate-relative `s_gaze_cue` from `t-1`
      - `gaze_conf`       : mean candidate gaze confidence (`idx 16`)
      - `imu_rate_abs`    : max candidate |imu_yaw_rate| (`idx 20`)
    """
    bsz, t_hops, _k_cand, _ = x_np.shape
    p2 = softmax_np(x_np[:, :, :, 0], temperature=1.0)
    p10 = softmax_np(x_np[:, :, :, 2], temperature=1.0)

    eeg2_10_div = 0.5 * np.sum(np.abs(p2 - p10), axis=-1)
    p2_sorted = np.sort(p2, axis=-1)
    eeg2_margin = p2_sorted[:, :, -1] - p2_sorted[:, :, -2]

    p_prev = np.concatenate([p_v3[:, :1, :], p_v3[:, :-1, :]], axis=1)
    p_tv = 0.5 * np.sum(np.abs(p_v3 - p_prev), axis=-1)
    p_ent = -np.sum(np.clip(p_v3, 1e-12, 1.0) * np.log(np.clip(p_v3, 1e-12, 1.0)), axis=-1) / math.log(_k_cand)

    feats = [eeg2_10_div, eeg2_margin, p_tv, p_ent]
    if include_gaze_imu:
        pg = softmax_np(x_np[:, :, :, 24], temperature=1.0)
        g_conf = np.mean(x_np[:, :, :, 16], axis=-1)
        g_vs_v3 = np.max((pg - p_v3) * np.clip(g_conf[:, :, None], 0.0, 1.0), axis=-1)
        g_prev = np.concatenate([x_np[:, :1, :, 24], x_np[:, :-1, :, 24]], axis=1)
        g_delta = np.mean(np.abs(x_np[:, :, :, 24] - g_prev), axis=-1) * np.clip(g_conf, 0.0, 1.0)
        imu_abs = np.max(x_np[:, :, :, 20], axis=-1)
        feats.extend([g_vs_v3, g_delta, g_conf, imu_abs])
    return np.stack(feats, axis=-1).astype(np.float32)


class CausalTransitionDetector(nn.Module):
    """Lightweight causal MLP estimating `P(transition at t | transition_feats_t)`."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_transition_detector(
    x_tr_feats: np.ndarray,
    y_tr_sw: np.ndarray,
    x_va_feats: np.ndarray,
    y_va_sw: np.ndarray,
    *,
    epochs: int = 25,
    seed: int = 42,
) -> CausalTransitionDetector:
    """Train tiny `CausalTransitionDetector` on steady + raw-splice transition features."""
    torch.manual_seed(int(seed))
    model = CausalTransitionDetector(in_dim=int(x_tr_feats.shape[-1]))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
    xt = torch.from_numpy(x_tr_feats.reshape(-1, x_tr_feats.shape[-1]))
    yt = torch.from_numpy(y_tr_sw.reshape(-1).astype(np.float32))
    pos_w = torch.tensor([6.0], dtype=torch.float32)
    xv = torch.from_numpy(x_va_feats.reshape(-1, x_va_feats.shape[-1]))
    yv = torch.from_numpy(y_va_sw.reshape(-1).astype(np.float32))

    best_loss = float("inf")
    best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(int(epochs)):
        model.train()
        opt.zero_grad()
        lg = model(xt)
        loss = F.binary_cross_entropy_with_logits(lg, yt, pos_weight=pos_w)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(model(xv), yv, pos_weight=pos_w).item())
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    return model


def _blend_fast_posterior(
    p_v3_t: np.ndarray,
    p_fast_eeg_t: np.ndarray,
    p_fast_gaze_t: np.ndarray,
    g_conf: float,
    sw_conf: float,
    *,
    fast_weight: float,
    include_gaze_imu: bool,
) -> np.ndarray:
    """Blend steady V3 posterior with fast evidence proportional to causal switch confidence."""
    fast_p = (1.0 - 0.5 * g_conf) * p_fast_eeg_t + (0.5 * g_conf) * p_fast_gaze_t if include_gaze_imu else p_fast_eeg_t
    w_fast = fast_weight * sw_conf
    return (1.0 - w_fast) * p_v3_t + w_fast * fast_p


def _rollout_strategy(
    strategy: str,
    x_np: np.ndarray,
    p_v3: np.ndarray,
    sw_conf_seq: np.ndarray,
    *,
    include_gaze_imu: bool = True,
    ctrl_cfg: AttentionControllerConfig | None = None,
) -> tuple[np.ndarray, float]:
    """Run one causal controller over `(B, T, K)` posteriors; returns `(preds, mean_gain_slew)`."""
    n_tr, t_hops, k_cand = p_v3.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    p_fast_eeg = softmax_np(x_np[:, :, :, 0], temperature=1.0)
    p_fast_gaze = softmax_np(x_np[:, :, :, 24], temperature=1.0)
    g_conf_all = np.clip(np.mean(x_np[:, :, :, 16], axis=-1), 0.0, 1.0)

    slew_steps: list[float] = []
    for i in range(n_tr):
        gains = np.zeros(k_cand, dtype=np.float64)
        if strategy == "v3_argmax":
            for t in range(t_hops):
                preds[i, t] = int(np.argmax(p_v3[i, t]))
                ng = compute_bounded_gain_update(gains, int(preds[i, t]))
                slew_steps.append(float(np.max(np.abs(ng - gains))))
                gains = ng
        elif strategy == "v3_hysteresis":
            hyst = HysteresisBaselineController(margin=0.06, min_hops=3)
            for t in range(t_hops):
                sel, _ = hyst.update(p_v3[i, t])
                preds[i, t] = sel
                ng = compute_bounded_gain_update(gains, sel)
                slew_steps.append(float(np.max(np.abs(ng - gains))))
                gains = ng
        elif strategy == "v3_causal_hmm":
            hmm = CausalHMMController(k_cand=k_cand, hazard=0.025)
            for t in range(t_hops):
                sel, _ = hmm.update(p_v3[i, t])
                preds[i, t] = sel
                ng = compute_bounded_gain_update(gains, sel)
                slew_steps.append(float(np.max(np.abs(ng - gains))))
                gains = ng
        elif strategy == "v3_transition_hmm":
            hmm = TransitionModulatedHMMController(
                k_cand=k_cand,
                base_hazard=0.005,
                hazard_gain=0.35,
                max_hazard=0.45,
                min_hold_hops=2,
                warmup_hops=4,
            )
            for t in range(t_hops):
                sw_c = float(sw_conf_seq[i, t])
                gc = float(g_conf_all[i, t]) if include_gaze_imu else 0.0
                p_eff = _blend_fast_posterior(
                    p_v3[i, t],
                    p_fast_eeg[i, t],
                    p_fast_gaze[i, t],
                    gc,
                    sw_c,
                    fast_weight=0.45,
                    include_gaze_imu=include_gaze_imu,
                )
                sel, _ = hmm.update(p_eff, switch_confidence=sw_c)
                preds[i, t] = sel
                ng = compute_bounded_gain_update(gains, sel)
                slew_steps.append(float(np.max(np.abs(ng - gains))))
                gains = ng
        elif strategy in ("v3_ctrl_eeg2s", "v3_ctrl_multimodal"):
            ctrl = CausalAttentionController(ctrl_cfg or AttentionControllerConfig())
            for t in range(t_hops):
                sw_c = float(sw_conf_seq[i, t])
                gc = float(g_conf_all[i, t]) if include_gaze_imu else 0.0
                unc = compute_normalized_entropy(p_v3[i, t])
                p_eff = _blend_fast_posterior(
                    p_v3[i, t],
                    p_fast_eeg[i, t],
                    p_fast_gaze[i, t],
                    gc,
                    sw_c,
                    fast_weight=0.55,
                    include_gaze_imu=include_gaze_imu,
                )
                res = ctrl.update(p_eff, switch_confidence=sw_c, gaze_confidence=gc, eeg_uncertainty=unc)
                sel = int(res["selected"])
                preds[i, t] = sel
                ng = compute_bounded_gain_update(gains, sel)
                slew_steps.append(float(np.max(np.abs(ng - gains))))
                gains = ng
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    return preds, float(np.mean(slew_steps)) if slew_steps else 0.0


def check_zero_all_controller_invariance(
    models: list[V3RichLatentUnifiedNet],
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    temperature: float,
    device: torch.device,
    det: CausalTransitionDetector | None = None,
) -> dict[str, float]:
    """Verify zeroed inputs yield candidate-uniform logits and non-switching controllers."""
    n_sub = min(4, len(x_te))
    if n_sub == 0 or not models:
        return {"max_spread": 0.0, "trans_hmm_acc": 0.0, "ctrl_mm_acc": 0.0, "ctrl_mm_fa_hr": 0.0}
    x_zero = np.zeros_like(x_te[:n_sub], dtype=np.float32)
    y_sub = np.asarray(y_te[:n_sub], dtype=np.int64)
    xt = torch.from_numpy(x_zero).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        lgs = [mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in models]
    lg_zero = np.mean(lgs, axis=0)
    max_spread = float(np.max(np.abs(lg_zero - np.mean(lg_zero, axis=-1, keepdims=True))))
    p_zero = softmax_np(lg_zero, temperature)

    if det is not None:
        with torch.no_grad():
            f_zero = extract_transition_features(x_zero, p_zero, include_gaze_imu=True)
            sw_zero = torch.sigmoid(det(torch.from_numpy(f_zero))).numpy()
    else:
        sw_zero = np.zeros(p_zero.shape[:2], dtype=np.float32)

    h_dummy = np.zeros(n_sub, dtype=np.int64)
    pr_hmm, _ = _rollout_strategy("v3_transition_hmm", x_zero, p_zero, sw_zero, include_gaze_imu=True)
    pr_ctrl, _ = _rollout_strategy("v3_ctrl_multimodal", x_zero, p_zero, sw_zero, include_gaze_imu=True)
    m_hmm = compute_event_switch_metrics(pr_hmm, y_sub, pr_hmm, y_sub, h_dummy)
    m_ctrl = compute_event_switch_metrics(pr_ctrl, y_sub, pr_ctrl, y_sub, h_dummy)
    return {
        "max_spread": max_spread,
        "trans_hmm_acc": float(m_hmm["steady_acc_hop"]),
        "ctrl_mm_acc": float(m_ctrl["steady_acc_hop"]),
        "ctrl_mm_fa_hr": float(m_ctrl["false_switches_per_hour"]),
    }


def evaluate_controllers_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    win_feats: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    ckpt_dir: Path,
    seeds: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all 6 controller strategies for one CV regime."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    strat_names = [
        "v3_argmax",
        "v3_hysteresis",
        "v3_causal_hmm",
        "v3_transition_hmm",
        "v3_ctrl_eeg2s",
        "v3_ctrl_multimodal",
    ]
    agg: dict[str, dict[str, list[np.ndarray]]] = {
        s: {"st_pred": [], "st_y": [], "sw_pred": [], "sw_y": [], "h_sw": [], "slew": []} for s in strat_names
    }
    raw_nlls, cal_nlls, cal_eces = [], [], []
    zero_all_check: dict[str, float] | None = None

    for fold_id, _fname, tr_idx, va_idx, te_idx in splits:
        x_tr, y_tr, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, te_idx)

        models: list[V3RichLatentUnifiedNet] = []
        for sv in seeds:
            cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
            if not cp.exists():
                raise FileNotFoundError(f"Missing checkpoint: {cp}")
            m = V3RichLatentUnifiedNet().to(device)
            m.load_state_dict(torch.load(str(cp), map_location=device, weights_only=True))
            m.eval()
            models.append(m)

        temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

        def _infer_steady(x_arr: np.ndarray, batch_size: int = 256) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for b0 in range(0, len(x_arr), int(batch_size)):
                    xt = torch.from_numpy(x_arr[b0 : b0 + int(batch_size)]).to(device=device, dtype=torch.float32)
                    lgs = [mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in models]
                    chunks.append(np.mean(lgs, axis=0))
            return np.concatenate(chunks, axis=0)

        def _make_raw_sw(x_arr: np.ndarray, y_arr: np.ndarray, seed_v: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xt = torch.from_numpy(x_arr).to(device=device, dtype=torch.float32)
            yt = torch.from_numpy(y_arr).to(device=device, dtype=torch.long)
            partner = s96._make_partner(yt)
            g = torch.Generator(device=device)
            g.manual_seed(int(seed_v))
            h_sw, _ = s96.sample_switch_params(xt.shape[0], device=device, generator=g)
            x_sw_t, _ = s100.make_raw_spliced_trajectories_no_synth(xt[partner], yt[partner], xt, yt, h_sw)
            return x_sw_t.cpu().numpy().astype(np.float32), y_arr, h_sw.cpu().numpy().astype(np.int64)

        x_tr_sw, y_tr_post, h_tr_sw = _make_raw_sw(x_tr, y_tr, 1000 + fold_id)
        x_va_sw, y_va_post, h_va_sw = _make_raw_sw(x_va, y_va, 2000 + fold_id)
        x_te_sw, y_te_post, h_te_sw = _make_raw_sw(x_te, y_te, 20260 + seeds[0] % 97)

        lg_tr_st, lg_tr_sw = _infer_steady(x_tr), _infer_steady(x_tr_sw)
        lg_va_st, lg_va_sw = _infer_steady(x_va), _infer_steady(x_va_sw)
        lg_te_st, lg_te_sw = _infer_steady(x_te), _infer_steady(x_te_sw)

        if str(fold_id) not in cal_data:
            temp_t = s99.fit_temperature_scaling(lg_va_st, np.broadcast_to(y_va[:, None], lg_va_st.shape[:2]))

        rc = s99.compute_calibration_metrics(lg_te_st, y_te, temperature=1.0)
        cc = s99.compute_calibration_metrics(lg_te_st, y_te, temperature=temp_t)
        raw_nlls.append(rc["nll"])
        cal_nlls.append(cc["nll"])
        cal_eces.append(cc["ece_10"])

        p_tr_st, p_tr_sw = softmax_np(lg_tr_st, temp_t), softmax_np(lg_tr_sw, temp_t)
        p_va_st, p_va_sw = softmax_np(lg_va_st, temp_t), softmax_np(lg_va_sw, temp_t)
        p_te_st, p_te_sw = softmax_np(lg_te_st, temp_t), softmax_np(lg_te_sw, temp_t)

        def _sw_targets(n_trials: int, t_hops: int, h_arr: np.ndarray) -> np.ndarray:
            tgt = np.zeros((n_trials, t_hops), dtype=np.float32)
            for idx in range(n_trials):
                h0 = int(h_arr[idx])
                tgt[idx, h0 : min(t_hops, h0 + 6)] = 1.0
            return tgt

        y_sw_tr = np.concatenate([np.zeros((x_tr.shape[0], x_tr.shape[1]), dtype=np.float32), _sw_targets(x_tr_sw.shape[0], x_tr_sw.shape[1], h_tr_sw)], axis=0)
        y_sw_va = np.concatenate([np.zeros((x_va.shape[0], x_va.shape[1]), dtype=np.float32), _sw_targets(x_va_sw.shape[0], x_va_sw.shape[1], h_va_sw)], axis=0)

        for use_gi, strats in ((False, ("v3_ctrl_eeg2s",)), (True, ("v3_transition_hmm", "v3_ctrl_multimodal"))):
            f_tr = np.concatenate([extract_transition_features(x_tr, p_tr_st, include_gaze_imu=use_gi), extract_transition_features(x_tr_sw, p_tr_sw, include_gaze_imu=use_gi)], axis=0)
            f_va = np.concatenate([extract_transition_features(x_va, p_va_st, include_gaze_imu=use_gi), extract_transition_features(x_va_sw, p_va_sw, include_gaze_imu=use_gi)], axis=0)
            det = fit_transition_detector(f_tr, y_sw_tr, f_va, y_sw_va, seed=seeds[0] + fold_id)
            with torch.no_grad():
                f_te_st = extract_transition_features(x_te, p_te_st, include_gaze_imu=use_gi)
                f_te_sw = extract_transition_features(x_te_sw, p_te_sw, include_gaze_imu=use_gi)
                sw_st_c = torch.sigmoid(det(torch.from_numpy(f_te_st))).numpy()
                sw_sw_c = torch.sigmoid(det(torch.from_numpy(f_te_sw))).numpy()

            if use_gi and zero_all_check is None:
                zero_all_check = check_zero_all_controller_invariance(
                    models, x_te, y_te, temperature=temp_t, device=device, det=det
                )

            for strat in strats:
                pr_st, sl_st = _rollout_strategy(strat, x_te, p_te_st, sw_st_c, include_gaze_imu=use_gi)
                pr_sw, sl_sw = _rollout_strategy(strat, x_te_sw, p_te_sw, sw_sw_c, include_gaze_imu=use_gi)
                agg[strat]["st_pred"].append(pr_st)
                agg[strat]["st_y"].append(y_te)
                agg[strat]["sw_pred"].append(pr_sw)
                agg[strat]["sw_y"].append(y_te_post)
                agg[strat]["h_sw"].append(h_te_sw)
                agg[strat]["slew"].append(np.array([0.5 * (sl_st + sl_sw)]))

        zeros_st = np.zeros(p_te_st.shape[:2], dtype=np.float32)
        zeros_sw = np.zeros(p_te_sw.shape[:2], dtype=np.float32)
        for strat in ("v3_argmax", "v3_hysteresis", "v3_causal_hmm"):
            pr_st, sl_st = _rollout_strategy(strat, x_te, p_te_st, zeros_st)
            pr_sw, sl_sw = _rollout_strategy(strat, x_te_sw, p_te_sw, zeros_sw)
            agg[strat]["st_pred"].append(pr_st)
            agg[strat]["st_y"].append(y_te)
            agg[strat]["sw_pred"].append(pr_sw)
            agg[strat]["sw_y"].append(y_te_post)
            agg[strat]["h_sw"].append(h_te_sw)
            agg[strat]["slew"].append(np.array([0.5 * (sl_st + sl_sw)]))

    results: dict[str, Any] = {
        "calibration": {
            "raw_nll": float(np.mean(raw_nlls)),
            "cal_nll": float(np.mean(cal_nlls)),
            "cal_ece_10": float(np.mean(cal_eces)),
        },
        "zero_all_check": zero_all_check
        if zero_all_check is not None
        else {"max_spread": 0.0, "trans_hmm_acc": 0.0, "ctrl_mm_acc": 0.0, "ctrl_mm_fa_hr": 0.0},
        "strategies": {},
    }
    for strat in strat_names:
        m = compute_event_switch_metrics(
            np.concatenate(agg[strat]["st_pred"], axis=0),
            np.concatenate(agg[strat]["st_y"], axis=0),
            np.concatenate(agg[strat]["sw_pred"], axis=0),
            np.concatenate(agg[strat]["sw_y"], axis=0),
            np.concatenate(agg[strat]["h_sw"], axis=0),
        )
        m["mean_gain_slew_db_per_hop"] = float(np.mean(agg[strat]["slew"]))
        results["strategies"][strat] = m
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-03/04 Frozen Calibrated V3 + 4-State Controller Evaluation")
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_controller_eval")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    win_feats = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=s99.HOP_SAMPLES_64HZ, validate_linear_acc=False)

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    report: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        s80._log(f"[{rname.upper()}] Evaluating controllers over frozen calibrated V3 in {cdir}...")
        res = evaluate_controllers_regime(
            regime_name=rname, splits=splits, win_feats=win_feats, y_all=y_all,
            subjects=subjects, trial_ids=trial_ids, ckpt_dir=cdir, seeds=seeds, device=device,
        )
        report["regimes"][rname] = res
        cal = res["calibration"]
        zchk = res.get("zero_all_check", {})
        print(
            f"\n=== EXP-03/04 CONTROLLER MATRIX [{rname.upper()}] "
            f"(NLL {cal['raw_nll']:.4f}->{cal['cal_nll']:.4f}, ECE {cal['cal_ece_10']:.4f}, "
            f"zero_all spread={zchk.get('max_spread', float('nan')):.2e} "
            f"trans_hmm={zchk.get('trans_hmm_acc', float('nan')):.4f} "
            f"ctrl_mm={zchk.get('ctrl_mm_acc', float('nan')):.4f} "
            f"FA/hr={zchk.get('ctrl_mm_fa_hr', float('nan')):.1f}) ===\n"
            f"  {'Strategy':<20} | {'30s 4w':>7} {'Hop 4w':>7} | {'FA/hr':>7} {'Miss%':>6} {'P50(s)':>6} {'P95(s)':>6} {'ESD(s)':>6} | {'SW2.5':>6} {'SW5.0':>6} {'SW10':>6} | {'Slew':>5}"
        )
        print("  " + "-" * 116)
        for sname, m in res["strategies"].items():
            print(
                f"  {sname:<20} | {m['steady_acc_30s']:7.4f} {m['steady_acc_hop']:7.4f} | "
                f"{m['false_switches_per_hour']:7.1f} {100.0 * m['miss_rate']:5.1f}% "
                f"{m['p50_latency_sec']:6.2f} {m['p95_latency_sec']:6.2f} {m['expected_switch_duration_sec']:6.2f} | "
                f"{m['sw_2_5s_4way']:6.4f} {m['sw_5_0s_4way']:6.4f} {m['sw_10_0s_4way']:6.4f} | "
                f"{m['mean_gain_slew_db_per_hop']:5.2f}"
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "controller_eval_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved controller report to {out_json} ({report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
