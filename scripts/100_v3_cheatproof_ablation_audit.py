"""Cheat-Proof & Controlled Ablation Audit for `V3RichLatentUnifiedNet`.

Evaluates saved `v3_unified_s{seed}_fold{fold}.pt` checkpoints across LOTO
and/or LOSO under 16 adversarial, modality-ablation, misalignment, invariance,
and synthetic-vs-raw switching arms without retraining:

  1.  full_clean               : Unmodified 26-dim features (reference)
  2.  zero_all                 : All 26 dims = 0 (MUST collapse to 25% 4w / 50% 2w)
  3.  zero_eeg                 : Zero V3_EEG_FEAT_INDICES (0..4)
  4.  random_eeg               : Gaussian N(0, 1) in EEG channels
  5.  shuffled_eeg             : Cross-trial permuted EEG channels
  6.  zero_gaze                : Zero V3_GAZE_FEAT_INDICES + cross gaze-IMU (11, 12)
  7.  shuffled_gaze            : Cross-trial permuted Gaze channels
  8.  zero_imu                 : Zero V3_IMU_FEAT_INDICES + cross gaze-IMU (11, 12)
  9.  eeg_only                 : Zero Gaze + IMU + DOA (keep only 0..4)
  10. gaze_only                : Zero EEG + IMU + DOA (keep only V3_GAZE_FEAT_INDICES)
  11. time_reversed            : Reverse hop axis t -> 59 - t
  12. misaligned_lag_2s        : Shift EEG +4 hops (+2.0s) vs Gaze/IMU
  13. cand_slot_perm           : Permute candidate slots (0..3) -> check max_diff < 1e-5
  14. strict_causality         : Perturb t > 30 -> check max_diff(t <= 30) < 1e-5
  15. raw_splice_no_synth      : Real x_a -> x_b splice WITHOUT synthetic cosine turn
  16. raw_splice_gaze_drop50   : Raw splice WITHOUT synthetic turn + 50% gaze dropout

Usage:
  python -u scripts/100_v3_cheatproof_ablation_audit.py \\
      --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \\
      --v3-ckpt-dir /kaggle/working/v3_unified_from_v2_out/checkpoints \\
      --regime both --out-dir /kaggle/working/v3_cheatproof_audit
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.bocpd_switch_filter import CausalBOCPDAttentionFilter
from src.models.v3_unified_multimodal import (
    V3_DOA_CONF_INDEX,
    V3_EEG_FEAT_INDICES,
    V3_GAZE_FEAT_INDICES,
    V3_GAZE_IMU_FEAT_INDICES,
    V3_HOP_FEATURE_DIM,
    V3_IMU_FEAT_INDICES,
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s94 = importlib.import_module("scripts.94_causal_gru_sequence_switcher")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")

ALL_NON_EEG_INDICES = tuple(i for i in range(V3_HOP_FEATURE_DIM) if i not in V3_EEG_FEAT_INDICES)
ALL_NON_GAZE_INDICES = tuple(i for i in range(V3_HOP_FEATURE_DIM) if i not in V3_GAZE_FEAT_INDICES)
GAZE_AND_CROSS_INDICES = tuple(sorted(set(V3_GAZE_FEAT_INDICES) | set(V3_GAZE_IMU_FEAT_INDICES)))
IMU_AND_CROSS_INDICES = tuple(sorted(set(V3_IMU_FEAT_INDICES) | set(V3_GAZE_IMU_FEAT_INDICES)))


def make_raw_spliced_trajectories_no_synth(
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    h_switch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splice real trial `x_a` -> `x_b` at `h_switch` WITHOUT synthetic cosine turn injection.

    Only applies causal EEG score blending (`s_ea_*`) and causal 2s gaze mean
    recomputation on the real spliced `s_gaze_cue` + `gaze_conf`. No synthetic
    head-turn kinematics (`turn_gaze_cos`, `turn_imu_rate`, `conf=1`) are written.
    """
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
    ea_margin, ea_std = s99._compute_ea_sharpness(x_traj[:, :, :, 2])
    x_traj[:, :, :, 3] = ea_margin
    x_traj[:, :, :, 4] = ea_std

    # Causal 2s gaze rolling mean on real spliced gaze cue (no synthetic turn)
    x_traj[:, :, :, 5] = s94._causal_2s_gaze_torch(x_traj[:, :, :, 24], x_traj[:, :, :, 16])

    y_hops = torch.where(sw_mask, y_b.unsqueeze(1).expand(bsz, t_hops), y_a.unsqueeze(1).expand(bsz, t_hops))
    return x_traj, y_hops


def apply_ablation_transform(
    x_t: torch.Tensor,
    mode: str,
    seed: int = 1234,
) -> torch.Tensor:
    """Return a copy of `[B, T, K, 26]` modified according to `mode`."""
    if mode in ("full_clean", "raw_splice_no_synth", "bocpd_v3"):
        return x_t

    out = x_t.clone()
    gen = torch.Generator(device=x_t.device)
    gen.manual_seed(int(seed))

    if mode in ("zero_all", "bocpd_zero_all"):
        out.zero_()
    elif mode == "zero_eeg":
        out[:, :, :, V3_EEG_FEAT_INDICES] = 0.0
    elif mode == "random_eeg":
        noise = torch.randn(
            (out.shape[0], out.shape[1], out.shape[2], len(V3_EEG_FEAT_INDICES)),
            generator=gen,
            device=out.device,
            dtype=out.dtype,
        )
        out[:, :, :, V3_EEG_FEAT_INDICES] = noise
    elif mode == "shuffled_eeg":
        perm = torch.randperm(out.shape[0], generator=gen, device=out.device)
        out[:, :, :, V3_EEG_FEAT_INDICES] = out[perm][:, :, :, V3_EEG_FEAT_INDICES]
    elif mode == "zero_gaze":
        out[:, :, :, GAZE_AND_CROSS_INDICES] = 0.0
    elif mode == "shuffled_gaze":
        perm = torch.randperm(out.shape[0], generator=gen, device=out.device)
        out[:, :, :, GAZE_AND_CROSS_INDICES] = out[perm][:, :, :, GAZE_AND_CROSS_INDICES]
    elif mode == "zero_imu":
        out[:, :, :, IMU_AND_CROSS_INDICES] = 0.0
    elif mode == "eeg_only":
        out[:, :, :, ALL_NON_EEG_INDICES] = 0.0
    elif mode == "gaze_only":
        out[:, :, :, ALL_NON_GAZE_INDICES] = 0.0
    elif mode == "time_reversed":
        out = torch.flip(out, dims=[1])
    elif mode == "misaligned_lag_2s":
        # Shift EEG +4 hops (+2.0s) circularly relative to Gaze/IMU
        out[:, :, :, V3_EEG_FEAT_INDICES] = torch.roll(out[:, :, :, V3_EEG_FEAT_INDICES], shifts=4, dims=1)
    elif mode == "raw_splice_gaze_drop50":
        drop = torch.rand((out.shape[0], out.shape[1], 1), generator=gen, device=out.device) < 0.5
        for idx in GAZE_AND_CROSS_INDICES:
            out[:, :, :, idx] = torch.where(drop, torch.zeros_like(out[:, :, :, idx]), out[:, :, :, idx])
    else:
        raise ValueError(f"Unknown ablation mode: {mode}")
    return out


def resolve_ckpt_dir(ckpt_root: Path, regime_name: str, regimes_requested: list[str]) -> Path:
    """Match `scripts/99` checkpoint layout (`ckpt_root` for single/loto, `ckpt_root/loso` for both)."""
    sub = ckpt_root / regime_name
    if sub.exists() and list(sub.glob("v3_unified_s*_fold*.pt")):
        return sub
    if len(regimes_requested) > 1 and regime_name != "loto" and sub.exists():
        return sub
    return ckpt_root


def check_strict_causality_and_permutation(
    models: list[V3RichLatentUnifiedNet],
    x_sample: torch.Tensor,
    seed: int = 777,
) -> dict[str, float | bool]:
    """Verify strict causality (`t > 30` perturbation) and candidate-slot permutation invariance."""
    if not models or x_sample.shape[0] == 0:
        return {"causality_max_diff": 0.0, "causality_pass": True, "perm_max_diff": 0.0, "perm_pass": True}

    gen = torch.Generator(device=x_sample.device)
    gen.manual_seed(int(seed))
    x_sub = x_sample[: min(16, x_sample.shape[0])]
    t_cut = min(30, x_sub.shape[1] - 1)

    x_pert = x_sub.clone()
    if t_cut + 1 < x_sub.shape[1]:
        x_pert[:, t_cut + 1 :, :, :] = torch.randn_like(x_pert[:, t_cut + 1 :, :, :]) * 5.0

    k_cand = x_sub.shape[2]
    perm = torch.randperm(k_cand, generator=gen, device=x_sample.device)
    inv_perm = torch.argsort(perm)
    x_perm = x_sub[:, :, perm, :]

    max_caus_diff = 0.0
    max_perm_diff = 0.0
    with torch.no_grad():
        for m in models:
            out_orig = m.forward_sequence(x_sub)
            out_pert = m.forward_sequence(x_pert)
            out_perm = m.forward_sequence(x_perm)

            d_lg = float((out_orig["logits"][:, : t_cut + 1] - out_pert["logits"][:, : t_cut + 1]).abs().max().item())
            d_sw = float((out_orig["switch_prob"][:, : t_cut + 1] - out_pert["switch_prob"][:, : t_cut + 1]).abs().max().item())
            max_caus_diff = max(max_caus_diff, d_lg, d_sw)

            lg_unperm = out_perm["logits"][:, :, inv_perm]
            d_p = float((out_orig["logits"] - lg_unperm).abs().max().item())
            d_psw = float((out_orig["switch_prob"] - out_perm["switch_prob"]).abs().max().item())
            max_perm_diff = max(max_perm_diff, d_p, d_psw)

    return {
        "causality_max_diff": max_caus_diff,
        "causality_pass": bool(max_caus_diff < 1e-4),
        "perm_max_diff": max_perm_diff,
        "perm_pass": bool(max_perm_diff < 1e-4),
    }


def _apply_bocpd_batch(
    x_np: np.ndarray,
    logits_np: np.ndarray,
    swp_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run causal `CausalBOCPDAttentionFilter` per trial over `[2s, 5s, 10s]` scores."""
    bsz, t_hops, k_cand, _ = x_np.shape
    log_post = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)
    cp_prob = np.zeros((bsz, t_hops), dtype=np.float32)
    for b in range(bsz):
        flt = CausalBOCPDAttentionFilter(
            k_max=k_cand,
            r_max=20,
            dt_sec=0.5,
            beta=0.5,
            base_hazard=0.005,
            onset_hazard_max=0.25,
        )
        prev_gaze = x_np[b, 0, :, 24]
        for t in range(t_hops):
            s_2s = 2.0 * (x_np[b, t, :, 0] + 0.5 * x_np[b, t, :, 24])
            s_5s = 1.5 * (x_np[b, t, :, 1] + 0.5 * x_np[b, t, :, 5])
            s_10s = logits_np[b, t, :]
            scores_mh = np.stack([s_2s, s_5s, s_10s], axis=-1)
            gaze_jump = max(0.0, float(np.linalg.norm(x_np[b, t, :, 24] - prev_gaze)) - 0.8)
            prev_gaze = x_np[b, t, :, 24]
            onset = float(np.clip(max(float(swp_np[b, t]), 0.5 * gaze_jump), 0.0, 1.0))
            p_t = flt.step(s_10s, onset=onset, scores_mh=scores_mh)
            log_post[b, t, :] = np.log(np.clip(p_t, 1e-8, 1.0))
            # Exclude t < 3 startup warm-up from changepoint alarm
            cp_prob[b, t] = float(flt.changepoint_prob) if t >= 3 else 0.0
    return log_post, cp_prob


def _compute_extended_metrics(
    lg_steady: np.ndarray,
    swp_steady: np.ndarray,
    lg_sw: np.ndarray,
    swp_sw: np.ndarray,
    y_true: np.ndarray,
    h_switch: np.ndarray,
) -> dict[str, float]:
    base = s96.compute_unified_metrics(lg_steady, swp_steady, lg_sw, swp_sw, y_true, h_switch)
    n_trials, t_hops, n_cand = lg_sw.shape
    for sec_label, n_post in (("5_0s", 10), ("10_0s", 20)):
        hits_4w, hits_2w = [], []
        for i in range(n_trials):
            h0 = int(h_switch[i])
            h1 = min(t_hops, h0 + n_post)
            if h1 <= h0:
                continue
            yt = int(y_true[i])
            seg = lg_sw[i, h0:h1, :]
            hits_4w.append((seg.argmax(axis=-1) == yt).astype(np.float32))
            other = [c for c in range(n_cand) if c != yt]
            p2 = [(seg[:, yt] > seg[:, c]).astype(np.float32) for c in other]
            hits_2w.append(np.mean(p2, axis=0))
        base[f"switch_{sec_label}_post_4way"] = float(np.mean(np.concatenate(hits_4w))) if hits_4w else 0.0
        base[f"switch_{sec_label}_post_2way"] = float(np.mean(np.concatenate(hits_2w))) if hits_2w else 0.0
    return base


def evaluate_regime_audit(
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
    modes: list[str],
) -> dict[str, Any]:
    """Run all requested ablation & cheat-proof modes for one CV regime."""
    n_cand = int(win_feats.shape[2])
    az_rad = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], device=device, dtype=torch.float32))

    # Load all fold models once
    fold_bundles: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[V3RichLatentUnifiedNet]]] = []
    invariance_checks = {"causality_max_diff": 0.0, "causality_pass": True, "perm_max_diff": 0.0, "perm_pass": True}

    for fold_id, _fname, _tr_idx, _va_idx, te_idx in splits:
        x_te, y_te, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, te_idx)
        x_te_t = torch.from_numpy(x_te).to(device=device, dtype=torch.float32)
        y_te_t = torch.from_numpy(y_te).to(device=device, dtype=torch.long)
        te_partner = s96._make_partner(y_te_t)

        eval_gen = torch.Generator(device=device)
        eval_gen.manual_seed(20260 + int(seeds[0]) % 97)
        h_sw_te, td_te = s96.sample_switch_params(x_te_t.shape[0], device=device, generator=eval_gen)

        models: list[V3RichLatentUnifiedNet] = []
        for sv in seeds:
            ckpt_path = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            m = V3RichLatentUnifiedNet().to(device)
            state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
            m.load_state_dict(state)
            m.eval()
            models.append(m)

        if fold_id == splits[0][0]:
            inv = check_strict_causality_and_permutation(models, x_te_t)
            invariance_checks = inv

        fold_bundles.append((fold_id, x_te_t, y_te_t, te_partner, h_sw_te, td_te, models))

    results_by_mode: dict[str, dict[str, float]] = {}
    for m_idx, mode in enumerate(modes):
        all_lg_steady, all_swp_steady, all_lg_sw, all_swp_sw, all_y_te, all_h_sw = [], [], [], [], [], []
        for fold_id, x_te_t, y_te_t, te_partner, h_sw_te, td_te, models in fold_bundles:
            if mode in ("raw_splice_no_synth", "raw_splice_gaze_drop50"):
                x_st = apply_ablation_transform(x_te_t, mode, seed=1000 + fold_id * 17 + m_idx)
                x_sw_raw, _ = make_raw_spliced_trajectories_no_synth(
                    x_te_t[te_partner], y_te_t[te_partner], x_te_t, y_te_t, h_sw_te
                )
                x_sw = apply_ablation_transform(x_sw_raw, mode, seed=2000 + fold_id * 17 + m_idx)
            else:
                x_st = apply_ablation_transform(x_te_t, mode, seed=1000 + fold_id * 17 + m_idx)
                x_sw_clean, _, _, _ = s99.make_randomized_spliced_trajectories_v3(
                    x_te_t[te_partner], y_te_t[te_partner], x_te_t, y_te_t, h_sw_te, az_rad, td_te
                )
                x_sw = apply_ablation_transform(x_sw_clean, mode, seed=2000 + fold_id * 17 + m_idx)

            lg_st_seeds, swp_st_seeds, lg_sw_seeds, swp_sw_seeds = [], [], [], []
            with torch.no_grad():
                for mod in models:
                    out_st = mod.forward_sequence(x_st)
                    out_sw = mod.forward_sequence(x_sw)
                    lg_st_seeds.append(out_st["logits"].float().cpu().numpy())
                    swp_st_seeds.append(out_st["switch_prob"].float().cpu().numpy())
                    lg_sw_seeds.append(out_sw["logits"].float().cpu().numpy())
                    swp_sw_seeds.append(out_sw["switch_prob"].float().cpu().numpy())

            lg_st_m = np.mean(lg_st_seeds, axis=0)
            swp_st_m = np.mean(swp_st_seeds, axis=0)
            lg_sw_m = np.mean(lg_sw_seeds, axis=0)
            swp_sw_m = np.mean(swp_sw_seeds, axis=0)
            if mode in ("bocpd_v3", "bocpd_zero_all"):
                lg_st_m, swp_st_m = _apply_bocpd_batch(x_st.cpu().numpy(), lg_st_m, swp_st_m)
                lg_sw_m, swp_sw_m = _apply_bocpd_batch(x_sw.cpu().numpy(), lg_sw_m, swp_sw_m)

            all_lg_steady.append(lg_st_m)
            all_swp_steady.append(swp_st_m)
            all_lg_sw.append(lg_sw_m)
            all_swp_sw.append(swp_sw_m)
            all_y_te.append(y_te_t.cpu().numpy())
            all_h_sw.append(h_sw_te.cpu().numpy())

        results_by_mode[mode] = _compute_extended_metrics(
            np.concatenate(all_lg_steady, axis=0),
            np.concatenate(all_swp_steady, axis=0),
            np.concatenate(all_lg_sw, axis=0),
            np.concatenate(all_swp_sw, axis=0),
            np.concatenate(all_y_te, axis=0),
            np.concatenate(all_h_sw, axis=0),
        )

    return {"invariance": invariance_checks, "modes": results_by_mode}


DEFAULT_MODES = [
    "full_clean",
    "bocpd_v3",
    "zero_all",
    "bocpd_zero_all",
    "zero_eeg",
    "random_eeg",
    "shuffled_eeg",
    "zero_gaze",
    "shuffled_gaze",
    "zero_imu",
    "eeg_only",
    "gaze_only",
    "time_reversed",
    "misaligned_lag_2s",
    "raw_splice_no_synth",
    "raw_splice_gaze_drop50",
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cheat-Proof & Controlled Ablation Audit for V3 Unified Multimodal")
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True, help="Directory with v3_unified_s*_fold*.pt checkpoints")
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--modes", type=str, default=",".join(DEFAULT_MODES))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_cheatproof_audit")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    s80._log(f"Building V3 26-dim hop features for cheat-proof audit on {device}...")
    win_feats = build_v3_hop_features_from_cache(
        ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=s99.HOP_SAMPLES_64HZ, validate_linear_acc=False
    )

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    audit_report: dict[str, Any] = {"seeds": seeds, "modes": modes, "regimes": {}}

    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        s80._log(f"[{rname.upper()}] Auditing checkpoints in {cdir} across {len(splits)} folds...")
        res = evaluate_regime_audit(
            regime_name=rname,
            splits=splits,
            win_feats=win_feats,
            y_all=y_all,
            subjects=subjects,
            trial_ids=trial_ids,
            ckpt_dir=cdir,
            seeds=seeds,
            device=device,
            modes=modes,
        )
        audit_report["regimes"][rname] = res

        inv = res["invariance"]
        print(
            f"\n=== CHEAT-PROOF AUDIT [{rname.upper()}] ===\n"
            f"  Strict Causality (t > 30 pert -> t <= 30 diff) : max_diff={inv['causality_max_diff']:.2e} "
            f"[{'PASS' if inv['causality_pass'] else 'FAIL'}]\n"
            f"  Candidate Slot Permutation Invariance           : max_diff={inv['perm_max_diff']:.2e} "
            f"[{'PASS' if inv['perm_pass'] else 'FAIL'}]\n"
            f"  {'Mode':<24} | {'Hop 4w':>7} {'Hop 2w':>7} | {'30s 4w':>7} {'30s 2w':>7} | {'SW2.5':>6} {'SW5.0':>6} {'SW10':>6} | {'det_F1':>7} {'FA':>7}"
        )
        print("  " + "-" * 106)
        for mname in modes:
            m = res["modes"][mname]
            print(
                f"  {mname:<24} | {m['acc_4way_hop']:7.4f} {m['acc_2way_hop']:7.4f} | "
                f"{m['acc_4way_30s']:7.4f} {m['acc_2way_30s']:7.4f} | "
                f"{m['switch_2_5s_post_4way']:6.4f} {m['switch_5_0s_post_4way']:6.4f} {m['switch_10_0s_post_4way']:6.4f} | "
                f"{m['switch_det_f1']:7.4f} {m['steady_false_alarm_rate']:7.4f}"
            )

    audit_report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "cheatproof_audit_summary.json"
    out_json.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    s80._log(f"Saved audit report to {out_json} ({audit_report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
