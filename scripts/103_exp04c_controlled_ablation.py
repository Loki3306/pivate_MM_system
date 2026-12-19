"""EXP-04c: Evidence-Controlled Controller Ablation Benchmark.

Removes the evidence-mixture, boundary-latency, and gain-slew confounds by:
  1. Precomputing ONE shared posterior sequence `p_shared` per trial/splice:
       p_shared_t = (1 - 0.50 * c_t) * p_v3_t + (0.50 * c_t) * p_fast_t
     where `p_v3` is validation-calibrated V3 posterior, `c_t` is frozen-V3
     multimodal transition confidence, and `p_fast` fuses EEG 2s + Gaze.
  2. Feeding the EXACT SAME `p_shared` (and `c_t`) into all shared decision rules:
       - `v3_argmax`             : Raw calibrated V3 reference
       - `shared_argmax`         : Argmax of p_shared (isolates fusion effect)
       - `shared_hysteresis`     : HysteresisBaselineController on p_shared
       - `shared_sticky_hmm`     : CausalHMMController on p_shared
       - `shared_transition_hmm` : Validation-selected TransitionModulatedHMM on (p_shared, c_t)
       - `shared_ctrl_4state`    : Validation-selected CausalAttentionController on (p_shared, c_t)
  3. Computing debounced events/hr (`>= 2` consecutive hops), strict >=2-hop latency,
     pooled + per-transition SW2.5/5/10, identical gain trajectories (`simulate_gain_trajectory`),
     and subject-clustered 95% bootstrap CIs.

Usage:
  python -u scripts/103_exp04c_controlled_ablation.py \\
      --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \\
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \\
      --regime both --out-dir /kaggle/working/v3_exp04c_controlled
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from dataclasses import asdict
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

from src.deployment.attention_controller import (
    AttentionControllerConfig,
    CausalAttentionController,
    CausalHMMController,
    HysteresisBaselineController,
    TransitionModulatedHMMController,
    compute_event_switch_metrics,
    compute_normalized_entropy,
    simulate_gain_trajectory,
)
from src.models.v3_unified_multimodal import (
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")
s101 = importlib.import_module("scripts.101_v3_controller_eval")


def compute_shared_posterior_batch(
    x_np: np.ndarray,
    p_v3: np.ndarray,
    sw_conf: np.ndarray,
    *,
    fast_weight: float = 0.50,
) -> np.ndarray:
    """Compute identical shared posterior `p_shared` `(B, T, K)` across trials."""
    p_fast_eeg = s101.softmax_np(x_np[:, :, :, 0], temperature=1.0)
    p_fast_gaze = s101.softmax_np(x_np[:, :, :, 24], temperature=1.0)
    g_conf = np.clip(np.mean(x_np[:, :, :, 16], axis=-1, keepdims=True), 0.0, 1.0)
    p_fast = (1.0 - 0.5 * g_conf) * p_fast_eeg + (0.5 * g_conf) * p_fast_gaze
    w = np.clip(float(fast_weight) * sw_conf[:, :, None], 0.0, 0.95)
    p_shared = (1.0 - w) * p_v3 + w * p_fast
    return p_shared / np.maximum(p_shared.sum(axis=-1, keepdims=True), 1e-12)


def _rollout_decision_rule(
    rule: str,
    p_seq: np.ndarray,
    sw_conf: np.ndarray,
    *,
    ctrl_cfg: AttentionControllerConfig | None = None,
    hmm_params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Run one decision rule strictly over `(N, T, K)` posterior sequence `p_seq`."""
    n_tr, t_hops, k_cand = p_seq.shape
    if rule in ("v3_argmax", "shared_argmax"):
        return p_seq.argmax(axis=-1).astype(np.int64)

    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    for i in range(n_tr):
        if rule == "shared_hysteresis":
            hyst = HysteresisBaselineController(margin=0.06, min_hops=3)
            for t in range(t_hops):
                preds[i, t], _ = hyst.update(p_seq[i, t])
        elif rule == "shared_sticky_hmm":
            hmm = CausalHMMController(k_cand=k_cand, hazard=0.025)
            for t in range(t_hops):
                preds[i, t], _ = hmm.update(p_seq[i, t])
        elif rule == "shared_transition_hmm":
            th = TransitionModulatedHMMController(k_cand=k_cand, **(hmm_params or {}))
            for t in range(t_hops):
                preds[i, t], _ = th.update(p_seq[i, t], switch_confidence=float(sw_conf[i, t]))
        elif rule == "shared_ctrl_4state":
            ctrl = CausalAttentionController(ctrl_cfg or AttentionControllerConfig())
            for t in range(t_hops):
                unc = compute_normalized_entropy(p_seq[i, t])
                preds[i, t] = int(
                    ctrl.update(p_seq[i, t], switch_confidence=float(sw_conf[i, t]), gaze_confidence=1.0, eeg_uncertainty=unc)["selected"]
                )
        else:
            raise ValueError(f"Unknown decision rule: {rule}")
    return preds


def _subject_bootstrap_ci(
    preds_steady: np.ndarray,
    y_steady: np.ndarray,
    subjects_steady: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute subject-clustered 95% bootstrap CI on 30s mode-vote accuracy."""
    uniq_subjs = np.unique(subjects_steady)
    if len(uniq_subjs) <= 1:
        hits = [float(np.bincount(preds_steady[i]).argmax() == int(y_steady[i])) for i in range(len(y_steady))]
        m = float(np.mean(hits)) if hits else 0.0
        return m, m
    trial_hits = np.array(
        [float(np.bincount(preds_steady[i]).argmax() == int(y_steady[i])) for i in range(len(y_steady))],
        dtype=np.float64,
    )
    by_subj = [trial_hits[subjects_steady == s] for s in uniq_subjs]
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    n_s = len(uniq_subjs)
    for b in range(int(n_boot)):
        draw = rng.integers(0, n_s, size=n_s)
        sample = np.concatenate([by_subj[idx] for idx in draw])
        boots[b] = float(np.mean(sample))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def evaluate_exp04c_regime(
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
    """Run evidence-controlled ablation across 6 rules for one CV regime."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    hmm_grid = [
        {"base_hazard": bh, "hazard_gain": hg, "max_hazard": 0.45, "min_hold_hops": mh, "anchor_hops": 4}
        for bh in (0.002, 0.005, 0.015)
        for mh in (2, 4, 8)
        for hg in (0.20, 0.35)
    ]
    ctrl_grid = [
        AttentionControllerConfig(
            enter_threshold=0.55, confirm_threshold=0.65, margin_threshold=0.04,
            min_confirm_hops=mc, dwell_hops=dw, anchor_hops=4, slow_override_margin=som, max_uncertainty=0.985,
        )
        for mc in (3, 5, 7)
        for dw in (4, 8)
        for som in (0.12, 0.20)
    ]

    fold_caches = []
    zero_check: dict[str, float] = {}

    for fold_id, _fname, tr_idx, va_idx, te_idx in splits:
        x_tr, y_tr, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, s_te, _ = s99.build_trial_trajectories_v3(win_feats, y_all, subjects, trial_ids, te_idx)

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

        def _infer(x_arr: np.ndarray, batch_size: int = 256) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for b0 in range(0, len(x_arr), batch_size):
                    xt = torch.from_numpy(x_arr[b0 : b0 + batch_size]).to(device=device, dtype=torch.float32)
                    lgs = [mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in models]
                    chunks.append(np.mean(lgs, axis=0))
            return np.concatenate(chunks, axis=0)

        def _raw_sw(x_arr: np.ndarray, y_arr: np.ndarray, seed_v: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xt = torch.from_numpy(x_arr).to(device=device, dtype=torch.float32)
            yt = torch.from_numpy(y_arr).to(device=device, dtype=torch.long)
            partner = s96._make_partner(yt)
            g = torch.Generator(device=device)
            g.manual_seed(int(seed_v))
            h_sw, _ = s96.sample_switch_params(xt.shape[0], device=device, generator=g)
            x_sw_t, _ = s100.make_raw_spliced_trajectories_no_synth(xt[partner], yt[partner], xt, yt, h_sw)
            return x_sw_t.cpu().numpy().astype(np.float32), y_arr, h_sw.cpu().numpy().astype(np.int64)

        x_tr_sw, _, h_tr_sw = _raw_sw(x_tr, y_tr, 1000 + fold_id)
        x_va_sw, y_va_post, h_va_sw = _raw_sw(x_va, y_va, 2000 + fold_id)
        x_te_sw, y_te_post, h_te_sw = _raw_sw(x_te, y_te, 20260 + seeds[0] % 97)

        lg_tr_st, lg_tr_sw = _infer(x_tr), _infer(x_tr_sw)
        lg_va_st, lg_va_sw = _infer(x_va), _infer(x_va_sw)
        lg_te_st, lg_te_sw = _infer(x_te), _infer(x_te_sw)

        if str(fold_id) not in cal_data:
            temp_t = s99.fit_temperature_scaling(lg_va_st, np.broadcast_to(y_va[:, None], lg_va_st.shape[:2]))

        p_tr_st, p_tr_sw = s101.softmax_np(lg_tr_st, temp_t), s101.softmax_np(lg_tr_sw, temp_t)
        p_va_st, p_va_sw = s101.softmax_np(lg_va_st, temp_t), s101.softmax_np(lg_va_sw, temp_t)
        p_te_st, p_te_sw = s101.softmax_np(lg_te_st, temp_t), s101.softmax_np(lg_te_sw, temp_t)

        def _sw_tgt(n_tr_v: int, t_h: int, h_arr: np.ndarray) -> np.ndarray:
            t_out = np.zeros((n_tr_v, t_h), dtype=np.float32)
            for idx in range(n_tr_v):
                h0 = int(h_arr[idx])
                t_out[idx, h0 : min(t_h, h0 + 6)] = 1.0
            return t_out

        y_sw_tr = np.concatenate([np.zeros(x_tr.shape[:2], dtype=np.float32), _sw_tgt(x_tr_sw.shape[0], x_tr_sw.shape[1], h_tr_sw)], axis=0)
        y_sw_va = np.concatenate([np.zeros(x_va.shape[:2], dtype=np.float32), _sw_tgt(x_va_sw.shape[0], x_va_sw.shape[1], h_va_sw)], axis=0)
        f_tr = np.concatenate([s101.extract_transition_features(x_tr, p_tr_st, include_gaze_imu=True), s101.extract_transition_features(x_tr_sw, p_tr_sw, include_gaze_imu=True)], axis=0)
        f_va = np.concatenate([s101.extract_transition_features(x_va, p_va_st, include_gaze_imu=True), s101.extract_transition_features(x_va_sw, p_va_sw, include_gaze_imu=True)], axis=0)
        det = s101.fit_transition_detector(f_tr, y_sw_tr, f_va, y_sw_va, seed=seeds[0] + fold_id)

        with torch.no_grad():
            sw_va_st = torch.sigmoid(det(torch.from_numpy(s101.extract_transition_features(x_va, p_va_st, include_gaze_imu=True)))).numpy()
            sw_va_sw = torch.sigmoid(det(torch.from_numpy(s101.extract_transition_features(x_va_sw, p_va_sw, include_gaze_imu=True)))).numpy()
            sw_te_st = torch.sigmoid(det(torch.from_numpy(s101.extract_transition_features(x_te, p_te_st, include_gaze_imu=True)))).numpy()
            sw_te_sw = torch.sigmoid(det(torch.from_numpy(s101.extract_transition_features(x_te_sw, p_te_sw, include_gaze_imu=True)))).numpy()

        p_va_shared_st = compute_shared_posterior_batch(x_va, p_va_st, sw_va_st)
        p_va_shared_sw = compute_shared_posterior_batch(x_va_sw, p_va_sw, sw_va_sw)
        p_te_shared_st = compute_shared_posterior_batch(x_te, p_te_st, sw_te_st)
        p_te_shared_sw = compute_shared_posterior_batch(x_te_sw, p_te_sw, sw_te_sw)

        if not zero_check:
            zero_check = s101.check_zero_all_controller_invariance(
                models, x_te, y_te, temperature=temp_t, device=device, det=det
            )

        fold_caches.append((
            p_va_shared_st, y_va, sw_va_st, p_va_shared_sw, y_va_post, h_va_sw, sw_va_sw,
            p_te_st, p_te_sw, p_te_shared_st, y_te, s_te, sw_te_st, p_te_shared_sw, y_te_post, h_te_sw, sw_te_sw,
        ))

    # Validation selection for Transition-HMM & 4-state Controller using exact same p_shared
    va_sh_arg_m = compute_event_switch_metrics(
        np.concatenate([c[0].argmax(axis=-1) for c in fold_caches]),
        np.concatenate([c[1] for c in fold_caches]),
        np.concatenate([c[3].argmax(axis=-1) for c in fold_caches]),
        np.concatenate([c[4] for c in fold_caches]),
        np.concatenate([c[5] for c in fold_caches]),
    )
    min_va_30s = float(va_sh_arg_m["steady_acc_30s"]) - 0.015

    def _pick_on_val(cands: list[Any], rule_name: str) -> Any:
        scored = []
        for cand in cands:
            st_p = np.concatenate([_rollout_decision_rule(rule_name, c[0], c[2], ctrl_cfg=(cand if rule_name == "shared_ctrl_4state" else None), hmm_params=(cand if rule_name == "shared_transition_hmm" else None)) for c in fold_caches])
            sw_p = np.concatenate([_rollout_decision_rule(rule_name, c[3], c[6], ctrl_cfg=(cand if rule_name == "shared_ctrl_4state" else None), hmm_params=(cand if rule_name == "shared_transition_hmm" else None)) for c in fold_caches])
            m = compute_event_switch_metrics(
                st_p, np.concatenate([c[1] for c in fold_caches]),
                sw_p, np.concatenate([c[4] for c in fold_caches]), np.concatenate([c[5] for c in fold_caches]),
            )
            scored.append((cand, m))
        elig = [s for s in scored if s[1]["steady_acc_30s"] >= min_va_30s]
        pool = elig if elig else sorted(scored, key=lambda x: -x[1]["steady_acc_30s"])[: max(1, len(scored) // 3)]
        return min(pool, key=lambda x: x[1]["debounced_events_per_hour"] + 12.0 * x[1]["expected_switch_duration_sec"])[0]

    best_hmm = _pick_on_val(hmm_grid, "shared_transition_hmm")
    best_ctrl = _pick_on_val(ctrl_grid, "shared_ctrl_4state")

    rules = [
        "v3_argmax",
        "shared_argmax",
        "shared_hysteresis",
        "shared_sticky_hmm",
        "shared_transition_hmm",
        "shared_ctrl_4state",
    ]
    k_cand = int(fold_caches[0][7].shape[-1])
    y_te_all = np.concatenate([c[10] for c in fold_caches])
    s_te_all = np.concatenate([c[11] for c in fold_caches])
    y_te_post_all = np.concatenate([c[14] for c in fold_caches])
    h_te_all = np.concatenate([c[15] for c in fold_caches])

    strategies: dict[str, Any] = {}
    for rule in rules:
        st_l, sw_l = [], []
        for c in fold_caches:
            if rule == "v3_argmax":
                p_in_st, p_in_sw = c[7], c[8]
            else:
                p_in_st, p_in_sw = c[9], c[13]
            st_l.append(_rollout_decision_rule(rule, p_in_st, c[12], ctrl_cfg=best_ctrl, hmm_params=best_hmm))
            sw_l.append(_rollout_decision_rule(rule, p_in_sw, c[16], ctrl_cfg=best_ctrl, hmm_params=best_hmm))

        st_arr = np.concatenate(st_l, axis=0)
        sw_arr = np.concatenate(sw_l, axis=0)
        m = compute_event_switch_metrics(st_arr, y_te_all, sw_arr, y_te_post_all, h_te_all)
        ci_lo, ci_hi = _subject_bootstrap_ci(st_arr, y_te_all, s_te_all, n_boot=1000, seed=seeds[0])
        gain_st = simulate_gain_trajectory(st_arr, k_cand=k_cand)
        gain_sw = simulate_gain_trajectory(sw_arr, k_cand=k_cand)
        m["steady_30s_ci95_lo"] = ci_lo
        m["steady_30s_ci95_hi"] = ci_hi
        m["mean_max_channel_gain_step_db_per_hop"] = 0.5 * (
            gain_st["mean_max_channel_gain_step_db_per_hop"] + gain_sw["mean_max_channel_gain_step_db_per_hop"]
        )
        m["mean_abs_channel_gain_step_db_per_hop"] = 0.5 * (
            gain_st["mean_abs_channel_gain_step_db_per_hop"] + gain_sw["mean_abs_channel_gain_step_db_per_hop"]
        )
        strategies[rule] = m

    return {
        "zero_all_check": zero_check,
        "selected_params": {
            "shared_transition_hmm": best_hmm,
            "shared_ctrl_4state": asdict(best_ctrl),
        },
        "strategies": strategies,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-04c Evidence-Controlled Controller Ablation")
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_exp04c_controlled")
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
        s80._log(f"[{rname.upper()}] Running EXP-04c controlled ablation on frozen V3 in {cdir}...")
        res = evaluate_exp04c_regime(
            regime_name=rname, splits=splits, win_feats=win_feats, y_all=y_all,
            subjects=subjects, trial_ids=trial_ids, ckpt_dir=cdir, seeds=seeds, device=device,
        )
        report["regimes"][rname] = res
        zc = res["zero_all_check"]
        print(
            f"\n=== EXP-04c EVIDENCE-CONTROLLED ABLATION [{rname.upper()}] (zero_all spread={zc['max_spread']:.2e} FA={zc['ctrl_mm_fa_hr']:.1f}) ===\n"
            f"  {'Rule':<22} | {'30s [CI95]':>17} {'Hop':>6} | {'DebFA':>6} {'Flip':>6} {'Miss%':>6} {'P50':>5} {'P95':>5} {'ESD':>5} | {'SW2.5':>6} {'SW10':>6} | {'MaxStep':>7}"
        )
        print("  " + "-" * 124)
        for sname, m in res["strategies"].items():
            ci_str = f"{m['steady_acc_30s']:.3f}[{m['steady_30s_ci95_lo']:.2f},{m['steady_30s_ci95_hi']:.2f}]"
            print(
                f"  {sname:<22} | {ci_str:>17} {m['steady_acc_hop']:6.4f} | "
                f"{m['debounced_events_per_hour']:6.1f} {m['undebounced_flips_per_hour']:6.1f} {100.0 * m['miss_rate']:5.1f}% "
                f"{m['p50_latency_sec']:5.2f} {m['p95_latency_sec']:5.2f} {m['expected_switch_duration_sec']:5.2f} | "
                f"{m['sw_2_5s_per_trans_mean']:6.4f} {m['sw_10_0s_per_trans_mean']:6.4f} | "
                f"{m['mean_max_channel_gain_step_db_per_hop']:7.3f}"
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "exp04c_controlled_ablation.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved EXP-04c report to {out_json} ({report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
