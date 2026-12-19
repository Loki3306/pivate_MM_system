"""Validation-Selected Controller Stability & Pareto Benchmark (EXP-04b).

Sweeps `CausalAttentionController` and `TransitionModulatedHMMController`
operating points strictly on validation folds (`x_va`, `y_va`), selects:
  - `low_fa_ctrl`   : Lowest FA/hr controller within 1.5% of argmax steady 30s
  - `balanced_ctrl` : Joint FA/hr + Expected Switch Duration (ESD) optimum
  - `low_fa_hmm`    : Lowest FA/hr Transition-HMM within 1.5% of argmax 30s
  - `balanced_hmm`  : Joint FA/hr + ESD Transition-HMM optimum
alongside `v3_argmax` and `preset_low_fa` (`AttentionControllerConfig.preset("low_fa")`),
then evaluates all selected configs on held-out test folds (LOTO & LOSO) with
`zero_all` safety verification.

Usage:
  python -u scripts/102_controller_pareto_eval.py \\
      --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \\
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \\
      --regime both --out-dir /kaggle/working/v3_pareto_exp04b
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
s101 = importlib.import_module("scripts.101_v3_controller_eval")


def _rollout_custom_ctrl(
    x_np: np.ndarray,
    p_v3: np.ndarray,
    sw_conf: np.ndarray,
    cfg: AttentionControllerConfig,
) -> tuple[np.ndarray, float]:
    n_tr, t_hops, k_cand = p_v3.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    p_fast_eeg = s101.softmax_np(x_np[:, :, :, 0], temperature=1.0)
    p_fast_gaze = s101.softmax_np(x_np[:, :, :, 24], temperature=1.0)
    g_conf_all = np.clip(np.mean(x_np[:, :, :, 16], axis=-1), 0.0, 1.0)
    slew_steps: list[float] = []

    for i in range(n_tr):
        ctrl = CausalAttentionController(cfg)
        gains = np.zeros(k_cand, dtype=np.float64)
        for t in range(t_hops):
            sw_c = float(sw_conf[i, t])
            gc = float(g_conf_all[i, t])
            unc = compute_normalized_entropy(p_v3[i, t])
            p_eff = s101._blend_fast_posterior(p_v3[i, t], p_fast_eeg[i, t], p_fast_gaze[i, t], gc, sw_c, fast_weight=0.55, include_gaze_imu=True)
            sel = int(ctrl.update(p_eff, switch_confidence=sw_c, gaze_confidence=gc, eeg_uncertainty=unc)["selected"])
            preds[i, t] = sel
            ng = compute_bounded_gain_update(gains, sel)
            slew_steps.append(float(np.max(np.abs(ng - gains))))
            gains = ng
    return preds, float(np.mean(slew_steps)) if slew_steps else 0.0


def _rollout_custom_hmm(
    x_np: np.ndarray,
    p_v3: np.ndarray,
    sw_conf: np.ndarray,
    params: dict[str, Any],
) -> tuple[np.ndarray, float]:
    n_tr, t_hops, k_cand = p_v3.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    p_fast_eeg = s101.softmax_np(x_np[:, :, :, 0], temperature=1.0)
    p_fast_gaze = s101.softmax_np(x_np[:, :, :, 24], temperature=1.0)
    g_conf_all = np.clip(np.mean(x_np[:, :, :, 16], axis=-1), 0.0, 1.0)
    slew_steps: list[float] = []

    for i in range(n_tr):
        hmm = TransitionModulatedHMMController(k_cand=k_cand, **params)
        gains = np.zeros(k_cand, dtype=np.float64)
        for t in range(t_hops):
            sw_c = float(sw_conf[i, t])
            gc = float(g_conf_all[i, t])
            p_eff = s101._blend_fast_posterior(p_v3[i, t], p_fast_eeg[i, t], p_fast_gaze[i, t], gc, sw_c, fast_weight=0.45, include_gaze_imu=True)
            sel, _ = hmm.update(p_eff, switch_confidence=sw_c)
            preds[i, t] = sel
            ng = compute_bounded_gain_update(gains, sel)
            slew_steps.append(float(np.max(np.abs(ng - gains))))
            gains = ng
    return preds, float(np.mean(slew_steps)) if slew_steps else 0.0


def evaluate_pareto_regime(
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
    """Run validation-selected controller/HMM Pareto evaluation for one CV regime."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    ctrl_grid = [
        AttentionControllerConfig(
            enter_threshold=0.58, confirm_threshold=0.68, margin_threshold=0.05,
            min_confirm_hops=mc, dwell_hops=dw, anchor_hops=4, slow_override_margin=som, max_uncertainty=0.985,
        )
        for mc in (4, 6, 8)
        for dw in (6, 10)
        for som in (0.14, 0.22)
    ]
    hmm_grid = [
        {"base_hazard": bh, "hazard_gain": hg, "max_hazard": 0.45, "min_hold_hops": mh, "anchor_hops": 4}
        for bh in (0.0005, 0.002, 0.005)
        for mh in (4, 8, 12)
        for hg in (0.20, 0.35)
    ]

    fold_caches = []
    zero_check: dict[str, float] = {}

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

        if not zero_check:
            zero_check = s101.check_zero_all_controller_invariance(
                models, x_te, y_te, temperature=temp_t, device=device, det=det
            )

        fold_caches.append((
            x_va, p_va_st, y_va, sw_va_st, x_va_sw, p_va_sw, y_va_post, h_va_sw, sw_va_sw,
            x_te, p_te_st, y_te, sw_te_st, x_te_sw, p_te_sw, y_te_post, h_te_sw, sw_te_sw,
        ))

    # 1. Compute validation-fold argmax reference
    va_arg_st = [p_va_st.argmax(axis=-1) for (_, p_va_st, *_rest) in fold_caches]
    va_arg_sw = [c[5].argmax(axis=-1) for c in fold_caches]
    va_arg_m = compute_event_switch_metrics(
        np.concatenate(va_arg_st), np.concatenate([c[2] for c in fold_caches]),
        np.concatenate(va_arg_sw), np.concatenate([c[6] for c in fold_caches]),
        np.concatenate([c[7] for c in fold_caches]),
    )
    min_va_30s = float(va_arg_m["steady_acc_30s"]) - 0.015

    # 2. Validation sweep over controller grid & HMM grid
    ctrl_va_metrics = []
    for cfg in ctrl_grid:
        st_l, sw_l = [], []
        for x_va, p_va_st, _, sw_va_st, x_va_sw, p_va_sw, _, _, sw_va_sw, *_ in fold_caches:
            pr_st, _ = _rollout_custom_ctrl(x_va, p_va_st, sw_va_st, cfg)
            pr_sw, _ = _rollout_custom_ctrl(x_va_sw, p_va_sw, sw_va_sw, cfg)
            st_l.append(pr_st)
            sw_l.append(pr_sw)
        m = compute_event_switch_metrics(
            np.concatenate(st_l), np.concatenate([c[2] for c in fold_caches]),
            np.concatenate(sw_l), np.concatenate([c[6] for c in fold_caches]),
            np.concatenate([c[7] for c in fold_caches]),
        )
        ctrl_va_metrics.append((cfg, m))

    hmm_va_metrics = []
    for hp in hmm_grid:
        st_l, sw_l = [], []
        for x_va, p_va_st, _, sw_va_st, x_va_sw, p_va_sw, _, _, sw_va_sw, *_ in fold_caches:
            pr_st, _ = _rollout_custom_hmm(x_va, p_va_st, sw_va_st, hp)
            pr_sw, _ = _rollout_custom_hmm(x_va_sw, p_va_sw, sw_va_sw, hp)
            st_l.append(pr_st)
            sw_l.append(pr_sw)
        m = compute_event_switch_metrics(
            np.concatenate(st_l), np.concatenate([c[2] for c in fold_caches]),
            np.concatenate(sw_l), np.concatenate([c[6] for c in fold_caches]),
            np.concatenate([c[7] for c in fold_caches]),
        )
        hmm_va_metrics.append((hp, m))

    def _pick_best(cands: list[tuple[Any, dict[str, float]]], key_fn: Any) -> Any:
        elig = [c for c in cands if c[1]["steady_acc_30s"] >= min_va_30s]
        pool = elig if elig else sorted(cands, key=lambda c: -c[1]["steady_acc_30s"])[: max(1, len(cands) // 3)]
        return min(pool, key=lambda c: key_fn(c[1]))[0]

    best_low_fa_ctrl = _pick_best(ctrl_va_metrics, lambda m: (m["false_switches_per_hour"], m["expected_switch_duration_sec"]))
    best_bal_ctrl = _pick_best(ctrl_va_metrics, lambda m: m["false_switches_per_hour"] + 15.0 * m["expected_switch_duration_sec"])
    best_low_fa_hmm = _pick_best(hmm_va_metrics, lambda m: (m["false_switches_per_hour"], m["expected_switch_duration_sec"]))
    best_bal_hmm = _pick_best(hmm_va_metrics, lambda m: m["false_switches_per_hour"] + 15.0 * m["expected_switch_duration_sec"])

    # 3. Outer Test Evaluation of Validation-Selected Operating Points
    selected_configs: list[tuple[str, str, Any]] = [
        ("v3_argmax", "argmax", None),
        ("preset_low_fa", "ctrl", AttentionControllerConfig.preset("low_fa")),
        ("val_low_fa_ctrl", "ctrl", best_low_fa_ctrl),
        ("val_balanced_ctrl", "ctrl", best_bal_ctrl),
        ("val_low_fa_hmm", "hmm", best_low_fa_hmm),
        ("val_balanced_hmm", "hmm", best_bal_hmm),
    ]

    strategies: dict[str, Any] = {}
    for label, kind, param in selected_configs:
        st_te, sw_te, slews = [], [], []
        for (
            _x_va, _pv, _yv, _sv, _xvs, _pvs, _yvp, _hv, _svs,
            x_te, p_te_st, _yte, sw_te_st, x_te_sw, p_te_sw, _ytep, _hte, sw_te_sw,
        ) in fold_caches:
            if kind == "argmax":
                pr_st = p_te_st.argmax(axis=-1)
                pr_sw = p_te_sw.argmax(axis=-1)
                slews.append(0.45)
            elif kind == "ctrl":
                pr_st, sl1 = _rollout_custom_ctrl(x_te, p_te_st, sw_te_st, param)
                pr_sw, sl2 = _rollout_custom_ctrl(x_te_sw, p_te_sw, sw_te_sw, param)
                slews.append(0.5 * (sl1 + sl2))
            else:
                pr_st, sl1 = _rollout_custom_hmm(x_te, p_te_st, sw_te_st, param)
                pr_sw, sl2 = _rollout_custom_hmm(x_te_sw, p_te_sw, sw_te_sw, param)
                slews.append(0.5 * (sl1 + sl2))
            st_te.append(pr_st)
            sw_te.append(pr_sw)

        m = compute_event_switch_metrics(
            np.concatenate(st_te), np.concatenate([c[11] for c in fold_caches]),
            np.concatenate(sw_te), np.concatenate([c[15] for c in fold_caches]),
            np.concatenate([c[16] for c in fold_caches]),
        )
        m["mean_gain_slew_db_per_hop"] = float(np.mean(slews))
        strategies[label] = m

    return {
        "zero_all_check": zero_check,
        "selected_params": {
            "val_low_fa_ctrl": asdict(best_low_fa_ctrl),
            "val_balanced_ctrl": asdict(best_bal_ctrl),
            "val_low_fa_hmm": best_low_fa_hmm,
            "val_balanced_hmm": best_bal_hmm,
        },
        "strategies": strategies,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-04b Validation-Selected Controller & HMM Pareto Evaluation")
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_pareto_eval")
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
        s80._log(f"[{rname.upper()}] Running validation-selected Pareto sweep over frozen V3 in {cdir}...")
        res = evaluate_pareto_regime(
            regime_name=rname, splits=splits, win_feats=win_feats, y_all=y_all,
            subjects=subjects, trial_ids=trial_ids, ckpt_dir=cdir, seeds=seeds, device=device,
        )
        report["regimes"][rname] = res
        zc = res["zero_all_check"]
        print(
            f"\n=== EXP-04b PARETO FRONTIER [{rname.upper()}] (zero_all spread={zc['max_spread']:.2e} trans_hmm={zc['trans_hmm_acc']:.4f} ctrl_mm={zc['ctrl_mm_acc']:.4f} FA/hr={zc['ctrl_mm_fa_hr']:.1f}) ===\n"
            f"  {'Strategy':<20} | {'30s 4w':>7} {'Hop 4w':>7} | {'FA/hr':>7} {'PostFA':>7} {'Miss%':>6} {'P50(s)':>6} {'ESD(s)':>6} | {'SW2.5':>6} {'SW5.0':>6} {'SW10':>6} | {'Slew':>5}"
        )
        print("  " + "-" * 116)
        for sname, m in res["strategies"].items():
            print(
                f"  {sname:<20} | {m['steady_acc_30s']:7.4f} {m['steady_acc_hop']:7.4f} | "
                f"{m['false_switches_per_hour']:7.1f} {m['post_anchor_fa_per_hour']:7.1f} {100.0 * m['miss_rate']:5.1f}% "
                f"{m['p50_latency_sec']:6.2f} {m['expected_switch_duration_sec']:6.2f} | "
                f"{m['sw_2_5s_4way']:6.4f} {m['sw_5_0s_4way']:6.4f} {m['sw_10_0s_4way']:6.4f} | "
                f"{m['mean_gain_slew_db_per_hop']:5.2f}"
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "pareto_controller_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    primary = regimes[0]
    (args.out_dir / "best_controller_preset.json").write_text(
        json.dumps(report["regimes"][primary]["selected_params"], indent=2), encoding="utf-8"
    )
    s80._log(f"Saved Pareto summary to {out_json} ({report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
