"""Unit tests for `src/deployment/attention_controller.py` and `scripts/101_v3_controller_eval.py`."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_controller import (
    AttentionControllerConfig,
    CausalAttentionController,
    CausalHMMController,
    ControllerMode,
    HysteresisBaselineController,
    TransitionModulatedHMMController,
    compute_bounded_gain_update,
    compute_event_switch_metrics,
    compute_normalized_entropy,
    simulate_gain_trajectory,
)
from src.models.v3_unified_multimodal import V3_HOP_FEATURE_DIM, V3RichLatentUnifiedNet

s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
s102 = importlib.import_module("scripts.102_controller_pareto_eval")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")
t100 = importlib.import_module("tests.test_v3_cheatproof_audit")


def test_controller_uncertainty_hold_and_sustained_switch() -> None:
    cfg = AttentionControllerConfig(
        enter_threshold=0.6,
        confirm_threshold=0.7,
        margin_threshold=0.05,
        min_confirm_hops=2,
        dwell_hops=2,
        warmup_hops=1,
        max_uncertainty=0.8,
    )
    ctrl = CausalAttentionController(cfg)

    # First hop selects candidate 0
    r0 = ctrl.update(np.array([0.85, 0.05, 0.05, 0.05]), switch_confidence=0.1, eeg_uncertainty=0.2)
    assert r0["selected"] == 0
    assert r0["mode"] == ControllerMode.STEADY.name
    assert r0["change"] is False

    # High uncertainty holds candidate 0 even if candidate 1 leads slightly (sw_conf below enter_threshold)
    r_unc = ctrl.update(np.array([0.24, 0.28, 0.24, 0.24]), switch_confidence=0.4, eeg_uncertainty=0.95)
    assert r_unc["selected"] == 0
    assert r_unc["mode"] == ControllerMode.UNCERTAIN.name
    assert r_unc["change"] is False

    # First strong hop -> SUSPECTED (does not commit yet)
    r1 = ctrl.update(np.array([0.15, 0.70, 0.08, 0.07]), switch_confidence=0.8, eeg_uncertainty=0.3)
    assert r1["selected"] == 0
    assert r1["mode"] == ControllerMode.SUSPECTED.name
    assert r1["change"] is False

    # Second sustained hop -> CONFIRMED switch to 1
    r2 = ctrl.update(np.array([0.10, 0.75, 0.08, 0.07]), switch_confidence=0.85, eeg_uncertainty=0.3)
    assert r2["selected"] == 1
    assert r2["previous"] == 0
    assert r2["mode"] == ControllerMode.CONFIRMED.name
    assert r2["change"] is True


def test_controller_input_validation_and_gain_bounds() -> None:
    ctrl = CausalAttentionController()
    with pytest.raises(ValueError):
        ctrl.update(np.array([0.0, 0.0, 0.0, 0.0]), switch_confidence=0.1)
    with pytest.raises(ValueError):
        ctrl.update(np.array([0.5, -0.1, 0.4, 0.2]), switch_confidence=0.1)

    gains = np.array([-8.0, -8.0, 0.0, -8.0])
    ng = compute_bounded_gain_update(gains, selected_candidate=0, lam=0.5, target_db=0.0, suppress_db=-8.0, max_step_db=2.0)
    assert np.all(ng >= -8.0) and np.all(ng <= 0.0)
    assert np.max(np.abs(ng - gains)) <= 2.0 + 1e-9
    assert compute_normalized_entropy(np.array([0.25, 0.25, 0.25, 0.25])) == pytest.approx(1.0, abs=1e-6)


def test_event_switch_metrics_and_comparators() -> None:
    # Steady predictions match truth -> 0 FA/hr, 100% steady
    st_pred = np.zeros((4, 60), dtype=np.int64)
    st_y = np.zeros(4, dtype=np.int64)
    # Switch predictions flip 2 hops after h_switch=20 -> latency 1.5s (3*0.5s or 2*0.5s)
    sw_pred = np.zeros((4, 60), dtype=np.int64)
    h_sw = np.full(4, 20, dtype=np.int64)
    for i in range(4):
        sw_pred[i, 22:] = 1
    sw_y = np.ones(4, dtype=np.int64)

    m = compute_event_switch_metrics(st_pred, st_y, sw_pred, sw_y, h_sw, hop_sec=0.5)
    assert m["steady_acc_30s"] == 1.0
    assert m["false_switches_per_hour"] == 0.0
    assert m["miss_rate"] == 0.0
    assert m["p50_latency_sec"] == pytest.approx(1.5, abs=1e-6)
    assert m["expected_switch_duration_sec"] == pytest.approx(1.5, abs=1e-6)


def test_temperature_scaling_and_scripts_101_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    overconf_logits = rng.normal(0.0, 4.0, size=(20, 60, 4))
    y_va = rng.integers(0, 4, size=(20,))
    t_fit = s99.fit_temperature_scaling(overconf_logits, np.broadcast_to(y_va[:, None], (20, 60)))
    assert 0.25 <= t_fit <= 5.0
    raw_c = s99.compute_calibration_metrics(overconf_logits, y_va, temperature=1.0)
    cal_c = s99.compute_calibration_metrics(overconf_logits, y_va, temperature=t_fit)
    assert cal_c["nll"] <= raw_c["nll"] + 1e-6

    win_feats, y_all, subjects, trial_ids = t100._make_synthetic_win_feats(n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = V3RichLatentUnifiedNet()
    torch.save(model.state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.25}}}), encoding="utf-8")

    idx = np.arange(len(y_all), dtype=np.int64)
    splits = [(0, "fold0", idx, idx, idx)]
    res = s101.evaluate_controllers_regime(
        regime_name="loto",
        splits=splits,
        win_feats=win_feats,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
    )
    for strat in (
        "v3_argmax",
        "v3_hysteresis",
        "v3_causal_hmm",
        "v3_transition_hmm",
        "v3_ctrl_eeg2s",
        "v3_ctrl_multimodal",
    ):
        assert strat in res["strategies"]
        assert "false_switches_per_hour" in res["strategies"][strat]
        assert "expected_switch_duration_sec" in res["strategies"][strat]


def test_default_uncertainty_threshold_transition_hmm_and_zero_all(tmp_path: Path) -> None:
    # (a) Normal calibrated 4-way posterior does NOT trigger UNCERTAIN with default config
    default_cfg = AttentionControllerConfig()
    assert default_cfg.max_uncertainty == pytest.approx(0.985, abs=1e-6)
    ctrl = CausalAttentionController(default_cfg)
    p_cal = np.array([0.45, 0.22, 0.18, 0.15])
    unc_cal = compute_normalized_entropy(p_cal)
    assert 0.85 < unc_cal < default_cfg.max_uncertainty
    for _ in range(3):
        r = ctrl.update(p_cal, switch_confidence=0.1, eeg_uncertainty=unc_cal)
        assert r["mode"] != ControllerMode.UNCERTAIN.name
        assert r["selected"] == 0

    # (b) TransitionModulatedHMMController resists 1-hop steady jitter and switches cleanly on spike
    hmm = TransitionModulatedHMMController(
        k_cand=4,
        base_hazard=0.005,
        hazard_gain=0.35,
        max_hazard=0.45,
        min_hold_hops=2,
        warmup_hops=4,
    )
    # Uniform input keeps candidate 0 without switching
    sel_u, chg_u = hmm.update(np.array([0.25, 0.25, 0.25, 0.25]), switch_confidence=0.0)
    assert sel_u == 0
    assert chg_u is False

    hmm.reset()
    for t in range(5):
        sel, chg = hmm.update(np.array([0.70, 0.10, 0.10, 0.10]), switch_confidence=0.05)
        assert sel == 0
        assert chg is False

    # 1-hop steady jitter with low switch_confidence should not switch
    sel_jit, chg_jit = hmm.update(np.array([0.20, 0.60, 0.10, 0.10]), switch_confidence=0.05)
    assert sel_jit == 0
    assert chg_jit is False

    # Re-anchor steady for 2 hops to satisfy min_hold_hops, then spike switch_confidence
    for _ in range(2):
        hmm.update(np.array([0.70, 0.10, 0.10, 0.10]), switch_confidence=0.05)
    switched = False
    for _ in range(2):
        sel_sw, chg_sw = hmm.update(np.array([0.10, 0.75, 0.08, 0.07]), switch_confidence=0.95)
        if chg_sw:
            assert sel_sw == 1
            switched = True
            break
    assert switched is True

    # (c) scripts/101 evaluate_controllers_regime runs all 6 strategies + zero_all_check cleanly
    win_feats, y_all, subjects, trial_ids = t100._make_synthetic_win_feats(
        n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4
    )
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.save(V3RichLatentUnifiedNet().state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.25}}}), encoding="utf-8")

    idx = np.arange(len(y_all), dtype=np.int64)
    res = s101.evaluate_controllers_regime(
        regime_name="loto",
        splits=[(0, "fold0", idx, idx, idx)],
        win_feats=win_feats,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
    )
    expected_strats = [
        "v3_argmax",
        "v3_hysteresis",
        "v3_causal_hmm",
        "v3_transition_hmm",
        "v3_ctrl_eeg2s",
        "v3_ctrl_multimodal",
    ]
    assert list(res["strategies"].keys()) == expected_strats
    zchk = res["zero_all_check"]
    assert set(zchk.keys()) == {"max_spread", "trans_hmm_acc", "ctrl_mm_acc", "ctrl_mm_fa_hr"}
    assert zchk["max_spread"] < 1e-6
    assert zchk["ctrl_mm_fa_hr"] == 0.0
    assert 0.0 <= zchk["trans_hmm_acc"] <= 1.0
    # Synthetic y_te[:4] sorted by (subject, trial_id) is [0, 0, 1, 1], and ctrl_mm holds candidate 0
    assert zchk["ctrl_mm_acc"] == pytest.approx(0.5, abs=1e-6)


def test_quiet_anchor_presets_and_pareto_sweep(tmp_path: Path) -> None:
    cfg = AttentionControllerConfig.preset("low_fa")
    assert cfg.min_confirm_hops == 6
    assert cfg.dwell_hops == 8
    ctrl = CausalAttentionController(cfg)

    # Hop 1 picks argmax (0); hops 2..3 quietly accumulate without flipping; hop 4 settles once onto 1
    assert ctrl.update(np.array([0.40, 0.35, 0.15, 0.10]), switch_confidence=0.1)["change"] is False
    r2 = ctrl.update(np.array([0.20, 0.60, 0.10, 0.10]), switch_confidence=0.9)
    assert r2["change"] is False and r2["selected"] == 0
    r3 = ctrl.update(np.array([0.15, 0.65, 0.10, 0.10]), switch_confidence=0.9)
    assert r3["change"] is False and r3["selected"] == 0
    r4 = ctrl.update(np.array([0.15, 0.70, 0.10, 0.05]), switch_confidence=0.9)
    assert r4["change"] is True and r4["selected"] == 1

    # End-to-end validation-selected Pareto sweep
    win_feats, y_all, subjects, trial_ids = t100._make_synthetic_win_feats(
        n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4
    )
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.save(V3RichLatentUnifiedNet().state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.25}}}), encoding="utf-8")

    idx = np.arange(len(y_all), dtype=np.int64)
    res = s102.evaluate_pareto_regime(
        regime_name="loto",
        splits=[(0, "fold0", idx, idx, idx)],
        win_feats=win_feats,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
    )
    for k in ("v3_argmax", "preset_low_fa", "val_low_fa_ctrl", "val_balanced_ctrl", "val_low_fa_hmm", "val_balanced_hmm"):
        assert k in res["strategies"]
        assert "post_anchor_fa_per_hour" in res["strategies"][k]
    assert res["zero_all_check"]["max_spread"] < 1e-6
    assert res["zero_all_check"]["ctrl_mm_fa_hr"] == 0.0


def test_exp04c_metric_fixes_and_controlled_ablation(tmp_path: Path) -> None:
    # (1) 1-hop match at the very last hop must be a MISS (strict >=2 consecutive hops)
    st_osc = np.array([[0, 1, 0, 1, 0, 1, 0, 0, 1, 1]], dtype=np.int64)
    st_y = np.array([0], dtype=np.int64)
    sw_last_only = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.int64)
    sw_y = np.array([1], dtype=np.int64)
    h_sw = np.array([5], dtype=np.int64)
    m = compute_event_switch_metrics(st_osc, st_y, sw_last_only, sw_y, h_sw, hop_sec=0.5)
    assert m["miss_rate"] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(m["p50_latency_sec"])
    # Oscillation [0,1,0,1,0,1] creates 6 undebounced flips total, plus trailing [0,0,1,1] = 1 debounced event
    assert m["undebounced_flips_per_hour"] > m["debounced_events_per_hour"]
    assert m["debounced_events_per_hour"] == pytest.approx(720.0, abs=1e-6)  # 1 event in 5 sec = 720/hr

    # (2) Identical gain simulator across constant vs alternating predictions
    g_const = simulate_gain_trajectory(np.zeros((2, 20), dtype=np.int64), k_cand=4)
    g_alt = simulate_gain_trajectory(np.tile(np.array([[0, 1]], dtype=np.int64), (2, 10)), k_cand=4)
    assert g_alt["mean_max_channel_gain_step_db_per_hop"] > g_const["mean_max_channel_gain_step_db_per_hop"]

    # (3) End-to-end EXP-04c controlled ablation
    win_feats, y_all, subjects, trial_ids = t100._make_synthetic_win_feats(
        n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4
    )
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.save(V3RichLatentUnifiedNet().state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.25}}}), encoding="utf-8")

    idx = np.arange(len(y_all), dtype=np.int64)
    res = s103.evaluate_exp04c_regime(
        regime_name="loto",
        splits=[(0, "fold0", idx, idx, idx)],
        win_feats=win_feats,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
    )
    expected_rules = [
        "v3_argmax",
        "shared_argmax",
        "shared_hysteresis",
        "shared_sticky_hmm",
        "shared_transition_hmm",
        "shared_ctrl_4state",
    ]
    assert list(res["strategies"].keys()) == expected_rules
    for rname in expected_rules:
        st_m = res["strategies"][rname]
        assert "debounced_events_per_hour" in st_m
        assert "mean_max_channel_gain_step_db_per_hop" in st_m
        assert "steady_30s_ci95_lo" in st_m
        assert "sw_2_5s_per_trans_mean" in st_m
    assert res["zero_all_check"]["max_spread"] < 1e-6
    assert res["zero_all_check"]["ctrl_mm_fa_hr"] == 0.0
