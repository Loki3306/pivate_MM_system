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
    compute_bounded_gain_update,
    compute_event_switch_metrics,
    compute_normalized_entropy,
)
from src.models.v3_unified_multimodal import V3_HOP_FEATURE_DIM, V3RichLatentUnifiedNet

s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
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

    # High uncertainty holds candidate 0 even if candidate 1 leads slightly
    r_unc = ctrl.update(np.array([0.24, 0.28, 0.24, 0.24]), switch_confidence=0.9, eeg_uncertainty=0.95)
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
    for strat in ("v3_argmax", "v3_hysteresis", "v3_causal_hmm", "v3_ctrl_eeg2s", "v3_ctrl_multimodal"):
        assert strat in res["strategies"]
        assert "false_switches_per_hour" in res["strategies"][strat]
        assert "expected_switch_duration_sec" in res["strategies"][strat]
