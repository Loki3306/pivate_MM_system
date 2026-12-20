"""Tests for EXP-07 Product Decision Fusion (`V3 + TEN + DualPath + TriggerVerify`)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch

from src.deployment.attention_controller import (
    CalibratedLogLinearFusion,
    ProductTriggerVerifyController,
)
from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

s110 = importlib.import_module("scripts.110_exp07_product_decision_fusion")


def test_calibrated_log_linear_fusion_neutrality_and_equivariance() -> None:
    rng = np.random.default_rng(13)
    y = rng.integers(0, 4, size=(20,))
    p1 = np.full((20, 10, 4), 0.1, dtype=np.float32)
    p2 = np.full((20, 10, 4), 0.1, dtype=np.float32)
    for i in range(20):
        p1[i, :, y[i]] = 0.7
        p2[i, :, y[i]] = 0.7
    fuse = CalibratedLogLinearFusion(2).fit([p1, p2], y)
    assert np.isclose(np.sum(fuse.weights), 1.0, atol=1e-6)

    # Zero-input uniformity -> exact 0.25
    u = np.full((2, 10, 4), 0.25, dtype=np.float32)
    z_out = fuse.predict([u, u])
    assert float(np.max(np.abs(z_out - 0.25))) < 1e-6

    # Candidate permutation equivariance
    perm = [2, 3, 0, 1]
    out_orig = fuse.predict([p1, p2])
    out_perm = fuse.predict([p1[:, :, perm], p2[:, :, perm]])
    assert float(np.max(np.abs(out_perm - out_orig[:, :, perm]))) < 1e-6


def test_product_trigger_verify_with_ten_evidence() -> None:
    ctrl = ProductTriggerVerifyController(k_cand=4)
    p_a = np.array([0.8, 0.1, 0.05, 0.05])
    q_a = np.array([0.75, 0.1, 0.1, 0.05])
    for _ in range(5):
        ctrl.update(p_a, eeg_probs=p_a, sqi=0.9, ten_dest=q_a, ten_hazard=0.05)
    assert ctrl.current_candidate == 0

    # Zero-all neutrality
    ctrl_z = ProductTriggerVerifyController(k_cand=4)
    u = np.full(4, 0.25)
    for _ in range(8):
        r = ctrl_z.update(u, eeg_probs=u, sqi=0.0, ten_dest=u, ten_hazard=0.0)
        assert not r["change"]


def test_scripts_110_exp07_end_to_end_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(29)
    n_trials = 16
    n_win = n_trials * 5
    eeg_win = rng.normal(0.0, 1.0, size=(n_win, 640, 6)).astype(np.float32)
    aud_win = rng.uniform(0.0, 1.0, size=(n_win, 640, 4, 8)).astype(np.float32)
    y_all = np.repeat(np.arange(n_trials) % 4, 5).astype(np.int64)
    subjects = np.repeat(np.arange(4) + 1, 20).astype(np.int64)
    trial_ids = np.repeat(np.arange(n_trials), 5).astype(np.int64)

    g_unit = np.zeros((n_win, 640, 3), dtype=np.float32)
    g_unit[:, :, 2] = 1.0
    g_val = np.ones((n_win, 640), dtype=bool)
    ry = np.zeros((n_win, 640), dtype=np.float32)
    ig = np.zeros((n_win, 640), dtype=np.float32)
    iv = np.ones((n_win, 640), dtype=bool)
    win_feats_v3 = rng.normal(0.0, 0.4, size=(n_win, 20, 4, 26)).astype(np.float32)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.save(V3RichLatentUnifiedNet().state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.0}}}), encoding="utf-8")

    splits = [(0, "f0", np.arange(0, 40), np.arange(40, 60), np.arange(60, 80))]
    res = s110.run_exp07_regime(
        regime_name="loso", splits=splits, eeg_win=eeg_win, aud_win=aud_win,
        g_unit_win=g_unit, g_val_win=g_val, ry_win=ry, ig_yaw_win=ig, iv_win=iv,
        win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
        ckpt_dir=ckpt_dir, seeds=[42], devices=["cpu"], dp_epochs=1, eeg_epochs=1, ten_epochs=2, max_folds=1,
    )
    assert res["zero_all_max_spread"] < 1e-5
    assert len(res["arms"]) == 5
    for av in res["arms"].values():
        for k in ("steady_acc_30s", "min_subject_acc", "debounced_events_per_hour", "miss_rate", "p50_latency_sec", "mean_update_ms_per_hop"):
            assert k in av
