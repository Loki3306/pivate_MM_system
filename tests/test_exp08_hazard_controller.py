from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch

from src.deployment.attention_controller import (
    ProductControllerConfig,
    ProductTriggerVerifyController,
    calibrate_trigger_verify_pareto,
)
from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

s111 = importlib.import_module("scripts.111_exp08_hazard_calibrated_controller")


def test_ten_hazard_suspect_entry_and_zero_all() -> None:
    ctrl = ProductTriggerVerifyController(
        k_cand=4,
        config=ProductControllerConfig(enable_ten_suspect=True, ten_hazard_thresh=0.45, dwell_hops=2, anchor_hops=2),
    )
    p0 = np.array([0.75, 0.10, 0.10, 0.05], dtype=np.float32)
    for _ in range(3):
        ctrl.update(p0, eeg_probs=p0, sqi=0.9, ten_dest=p0, ten_hazard=0.05)

    # Pure TEN hazard WITHOUT destination evidence should not flip immediately
    p_dest1 = np.array([0.10, 0.70, 0.10, 0.10], dtype=np.float32)
    res_s = ctrl.update(p0, eeg_probs=p_dest1, sqi=0.9, ten_dest=p_dest1, ten_hazard=0.80)
    assert res_s["state"] in ("SUSPECTED", "IN_PROGRESS", "CONFIRMED")
    assert res_s["suspect"] == 1

    # Zero-all neutrality
    ctrl.reset()
    uni = np.full(4, 0.25, dtype=np.float32)
    for _ in range(12):
        r = ctrl.update(uni, eeg_probs=uni, sqi=0.0, ten_dest=uni, ten_hazard=0.0)
        assert r["change"] is False


def test_calibrate_trigger_verify_pareto_returns_frontier() -> None:
    rng = np.random.default_rng(7)
    n_b, n_t, k_c = 8, 60, 4
    y_st = np.arange(n_b) % k_c
    h_sw = np.full(n_b, 24, dtype=np.int64)
    p_st = np.full((n_b, n_t, k_c), 0.05, dtype=np.float32)
    p_sw = np.full((n_b, n_t, k_c), 0.05, dtype=np.float32)
    hz_sw = np.zeros((n_b, n_t), dtype=np.float32)
    for i in range(n_b):
        p_st[i, :, y_st[i]] = 0.85
        pre = (y_st[i] + 1) % k_c
        p_sw[i, :24, pre] = 0.85
        p_sw[i, 24:, y_st[i]] = 0.85
        hz_sw[i, 24:28] = 0.85

    def _pack(p_arr, hz_arr):
        return {
            "p_steady": p_arr,
            "eeg_probs": p_arr,
            "sqi_hop": np.full((n_b, n_t), 0.9, dtype=np.float32),
            "gaze_scores": np.zeros((n_b, n_t, k_c), dtype=np.float32),
            "gaze_conf": np.zeros((n_b, n_t), dtype=np.float32),
            "imu_turn": np.zeros((n_b, n_t, k_c), dtype=np.float32),
            "vad": np.full((n_b, n_t, k_c), 0.8, dtype=np.float32),
            "ear_eog": np.zeros((n_b, n_t, k_c), dtype=np.float32),
            "ten_dest": p_arr,
            "ten_hazard": hz_arr,
        }

    cfg, rec, frontier = calibrate_trigger_verify_pareto(
        _pack(p_st, np.zeros((n_b, n_t), dtype=np.float32)),
        _pack(p_sw, hz_sw),
        y_st, y_st, h_sw,
    )
    assert isinstance(cfg, ProductControllerConfig)
    assert len(frontier) > 5
    assert rec["steady_acc_30s"] >= 0.85


def test_scripts_111_exp08_end_to_end_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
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
    res = s111.run_exp08_regime(
        regime_name="loso", splits=splits, eeg_win=eeg_win, aud_win=aud_win,
        g_unit_win=g_unit, g_val_win=g_val, ry_win=ry, ig_yaw_win=ig, iv_win=iv,
        win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
        ckpt_dir=ckpt_dir, seeds=[42], devices=["cpu"], dp_epochs=1, eeg_epochs=1, ten_epochs=2, max_folds=1,
    )
    assert res["zero_all_max"] < 1e-5
    for arm in ("armA_exp07_d", "armB_d_hazard_flush", "armC_d_cal_trigger", "armD_d_hazard_cal_trigger", "stress_emg_armD", "stress_gaze_dropout_armD"):
        assert arm in res["arms"]
