"""Tests for EXP-06A-I switching upgrades: alpha-change dB, 3-phase+CRF, whitening parity, seq LLR."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch

from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    simulate_asymmetric_gain_trajectory,
)
from src.deployment.subject_calibration import causal_whiten_batch_64hz
from src.models.transition_evidence_net import (
    TEN_V2_FEATURE_DIM,
    TransitionEvidenceNet,
    build_ten_features_v2,
    build_three_phase_dest_targets,
    compute_prefix_causal_alpha_change_db,
    compute_ten_crf_nll,
    compute_ten_loss_v2,
    stitch_continuous_30s_trials,
)
from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

s105 = importlib.import_module("scripts.105_exp06_switching_ablation")


def test_prefix_causal_alpha_change_db_causality_and_math() -> None:
    rng = np.random.default_rng(7)
    eeg = rng.normal(0.0, 1.0, size=(3, 1920, 6)).astype(np.float32)
    eeg_pert = eeg.copy()
    eeg_pert[:, 960:, :] += rng.normal(0.0, 8.0, size=(3, 960, 6)).astype(np.float32)

    a0 = compute_prefix_causal_alpha_change_db(eeg, hop_samples=32, tau_sec=5.0)
    a1 = compute_prefix_causal_alpha_change_db(eeg_pert, hop_samples=32, tau_sec=5.0)
    assert a0.shape == (3, 60)
    # t <= 960 corresponds to hops 0..29 -> must be 0.00e+00 identical
    assert float(np.max(np.abs(a0[:, :30] - a1[:, :30]))) == 0.0
    # Hop 0 compares against its own initialized baseline -> exact 0.0 dB
    assert np.allclose(a0[:, 0], 0.0, atol=1e-6)

    # Zero EEG -> exact 0.0
    a_zero = compute_prefix_causal_alpha_change_db(np.zeros((2, 1920, 6), dtype=np.float32), hop_samples=32)
    assert float(np.max(np.abs(a_zero))) == 0.0


def test_whitening_30s_training_inference_parity() -> None:
    rng = np.random.default_rng(23)
    n_trials = 4
    n_win = n_trials * 5
    eeg_30s_true = rng.normal(0.0, 1.0, size=(n_trials, 1920, 6)).astype(np.float32)
    slices = [eeg_30s_true[:, s0 : s0 + 640, :] for s0 in (0, 320, 640, 960, 1280)]
    eeg_win = np.stack(slices, axis=1).reshape(n_win, 640, 6).astype(np.float32)
    subjects = np.ones(n_win, dtype=np.int64)
    trial_ids = np.repeat(np.arange(n_trials), 5).astype(np.int64)
    idx = np.arange(n_win, dtype=np.int64)

    e30_wh, e10_wh = s105._whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, idx)
    e30_ref = causal_whiten_batch_64hz(eeg_30s_true)
    assert float(np.max(np.abs(e30_wh - e30_ref))) == 0.0
    # Every 10s training window must match the exact corresponding slice of the 30s whitened stream
    assert float(np.max(np.abs(e10_wh.reshape(n_trials, 5, 640, 6)[:, 2] - e30_ref[:, 640:1280, :]))) == 0.0


def test_ten_v2_3phase_crf_and_equivariance() -> None:
    rng = np.random.default_rng(11)
    bsz, t_hops, k_cand = 4, 60, 4
    p_v3 = np.full((bsz, t_hops, k_cand), 0.25, dtype=np.float32)
    eeg_mh = rng.normal(0.0, 0.5, size=(bsz, t_hops, k_cand, 5)).astype(np.float32)
    gu = rng.normal(0.0, 1.0, size=(bsz, 1920, 3)).astype(np.float32)
    gv = np.ones((bsz, 1920), dtype=bool)
    ry = np.zeros((bsz, 1920), dtype=np.float32)
    ig = np.zeros((bsz, 1920), dtype=np.float32)
    iv = np.ones((bsz, 1920), dtype=bool)
    eeg = rng.normal(0.0, 1.0, size=(bsz, 1920, 6)).astype(np.float32)

    feat17 = build_ten_features_v2(p_v3, eeg_mh, gu, gv, ry, ig, iv, eeg_btc=eeg, include_alpha=True, include_kl=False)
    assert feat17.shape == (bsz, t_hops, k_cand, 17)
    feat18 = build_ten_features_v2(p_v3, eeg_mh, gu, gv, ry, ig, iv, eeg_btc=eeg, include_alpha=True, include_kl=True)
    assert feat18.shape == (bsz, t_hops, k_cand, TEN_V2_FEATURE_DIM)

    y_pre = np.array([0, 1, 2, 3], dtype=np.int64)
    y_post = np.array([2, 3, 0, 1], dtype=np.int64)
    h_sw = np.array([20, 25, 30, 35], dtype=np.int64)
    soft = build_three_phase_dest_targets(y_pre, y_post, h_sw, n_hops=t_hops, k_cand=k_cand, overlap_hops=6)
    assert np.allclose(soft.sum(axis=-1), 1.0, atol=1e-6)

    net = TransitionEvidenceNet(in_dim=TEN_V2_FEATURE_DIM)
    out = net(torch.from_numpy(feat18))
    yh = torch.zeros((bsz, t_hops), dtype=torch.float32)
    for i, h0 in enumerate(h_sw):
        yh[i, h0 : h0 + 6] = 1.0
    crf_nll = compute_ten_crf_nll(out["hazard_logit"], yh, net.crf_trans)
    assert float(crf_nll.item()) >= 0.0
    loss = compute_ten_loss_v2(out, torch.from_numpy(soft), yh, net.crf_trans, use_crf=True)
    loss.backward()
    assert net.crf_trans.grad is not None and float(net.crf_trans.grad.abs().sum().item()) > 0.0

    net.eval()
    with torch.no_grad():
        z_out = net(torch.zeros((2, t_hops, k_cand, TEN_V2_FEATURE_DIM)))
        assert float((z_out["dest_probs"] - 0.25).abs().max().item()) < 1e-6


def test_seq_llr_only_controller_and_asymmetric_gain() -> None:
    # seq_only=True must NOT bypass via hazard/post margin until llr_thresh is crossed
    ctrl = DestinationAwareHMMController(k_cand=4, use_seq_llr=True, seq_only=True, llr_thresh=2.0, min_hold_hops=2, anchor_hops=2)
    p_a = np.array([0.8, 0.1, 0.05, 0.05])
    q_a = np.array([0.7, 0.1, 0.1, 0.1])
    for _ in range(5):
        ctrl.update(p_a, 0.05, q_a)
    assert ctrl.current_candidate == 0

    p_b = np.array([0.1, 0.1, 0.7, 0.1])
    q_b = np.array([0.05, 0.05, 0.85, 0.05])
    states, sel, susp = [], [], []
    for _ in range(6):
        r = ctrl.update(p_b, 0.45, q_b)
        states.append(r["state"])
        sel.append(r["selected"])
        susp.append(r["suspect"])
    assert sel[-1] == 2

    g = simulate_asymmetric_gain_trajectory(
        np.array([sel]), np.array([states], dtype=object), np.array([susp]),
        y_post=np.array([2]), h_switch=np.array([0]), k_cand=4,
    )
    assert np.isfinite(g["new_target_gain_release_p50_sec"]) and g["release_miss_rate"] == 0.0


def test_scripts_105_exp06_end_to_end_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_trials = 16
    n_win = n_trials * 5
    eeg_win = rng.normal(0.0, 1.0, size=(n_win, 640, 6)).astype(np.float32)
    aud_win = rng.uniform(0.0, 1.0, size=(n_win, 640, 4, 8)).astype(np.float32)
    ea640 = rng.normal(0.0, 0.5, size=(n_win, 4)).astype(np.float32)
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
    m = V3RichLatentUnifiedNet()
    torch.save(m.state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.0}}}), encoding="utf-8")

    splits = [(0, "f0", np.arange(0, 40), np.arange(40, 60), np.arange(60, 80))]
    res = s105.run_exp06_regime(
        regime_name="loto", splits=splits, eeg_win=eeg_win, aud_win=aud_win, ea640_win=ea640,
        g_unit_win=g_unit, g_val_win=g_val, ry_win=ry, ig_yaw_win=ig, iv_win=iv,
        win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
        ckpt_dir=ckpt_dir, seeds=[42], devices=["cpu"], eeg_epochs=1, ten_epochs=2,
    )
    assert res["zero_all_max_spread"] < 1e-5
    assert len(res["arms"]) == 9
    for av in res["arms"].values():
        for k in ("steady_acc_30s", "debounced_events_per_hour", "miss_rate", "p50_latency_sec", "expected_switch_duration_sec", "new_target_gain_release_p50_sec"):
            assert k in av
