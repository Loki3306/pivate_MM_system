"""Tests for EXP-07 (V3.5): causal normalization, modality-reliability gate, and 5-scale distilled EEG."""

from __future__ import annotations

import importlib

import numpy as np
import torch

from src.models.v3_unified_multimodal import (
    V3RichLatentUnifiedNet,
    causal_standardize_v3_trajectories,
)

s106 = importlib.import_module("scripts.106_v3_5_model_ablation")


def test_causal_standardize_v3_trajectories_causality_and_equivariance() -> None:
    rng = np.random.default_rng(31)
    x = rng.normal(2.0, 3.0, size=(3, 60, 4, 31)).astype(np.float32)
    x_pert = x.copy()
    x_pert[:, 30:, :, :] += 10.0

    z0 = causal_standardize_v3_trajectories(x)
    z1 = causal_standardize_v3_trajectories(x_pert)
    assert float(np.max(np.abs(z0[:, :30] - z1[:, :30]))) == 0.0

    # Zero-input -> exact 0.0
    z_zero = causal_standardize_v3_trajectories(np.zeros((2, 60, 4, 31), dtype=np.float32))
    assert float(np.max(np.abs(z_zero))) == 0.0

    # Candidate permutation equivariance
    perm = [2, 0, 3, 1]
    z_p = causal_standardize_v3_trajectories(x[:, :, perm, :])
    assert float(np.max(np.abs(z_p - z0[:, :, perm, :]))) < 1e-6


def test_v3_modality_gate_equivariance_streaming_and_zero_neutrality() -> None:
    torch.manual_seed(5)
    net = V3RichLatentUnifiedNet(in_dim=31, use_modality_gate=True)
    net.eval()

    x = torch.randn(2, 12, 4, 31)
    with torch.no_grad():
        out_seq = net.forward_sequence(x)
        perm = torch.tensor([3, 1, 0, 2])
        out_perm = net.forward_sequence(x[:, :, perm, :])
        assert float((out_perm["probs"] - out_seq["probs"][:, :, perm]).abs().max().item()) < 1e-5

        # Online step() equivalence
        h = None
        step_probs = []
        for t in range(12):
            o_t, h = net.step(x[:, t], h)
            step_probs.append(o_t["probs"])
        step_cat = torch.stack(step_probs, dim=1)
        assert float((step_cat - out_seq["probs"]).abs().max().item()) < 1e-5

        # Zero-input neutrality
        z_out = net.forward_sequence(torch.zeros((2, 12, 4, 31)))
        assert float((z_out["probs"] - 0.25).abs().max().item()) < 1e-6


def test_scripts_106_v3_5_end_to_end_smoke() -> None:
    rng = np.random.default_rng(43)
    n_trials = 16
    n_win = n_trials * 5
    eeg_win = rng.normal(0.0, 1.0, size=(n_win, 640, 6)).astype(np.float32)
    aud_win = rng.uniform(0.0, 1.0, size=(n_win, 640, 4, 8)).astype(np.float32)
    ea640 = rng.normal(0.0, 0.5, size=(n_win, 4)).astype(np.float32)
    win_feats_v3 = rng.normal(0.0, 0.4, size=(n_win, 20, 4, 26)).astype(np.float32)
    y_all = np.repeat(np.arange(n_trials) % 4, 5).astype(np.int64)
    subjects = np.repeat(np.arange(4) + 1, 20).astype(np.int64)
    trial_ids = np.repeat(np.arange(n_trials), 5).astype(np.int64)

    splits = [(0, "f0", np.arange(0, 40), np.arange(40, 60), np.arange(60, 80))]
    res = s106.run_v3_5_regime(
        regime_name="loso", splits=splits, eeg_win=eeg_win, aud_win=aud_win, ea640_win=ea640,
        win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
        seeds=[42], devices=["cpu"], v3_epochs=2, eeg_epochs=1, max_folds=1,
    )
    assert res["zero_all_max_spread"] < 1e-5
    assert len(res["arms"]) == 3
    for av in res["arms"].values():
        for k in ("hop_4w", "hop_2w", "acc_30s_4w", "acc_30s_2w", "ci95_lo", "ci95_hi"):
            assert k in av
