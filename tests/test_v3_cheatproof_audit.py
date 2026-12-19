"""Unit tests for `scripts/100_v3_cheatproof_ablation_audit.py`."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.v3_unified_multimodal import (
    V3_EEG_FEAT_INDICES,
    V3_GAZE_FEAT_INDICES,
    V3_HOP_FEATURE_DIM,
    V3_IMU_FEAT_INDICES,
    V3RichLatentUnifiedNet,
)

s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")


def _make_synthetic_win_feats(n_trials: int = 8, windows_per_trial: int = 5, hops_per_win: int = 20, n_cand: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    n_win = n_trials * windows_per_trial
    win_feats = rng.normal(0.0, 0.3, size=(n_win, hops_per_win, n_cand, V3_HOP_FEATURE_DIM)).astype(np.float32)
    y_all = np.repeat(np.arange(n_trials, dtype=np.int64) % n_cand, windows_per_trial)
    subjects = np.repeat((np.arange(n_trials, dtype=np.int64) % 4) + 1, windows_per_trial)
    trial_ids = np.repeat(np.arange(n_trials, dtype=np.int64), windows_per_trial)

    # Plant a clean signal on the true candidate
    for w in range(n_win):
        yt = int(y_all[w])
        win_feats[w, :, yt, 2] += 1.2  # s_ea_10s
        win_feats[w, :, yt, 24] += 1.0  # s_gaze_cue
        win_feats[w, :, :, 16] = 1.0  # gaze_conf
        win_feats[w, :, :, 18] = 1.0  # imu_conf
    return win_feats, y_all, subjects, trial_ids


def test_ablation_transforms_and_zero_all_uniform_logits() -> None:
    torch.manual_seed(42)
    model = V3RichLatentUnifiedNet()
    model.eval()

    x = torch.randn(8, 60, 4, V3_HOP_FEATURE_DIM)
    x_zero = s100.apply_ablation_transform(x, "zero_all")
    assert torch.all(x_zero == 0.0)

    with torch.no_grad():
        out = model.forward_sequence(x_zero)
    logits = out["logits"]
    # Candidate-equivariant model on identical zero inputs MUST give identical logits across K=4
    spread = (logits - logits.mean(dim=-1, keepdim=True)).abs().max().item()
    assert spread < 1e-6, f"Expected zero candidate bias on zero_all, got spread={spread}"

    x_no_eeg = s100.apply_ablation_transform(x, "zero_eeg")
    assert torch.all(x_no_eeg[:, :, :, V3_EEG_FEAT_INDICES] == 0.0)
    assert not torch.all(x_no_eeg[:, :, :, V3_GAZE_FEAT_INDICES] == 0.0)

    x_eeg_only = s100.apply_ablation_transform(x, "eeg_only")
    assert torch.all(x_eeg_only[:, :, :, s100.ALL_NON_EEG_INDICES] == 0.0)
    assert not torch.all(x_eeg_only[:, :, :, V3_EEG_FEAT_INDICES] == 0.0)

    x_gaze_only = s100.apply_ablation_transform(x, "gaze_only")
    assert torch.all(x_gaze_only[:, :, :, s100.ALL_NON_GAZE_INDICES] == 0.0)
    assert not torch.all(x_gaze_only[:, :, :, V3_GAZE_FEAT_INDICES] == 0.0)

    x_no_imu = s100.apply_ablation_transform(x, "zero_imu")
    assert torch.all(x_no_imu[:, :, :, V3_IMU_FEAT_INDICES] == 0.0)


def test_strict_causality_and_permutation_invariance() -> None:
    torch.manual_seed(7)
    model = V3RichLatentUnifiedNet()
    model.eval()
    x = torch.randn(4, 60, 4, V3_HOP_FEATURE_DIM)
    inv = s100.check_strict_causality_and_permutation([model], x)
    assert inv["causality_pass"] is True, inv
    assert inv["perm_pass"] is True, inv


def test_raw_splice_has_no_synthetic_turn_injection() -> None:
    torch.manual_seed(9)
    x_a = torch.randn(4, 60, 4, V3_HOP_FEATURE_DIM)
    x_b = torch.randn(4, 60, 4, V3_HOP_FEATURE_DIM)
    y_a = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    y_b = torch.tensor([1, 2, 3, 0], dtype=torch.long)
    h_sw = torch.tensor([20, 25, 30, 35], dtype=torch.long)

    x_raw, y_hops = s100.make_raw_spliced_trajectories_no_synth(x_a, y_a, x_b, y_b, h_sw)
    # After h_sw, raw IMU channels (e.g. idx 19, 25) MUST equal x_b verbatim (no synthetic cosine turn)
    for i in range(4):
        h0 = int(h_sw[i].item())
        assert torch.allclose(x_raw[i, h0:, :, 19], x_b[i, h0:, :, 19])
        assert torch.allclose(x_raw[i, h0:, :, 25], x_b[i, h0:, :, 25])
        assert torch.all(y_hops[i, :h0] == y_a[i])
        assert torch.all(y_hops[i, h0:] == y_b[i])


def test_evaluate_regime_audit_end_to_end(tmp_path: Path) -> None:
    win_feats, y_all, subjects, trial_ids = _make_synthetic_win_feats(n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = V3RichLatentUnifiedNet()
    torch.save(model.state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")

    te_idx = np.arange(len(y_all), dtype=np.int64)
    splits = [(0, "fold0", te_idx, te_idx, te_idx)]
    res = s100.evaluate_regime_audit(
        regime_name="loto",
        splits=splits,
        win_feats=win_feats,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
        modes=s100.DEFAULT_MODES,
    )
    assert res["invariance"]["causality_pass"] is True
    assert res["invariance"]["perm_pass"] is True
    for m in s100.DEFAULT_MODES:
        assert m in res["modes"]
        assert 0.0 <= res["modes"][m]["acc_4way_hop"] <= 1.0
        assert 0.0 <= res["modes"][m]["switch_5_0s_post_4way"] <= 1.0
        assert 0.0 <= res["modes"][m]["switch_10_0s_post_4way"] <= 1.0
    # zero_all and bocpd_zero_all on balanced K=4 with argmax tie-breaking hit 0.25 4-way
    assert abs(res["modes"]["zero_all"]["acc_4way_hop"] - 0.25) < 1e-6
    assert abs(res["modes"]["zero_all"]["acc_2way_hop"] - 0.50) < 0.02
    assert abs(res["modes"]["bocpd_zero_all"]["acc_4way_hop"] - 0.25) < 1e-6
