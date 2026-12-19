"""Unit tests for `src/models/transition_evidence_net.py`, `DestinationAwareHMMController`, and `scripts/104_exp05_transition_suite.py`."""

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

from src.deployment.attention_controller import DestinationAwareHMMController, TransitionState
from src.models.transition_evidence_net import (
    EEG_MULTISCALE_HORIZONS_64HZ,
    TEN_FEATURE_DIM,
    PrefixCausalMultiScaleEEGNet,
    TransitionEvidenceNet,
    build_ten_features,
    make_raw_64hz_spliced_trials,
    stitch_continuous_30s_trials,
)
from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

s104 = importlib.import_module("scripts.104_exp05_transition_suite")
t100 = importlib.import_module("tests.test_v3_cheatproof_audit")


def test_stitch_continuous_30s_trials_monotonic() -> None:
    # Build 5 overlapping 10s windows (640 samples each, 320-sample step) from a ramp 0..1919
    ramp = np.arange(1920, dtype=np.float32)[:, None]
    wins = np.stack([ramp[i * 320 : i * 320 + 640] for i in range(5)], axis=0)
    subj = np.ones(5, dtype=np.int64)
    tid = np.zeros(5, dtype=np.int64)
    stitched, s_out, t_out = stitch_continuous_30s_trials(wins, subj, tid, np.arange(5, dtype=np.int64))
    assert stitched.shape == (1, 1920, 1)
    assert np.allclose(stitched[0], ramp)
    assert int(s_out[0]) == 1 and int(t_out[0]) == 0


def test_prefix_causal_multiscale_eeg_strict_causality_and_zero_neutrality() -> None:
    torch.manual_seed(42)
    model = PrefixCausalMultiScaleEEGNet()
    model.eval()

    eeg = torch.randn(2, 1920, 6)
    aud = torch.rand(2, 4, 8, 1920) + 0.1

    # Corrupt all samples strictly after hop 29 (t > 30 * 32 = 960)
    eeg_pert = eeg.clone()
    aud_pert = aud.clone()
    eeg_pert[:, 960:, :] += torch.randn_like(eeg_pert[:, 960:, :]) * 10.0
    aud_pert[:, :, :, 960:] += 5.0

    with torch.no_grad():
        out_orig = model.forward_all_hops(eeg, aud, hop_samples=32, horizons_64hz=EEG_MULTISCALE_HORIZONS_64HZ)
        out_pert = model.forward_all_hops(eeg_pert, aud_pert, hop_samples=32, horizons_64hz=EEG_MULTISCALE_HORIZONS_64HZ)
        out_zero = model.forward_all_hops(torch.zeros_like(eeg), aud, hop_samples=32, horizons_64hz=EEG_MULTISCALE_HORIZONS_64HZ)

    assert out_orig.shape == (2, 60, 4, 5)
    # Hops 0..29 end at sample <= 960 -> exact 0.0 difference
    max_future_diff = float((out_orig[:, :30] - out_pert[:, :30]).abs().max().item())
    assert max_future_diff < 1e-6, f"Sample-level future leakage detected: {max_future_diff}"
    # EEG == 0 -> 0.0 neutrality
    assert float(out_zero.abs().max().item()) < 1e-6


def test_ten_permutation_equivariance_causality_and_5state_hmm() -> None:
    torch.manual_seed(7)
    ten = TransitionEvidenceNet()
    ten.eval()

    x = torch.randn(3, 60, 4, TEN_FEATURE_DIM)
    x_pert = x.clone()
    x_pert[:, 31:, :, :] = torch.randn_like(x_pert[:, 31:, :, :]) * 5.0

    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    x_perm = x[:, :, perm, :]

    with torch.no_grad():
        o1 = ten(x)
        o2 = ten(x_pert)
        op = ten(x_perm)
        oz = ten(torch.zeros_like(x))

    # Strict causality (t > 30 pert -> t <= 30 diff == 0)
    assert float((o1["dest_logits"][:, :31] - o2["dest_logits"][:, :31]).abs().max().item()) < 1e-5
    assert float((o1["hazard_logit"][:, :31] - o2["hazard_logit"][:, :31]).abs().max().item()) < 1e-5
    # Candidate-slot permutation equivariance & hazard invariance
    assert float((o1["dest_logits"] - op["dest_logits"][:, :, inv_perm]).abs().max().item()) < 1e-5
    assert float((o1["hazard_logit"] - op["hazard_logit"]).abs().max().item()) < 1e-5
    # zero_all -> uniform destination probs 0.25
    assert float((oz["dest_probs"] - 0.25).abs().max().item()) < 1e-6

    # DestinationAwareHMMController 5-state behavior & zero_all stability
    ctrl = DestinationAwareHMMController(k_cand=4, anchor_hops=4)
    for _ in range(5):
        r0 = ctrl.update(np.array([0.25, 0.25, 0.25, 0.25]), hazard_t=0.0, q_dest=np.array([0.25, 0.25, 0.25, 0.25]))
        assert r0["selected"] == 0 and r0["change"] is False

    ctrl.reset()
    for _ in range(5):
        ctrl.update(np.array([0.75, 0.10, 0.08, 0.07]), hazard_t=0.02, q_dest=np.array([0.70, 0.10, 0.10, 0.10]))
    # TEN fires high hazard toward speaker 2 while steady V3 still lags on speaker 0
    switched = False
    for _ in range(4):
        r = ctrl.update(np.array([0.50, 0.10, 0.30, 0.10]), hazard_t=0.85, q_dest=np.array([0.05, 0.05, 0.85, 0.05]))
        if r["change"]:
            assert r["selected"] == 2
            assert r["state"] == TransitionState.CONFIRMED.name
            switched = True
            break
    assert switched is True


def test_scripts_104_exp05_end_to_end_smoke(tmp_path: Path) -> None:
    win_feats_v3, y_all, subjects, trial_ids = t100._make_synthetic_win_feats(n_trials=8, windows_per_trial=5, hops_per_win=20, n_cand=4)
    n_win = len(y_all)
    rng = np.random.default_rng(11)
    eeg_win = rng.normal(0.0, 0.2, size=(n_win, 640, 6)).astype(np.float32)
    aud_win = rng.uniform(0.1, 1.0, size=(n_win, 640, 4, 8)).astype(np.float32)
    g_unit_win = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_win, 640, 1))
    g_val_win = np.ones((n_win, 640), dtype=bool)
    ry_win = np.zeros((n_win, 640), dtype=np.float32)
    ig_yaw_win = np.zeros((n_win, 640), dtype=np.float32)
    iv_win = np.ones((n_win, 640), dtype=bool)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.save(V3RichLatentUnifiedNet().state_dict(), ckpt_dir / "v3_unified_s42_fold0.pt")
    (ckpt_dir / "v3_calibration.json").write_text(json.dumps({"folds": {"0": {"mean_T": 1.0}}}), encoding="utf-8")

    idx = np.arange(n_win, dtype=np.int64)
    res = s104.run_exp05_regime(
        regime_name="loto",
        splits=[(0, "fold0", idx, idx, idx)],
        eeg_win=eeg_win,
        aud_win=aud_win,
        g_unit_win=g_unit_win,
        g_val_win=g_val_win,
        ry_win=ry_win,
        ig_yaw_win=ig_yaw_win,
        iv_win=iv_win,
        win_feats_v3=win_feats_v3,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        device=torch.device("cpu"),
        eeg_epochs=1,
        ten_epochs=2,
    )
    assert "eeg_0.5s" in res["exp05a_step_response"]
    assert "gaze_stationary_head" in res["exp05b_modality_ablation"]
    assert res["exp05c_ten_zero_all_spread"] < 1e-6
    assert "ten_dest_hmm_5state" in res["exp05d_controllers"]
