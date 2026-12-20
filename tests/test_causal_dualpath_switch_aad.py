"""Unit & anti-cheat invariant tests for CausalDualPathMultibandSwitchNet (HSTN + MAMR-DPNet)."""

from __future__ import annotations

import numpy as np
import torch

from src.models.causal_dualpath_switch_aad import (
    CausalDualPathMultibandSwitchNet,
    compute_dualpath_mtl_loss,
    compute_within_trial_switch_infonce,
    extract_causal_multiband_64hz,
)


def test_multiband_filter_and_dualpath_strict_causality() -> None:
    rng = np.random.default_rng(13)
    eeg_128 = rng.normal(0.0, 1.0, size=(2, 1280, 6)).astype(np.float32)  # 10s @ 128 Hz
    eeg_128_pert = eeg_128.copy()
    eeg_128_pert[:, 640:, :] += rng.normal(0.0, 8.0, size=(2, 640, 6)).astype(np.float32)

    mb0, env0 = extract_causal_multiband_64hz(eeg_128, fs_in=128.0, decim=2)
    mb1, env1 = extract_causal_multiband_64hz(eeg_128_pert, fs_in=128.0, decim=2)
    assert mb0.shape == (2, 640, 6, 4) and env0.shape == (2, 640, 6)
    # t < 640 @ 128 Hz == t < 320 @ 64 Hz must be bit-exact 0.00e+00
    assert float(np.max(np.abs(mb0[:, :320] - mb1[:, :320]))) == 0.0
    assert float(np.max(np.abs(env0[:, :320] - env1[:, :320]))) == 0.0

    # End-to-end model causality (hops 0..9 cover samples 0..320)
    torch.manual_seed(3)
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=6, n_bands=4, mode="dualpath")
    net.eval()
    aud0 = torch.rand(2, 2, 8, 640)
    aud1 = aud0.clone()
    aud1[:, :, :, 320:] += 5.0
    az = torch.tensor([-0.5 * np.pi, 0.5 * np.pi])

    with torch.no_grad():
        o0 = net(torch.from_numpy(env0), torch.from_numpy(mb0), aud0, az)
        o1 = net(torch.from_numpy(env1), torch.from_numpy(mb1), aud1, az)
    assert float((o0["aad_logits"][:, :10] - o1["aad_logits"][:, :10]).abs().max().item()) < 1e-6
    assert float((o0["hazard_logit"][:, :10] - o1["hazard_logit"][:, :10]).abs().max().item()) < 1e-6


def test_slot_permutation_equivariance_antisymmetry_and_zero_neutrality() -> None:
    torch.manual_seed(9)
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=6, n_bands=4, mode="dualpath")
    net.eval()

    # 1) 4-speaker candidate permutation equivariance
    env = torch.randn(2, 320, 6)
    mb = torch.randn(2, 320, 6, 4)
    aud = torch.rand(2, 4, 8, 320)
    az = torch.deg2rad(torch.tensor([-67.5, -22.5, 22.5, 67.5]))
    perm = torch.tensor([2, 0, 3, 1])

    with torch.no_grad():
        o0 = net(env, mb, aud, az)
        op = net(env, mb, aud[:, perm], az[perm])
        assert float((op["aad_logits"] - o0["aad_logits"][:, :, perm]).abs().max().item()) < 1e-5
        assert float((op["hazard_logit"] - o0["hazard_logit"]).abs().max().item()) < 1e-5

        # 2) Antisymmetric dipole: L == R -> s_lat == 0.0
        mb_sym = mb.clone()
        mb_sym[:, :, 3:, :] = mb_sym[:, :, :3, :]
        osym = net(env, mb_sym, aud, az)
        assert float(osym["s_lat"].abs().max().item()) < 1e-6

        # 3) Zero EEG -> exact uniform 1/K
        oz = net(torch.zeros_like(env), torch.zeros_like(mb), aud, az)
        assert float((oz["aad_probs"] - 0.25).abs().max().item()) < 1e-6


def test_within_trial_switch_infonce_and_mtl_loss_gradients() -> None:
    torch.manual_seed(17)
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=6, n_bands=4, mode="dualpath")
    env = torch.randn(2, 640, 6)
    mb = torch.randn(2, 640, 6, 4)
    aud = torch.rand(2, 2, 8, 640)
    az = torch.tensor([-0.5 * np.pi, 0.5 * np.pi])

    out = net(env, mb, aud, az)
    y_seq = torch.zeros((2, 20), dtype=torch.long)
    y_seq[:, 10:] = 1
    haz_seq = torch.zeros((2, 20), dtype=torch.float32)
    haz_seq[:, 9:13] = 1.0
    soft_seq = torch.zeros((2, 20, 2), dtype=torch.float32)
    soft_seq[:, :10, 0] = 1.0
    soft_seq[:, 10:, 1] = 1.0

    nce = compute_within_trial_switch_infonce(out["state_emb"], y_seq, haz_seq)
    assert float(nce.item()) > 0.0
    loss = compute_dualpath_mtl_loss(out, y_seq, soft_seq, haz_seq, net.crf_trans, lambda_nce=0.2)
    loss.backward()
    assert net.crf_trans.grad is not None and float(net.crf_trans.grad.abs().sum().item()) > 0.0
    assert net.lat_path.lat_head.weight.grad is not None
