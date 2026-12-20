"""Unit tests for Product-Centric Switching, Spatial Adapter, SQI, Hazard Flush & EarEOG."""

from __future__ import annotations

import numpy as np
import torch

from src.deployment.attention_controller import (
    ProductControllerConfig,
    ProductTriggerVerifyController,
    simulate_asymmetric_gain_trajectory,
)
from src.deployment.subject_calibration import (
    OnlineSpatialDipoleAdapter,
    run_causal_dipole_adaptation_session,
)
from src.models.causal_dualpath_switch_aad import (
    CausalDualPathMultibandSwitchNet,
    compute_causal_eeg_sqi,
    extract_ear_eog_saccade_cue,
)


def test_online_spatial_dipole_adapter_zero_causality_and_rls_convergence() -> None:
    rng = np.random.default_rng(42)
    d_dim = 8
    w_pop = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_true_user = np.array([0.0, 1.2, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    dc_offset = np.array([1.5, -0.8, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    n_tr, n_hops = 4, 40
    y_dir = rng.choice([-1.0, 1.0], size=(n_tr, n_hops))
    x_clean = rng.normal(0.0, 0.6, size=(n_tr, n_hops, d_dim))
    # Plant true user lateralization into dimensions 1 & 2 (orthogonal to w_pop) + DC bias
    x_clean[:, :, 1] = 0.8 * y_dir + 0.1 * rng.normal(size=(n_tr, n_hops))
    x_clean[:, :, 2] = 0.4 * y_dir + 0.1 * rng.normal(size=(n_tr, n_hops))
    d_lr = x_clean + dc_offset[None, None, :]

    az_cand = np.array([-0.5 * np.pi, 0.5 * np.pi], dtype=np.float32)
    az_tgt = np.where(y_dir > 0, 0.5 * np.pi, -0.5 * np.pi).astype(np.float32)
    # Provide sparse gaze-anchor weights on 40% of hops, plus verify zero-corruption on low SQI
    aw = (rng.random((n_tr, n_hops)) < 0.40).astype(np.float32)
    sqi = np.ones((n_tr, n_hops), dtype=np.float32)

    s_lat_uncal, _ = run_causal_dipole_adaptation_session(
        d_lr, az_cand, pop_weight=w_pop, sqi_nt=sqi, center_dipole=False, adapt_weights=False
    )
    s_lat_cal, _ = run_causal_dipole_adaptation_session(
        d_lr, az_cand, pop_weight=w_pop, sqi_nt=sqi,
        anchor_az_nt=az_tgt, anchor_weight_nt=aw,
        center_dipole=True, adapt_weights=True, prior_precision=2.0,
    )
    y_idx = (y_dir > 0).astype(np.int64)
    acc_uncal = float(np.mean(s_lat_uncal[-1].argmax(axis=-1) == y_idx[-1]))
    acc_cal = float(np.mean(s_lat_cal[-1].argmax(axis=-1) == y_idx[-1]))
    assert acc_cal > acc_uncal + 0.25 and acc_cal > 0.85

    # Exact zero neutrality
    ad = OnlineSpatialDipoleAdapter(d_dim=d_dim, pop_weight=w_pop)
    z = ad.step(np.zeros(d_dim), sin_az_target=1.0, anchor_weight=1.0, sqi=1.0)
    assert z["lat_scalar"] == 0.0 and z["updated_anchor"] is False

    # Strict prefix causality: perturbing trial 1 future leaves trial 0 and trial 1<=15 bit-exact
    d_pert = d_lr.copy()
    d_pert[1, 16:, :] += 50.0
    s_lat_pert, _ = run_causal_dipole_adaptation_session(
        d_pert, az_cand, pop_weight=w_pop, sqi_nt=sqi,
        anchor_az_nt=az_tgt, anchor_weight_nt=aw,
        center_dipole=True, adapt_weights=True, prior_precision=2.0,
    )
    assert np.max(np.abs(s_lat_pert[0] - s_lat_cal[0])) == 0.0
    assert np.max(np.abs(s_lat_pert[1, :16] - s_lat_cal[1, :16])) == 0.0


def test_sqi_emg_gate_hazard_flush_and_ear_eog_causality() -> None:
    torch.manual_seed(0)
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=6, n_bands=4, d_common=8, hidden_size=16, mode="dualpath")
    net.eval()

    e_env = torch.randn(2, 640, 6) * 0.5
    e_mb = torch.randn(2, 640, 6, 4) * 0.5
    # Inject strong 13-30 Hz EMG burst in hops 10..12
    e_mb[:, 320:384, :, 3] += 6.0
    sqi_s, sqi_h = compute_causal_eeg_sqi(e_env, e_mb, hop_samples=32)
    assert float(sqi_h[:, :9].mean()) > 0.70
    assert float(sqi_h[:, 10:12].mean()) < 0.30

    # Zero EEG neutrality on SQI, EarEOG, and full network
    sqi_z_s, sqi_z_h = compute_causal_eeg_sqi(torch.zeros_like(e_env), torch.zeros_like(e_mb))
    assert float(sqi_z_s.abs().max()) == 0.0 and float(sqi_z_h.abs().max()) == 0.0

    az = torch.tensor([-0.5 * np.pi, 0.5 * np.pi], dtype=torch.float32)
    aud = torch.randn(2, 2, 8, 640)
    haz_trig = torch.zeros(2, 20)
    haz_trig[:, 10] = 1.0

    with torch.no_grad():
        o_zero = net(torch.zeros_like(e_env), torch.zeros_like(e_mb), aud, az, use_sqi=True, hazard_trig=haz_trig, hazard_kappa=0.8)
        assert float((o_zero["aad_probs"] - 0.5).abs().max()) == 0.0
        assert float(o_zero["ear_eog_cue"].abs().max()) == 0.0

        o_clean = net(e_env, e_mb, aud, az, use_sqi=True, hazard_trig=haz_trig, hazard_kappa=0.8)
        e_env_p, e_mb_p, aud_p = e_env.clone(), e_mb.clone(), aud.clone()
        e_env_p[:, 320:] += 4.0
        e_mb_p[:, 320:] += 4.0
        aud_p[:, :, :, 320:] += 4.0
        o_pert = net(e_env_p, e_mb_p, aud_p, az, use_sqi=True, hazard_trig=haz_trig, hazard_kappa=0.8)
        # Strict prefix causality through hop 9 (t <= 320 samples)
        assert float((o_clean["aad_probs"][:, :10] - o_pert["aad_probs"][:, :10]).abs().max()) == 0.0
        assert float((o_clean["sqi_hop"][:, :10] - o_pert["sqi_hop"][:, :10]).abs().max()) == 0.0
        assert float((o_clean["ear_eog_cue"][:, :10] - o_pert["ear_eog_cue"][:, :10]).abs().max()) == 0.0

    # Verify EarEOG polarity matches Left vs Right azimuth sign
    eog_mb = torch.zeros(1, 128, 6, 4)
    eog_mb[:, 64:, 0, 0] = -1.0  # FC5 < FC6 => negative dipole
    eog_mb[:, 64:, 3, 0] = 1.0
    eog_res = extract_ear_eog_saccade_cue(eog_mb, az)
    assert float(eog_res["ear_eog_scores"][0, 2, 0]) > float(eog_res["ear_eog_scores"][0, 2, 1])


def test_product_trigger_verify_controller_behaviors() -> None:
    # 1. Zero / uniform deadzone never triggers switches
    c_zero = ProductTriggerVerifyController(k_cand=4)
    for _ in range(30):
        r = c_zero.update(np.full(4, 0.25), sqi=0.0, gaze_conf=0.0)
        assert r["selected"] == 0 and r["change"] is False and r["state"] == "UNCERTAIN"

    # 2. Fast kinematic trigger enters SUSPECTED immediately for -2.5 dB asymmetric release, then confirms
    c_sw = ProductTriggerVerifyController(k_cand=4)
    p0 = np.array([0.75, 0.10, 0.10, 0.05])
    g0 = np.array([0.90, 0.10, 0.0, 0.0])
    vad_all = np.ones(4)
    for _ in range(6):
        c_sw.update(p0, eeg_probs=p0, sqi=0.85, gaze_scores=g0, gaze_conf=0.95, vad=vad_all)

    p1 = np.array([0.15, 0.70, 0.10, 0.05])
    g1 = np.array([0.05, 0.92, 0.0, 0.0])
    imu1 = np.array([-0.1, 0.8, 0.0, 0.0])
    r_trig = c_sw.update(p0, eeg_probs=p1, sqi=0.85, gaze_scores=g1, gaze_conf=0.95, imu_turn_toward=imu1, vad=vad_all)
    assert r_trig["state"] == "SUSPECTED" and r_trig["suspect"] == 1 and r_trig["kinematic_hazard"] > 0.5

    confirmed = False
    for _ in range(6):
        rc = c_sw.update(p1, eeg_probs=p1, sqi=0.85, gaze_scores=g1, gaze_conf=0.95, imu_turn_toward=imu1, vad=vad_all)
        if rc["change"]:
            confirmed = True
            assert rc["selected"] == 1
            break
    assert confirmed is True

    # Verify asymmetric gain releases suspected target within <= 1.0s
    sel_arr = np.array([[0, 0, 0, 0, 0, 1, 1]], dtype=np.int64)
    st_arr = np.array([["STEADY", "STEADY", "SUSPECTED", "IN_PROGRESS", "IN_PROGRESS", "CONFIRMED", "STEADY"]], dtype=object)
    susp_arr = np.array([[0, 0, 1, 1, 1, 1, 1]], dtype=np.int64)
    g_m = simulate_asymmetric_gain_trajectory(sel_arr, st_arr, susp_arr, y_post=np.array([1]), h_switch=np.array([2]), k_cand=4)
    assert g_m["new_target_gain_release_p50_sec"] <= 1.0

    # 3a. Brief 1.0s glance (2 hops away, then gaze returns to speaker 0) -> immediate glance_dropped veto
    c_veto = ProductTriggerVerifyController(k_cand=4)
    for _ in range(6):
        c_veto.update(p0, eeg_probs=p0, sqi=0.90, gaze_scores=g0, gaze_conf=0.95, vad=vad_all)
    vetoed_seen = False
    for hi in range(5):
        g_cur = g1 if hi < 2 else g0
        rv = c_veto.update(p0, eeg_probs=p0, sqi=0.90, gaze_scores=g_cur, gaze_conf=0.95, vad=vad_all)
        assert rv["selected"] == 0 and rv["change"] is False
        if rv["vetoed"]:
            vetoed_seen = True
    assert vetoed_seen is True

    # 3b. Sustained covert disagreement (staring at g1 for 8 hops while clean EEG tracks p0) -> clean_eeg_veto
    c_cov = ProductTriggerVerifyController(k_cand=4)
    for _ in range(6):
        c_cov.update(p0, eeg_probs=p0, sqi=0.90, gaze_scores=g0, gaze_conf=0.95, vad=vad_all)
    cov_vetoed = False
    for _ in range(8):
        rv = c_cov.update(p0, eeg_probs=p0, sqi=0.90, gaze_scores=g1, gaze_conf=0.95, vad=vad_all)
        assert rv["selected"] == 0 and rv["change"] is False
        if rv["vetoed"]:
            cov_vetoed = True
    assert cov_vetoed is True

    # 4. Optical dropout -> EarEOG fallback triggers switch cleanly
    c_eog = ProductTriggerVerifyController(k_cand=4)
    for _ in range(6):
        c_eog.update(p0, eeg_probs=p0, sqi=0.85, gaze_scores=g0, gaze_conf=0.95, vad=vad_all)
    reog = c_eog.update(
        p0, eeg_probs=p1, sqi=0.85, gaze_scores=np.zeros(4), gaze_conf=0.0,
        imu_turn_toward=imu1, vad=vad_all, ear_eog_scores=np.array([-0.5, 0.9, 0.0, 0.0]),
    )
    assert reog["used_eog_fallback"] is True and reog["state"] == "SUSPECTED" and reog["suspect"] == 1

    # 5. VAD Competition Masking: noisy EEG + silent slot 2 never switches to slot 2
    c_vad = ProductTriggerVerifyController(k_cand=4, config=ProductControllerConfig())
    for _ in range(6):
        c_vad.update(p0, eeg_probs=p0, sqi=0.85, gaze_scores=g0, gaze_conf=0.95, vad=np.array([1.0, 0.8, 0.0, 0.0]))
    r_sil = c_vad.update(
        p0, eeg_probs=np.array([0.1, 0.1, 0.7, 0.1]), sqi=0.15,
        gaze_scores=np.array([0.0, 0.0, 0.9, 0.0]), gaze_conf=0.9,
        vad=np.array([1.0, 0.8, 0.0, 0.0]),
    )
    assert r_sil["selected"] == 0 and r_sil["change"] is False and r_sil["state"] != "SUSPECTED"


def test_probe_a_fast_smoke() -> None:
    import importlib
    s108 = importlib.import_module("scripts.108_aasd_spatial_switch_probe")
    rng = np.random.default_rng(123)
    n_tr, t_64, n_hops = 12, 640, 20
    y_seq = np.zeros((n_tr, n_hops), dtype=np.int64)
    y_seq[:, 10:] = 1
    haz_seq = np.zeros((n_tr, n_hops), dtype=np.float32)
    haz_seq[:, 10:13] = 1.0
    soft_seq = np.zeros((n_tr, n_hops, 2), dtype=np.float32)
    soft_seq[:, :10, 0] = 1.0
    soft_seq[:, 10:, 1] = 1.0
    mb = np.ones((n_tr, n_hops), dtype=bool)
    mb[:, 8:13] = False
    pack = {
        "ear_env": rng.normal(0.0, 1.0, size=(n_tr, t_64, 6)).astype(np.float32),
        "ear_mb": rng.normal(0.0, 1.0, size=(n_tr, t_64, 6, 4)).astype(np.float32),
        "aud": rng.normal(0.0, 1.0, size=(n_tr, 2, 8, t_64)).astype(np.float32),
        "y_seq": y_seq,
        "soft_seq": soft_seq,
        "haz_seq": haz_seq,
        "motor_blank": mb,
        "subjects": np.repeat(np.array([1, 2, 3, 4], dtype=np.int64), 3),
    }
    res = s108.run_aasd_spatial_probe(pack, eval_mode="loso", fast_gate=True, epochs=1, seed=7)
    for k in ("a0_dualpath_base", "a1_unsup_dlr_sqi", "a2_hazard_flush", "a3_self_rls_unsup", "a4_gaze_anchor_rls", "stress_emg_base", "stress_emg_sqi"):
        assert k in res["arms"]
    assert res["arms"]["a0_dualpath_base"]["zero_eeg_spread"] < 1e-6


def test_gru_hazard_damping_causality_and_neutrality() -> None:
    torch.manual_seed(11)
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=6, n_bands=4, d_common=8, hidden_size=16, mode="dualpath")
    net.eval()

    e_env = torch.randn(2, 640, 6) * 0.6
    e_mb = torch.randn(2, 640, 6, 4) * 0.6
    aud = torch.randn(2, 4, 8, 640)
    az = torch.deg2rad(torch.tensor([-67.5, -22.5, 22.5, 67.5], dtype=torch.float32))
    haz = torch.zeros(2, 20)
    haz[:, 10] = 1.0

    with torch.no_grad():
        o_zero = net(torch.zeros_like(e_env), torch.zeros_like(e_mb), aud, az, use_sqi=True, hazard_trig=haz, hazard_kappa=0.75, gru_damp=0.85)
        assert float((o_zero["aad_probs"] - 0.25).abs().max()) == 0.0

        o_clean = net(e_env, e_mb, aud, az, use_sqi=True, hazard_trig=haz, hazard_kappa=0.75, gru_damp=0.85)
        e_env_p, e_mb_p, aud_p = e_env.clone(), e_mb.clone(), aud.clone()
        e_env_p[:, 320:] += 3.0
        e_mb_p[:, 320:] += 3.0
        aud_p[:, :, :, 320:] += 3.0
        o_pert = net(e_env_p, e_mb_p, aud_p, az, use_sqi=True, hazard_trig=haz, hazard_kappa=0.75, gru_damp=0.85)
        assert float((o_clean["aad_probs"][:, :10] - o_pert["aad_probs"][:, :10]).abs().max()) == 0.0
        assert float((o_clean["aad_probs"][:, 10:] - o_pert["aad_probs"][:, 10:]).abs().max()) > 1e-3


def test_probe_b_matched_parity_and_dropout_smoke(tmp_path) -> None:
    import importlib
    from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

    s109 = importlib.import_module("scripts.109_product_multimodal_switch_eval")
    rng = np.random.default_rng(321)
    # 4 subjects x 3 trials x 5 overlapping windows = 60 windows
    n_subj, n_tr_s, n_win_t = 4, 3, 5
    n_win = n_subj * n_tr_s * n_win_t
    eeg_env_win = rng.normal(0.0, 1.0, size=(n_win, 640, 6)).astype(np.float32)
    eeg_mb_win = rng.normal(0.0, 1.0, size=(n_win, 640, 6, 4)).astype(np.float32)
    aud_win = rng.normal(0.0, 1.0, size=(n_win, 640, 4, 8)).astype(np.float32)
    win_feats_v3 = rng.normal(0.0, 0.5, size=(n_win, 20, 4, 26)).astype(np.float32)
    win_feats_v3[:, :, :, 16] = 0.85
    subjects = np.repeat(np.arange(1, n_subj + 1, dtype=np.int64), n_tr_s * n_win_t)
    trial_ids = np.tile(np.repeat(np.arange(1, n_tr_s + 1, dtype=np.int64), n_win_t), n_subj)
    y_all = np.tile(np.repeat(np.arange(n_tr_s, dtype=np.int64) % 4, n_win_t), n_subj)

    tr_idx = np.where(subjects <= 2)[0]
    va_idx = np.where(subjects == 3)[0]
    te_idx = np.where(subjects == 4)[0]
    splits = [(0, "fold0", tr_idx, va_idx, te_idx)]

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    m = V3RichLatentUnifiedNet()
    torch.save(m.state_dict(), str(ckpt_dir / "v3_unified_s42_fold0.pt"))

    res = s109.run_product_benchmark(
        regime_name="loso",
        splits=splits,
        eeg_env_win=eeg_env_win,
        eeg_mb_win=eeg_mb_win,
        aud_win=aud_win,
        win_feats_v3=win_feats_v3,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        ckpt_dir=ckpt_dir,
        seeds=[42],
        fast_gate=True,
        dp_epochs=1,
    )
    assert res["zero_all_spread"] < 1e-6 and res["zero_all_fa"] == 0.0
    for k in ("p0_frozen_v3_hmm", "p1_dualpath_eeg_hmm", "p2_dp_primary_v3_hmm", "p3_full_product_ctrl", "stress_emg_p3", "stress_gaze_dropout", "stress_casual_glance"):
        assert k in res["arms"]
        assert "subj_30s_min" in res["arms"][k]



