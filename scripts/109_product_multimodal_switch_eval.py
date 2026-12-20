"""Probe B: MAESTRO 4-Speaker Product Switching, Gaze-Anchored Calibration & Stress Suite.

Evaluates our end-to-end wearable product architecture over frozen calibrated V3
(`scripts/99` checkpoints) + 6-ch Ear-EEG + Gaze + Head IMU + Directional Audio/VAD:
  1. `p0_frozen_v3_hmm`        : Frozen V3 + baseline `DestinationAwareHMMController`
  2. `p1_v3_trigger_verify`    : Frozen V3 + `ProductTriggerVerifyController` (`-2.5 dB` suspect
                                 partial release, `VAD` competition + turn priors, covert veto)
  3. `p2_full_product_adapted` : + Unseen-user chronological `OnlineSpatialDipoleAdapter`
                                 (Gaze-Anchored causal RLS) + `SQI`-weighted & Hazard-Flushed
                                 6-ch `DualPath` EEG + `EarEOG` optical-dropout fallback

Built-in Product Stress & Anti-Cheat Audits:
  - `stress_emg_base` vs `stress_emg_p2` : 25% hop `13-29 Hz` jaw/motion burst corruption
  - `stress_gaze_dropout`                : `5s` (`10`-hop) optical `gaze_valid=0` dropout (`EarEOG` fallback)
  - `stress_casual_glance`               : `1.0s` distractor glance -> reports `covert_veto_rate`
  - `cheatproof_zero_all`                : Must return `0.2500` accuracy & `0.0 FA/hr`

Usage:
  python -u scripts/109_product_multimodal_switch_eval.py \
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \
      --regime loso --fast-gate --out-dir /kaggle/working/v3_product_probe_b
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import contextlib
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    ProductTriggerVerifyController,
    compute_event_switch_metrics,
    simulate_asymmetric_gain_trajectory,
)
from src.deployment.subject_calibration import run_causal_dipole_adaptation_session
from src.models.causal_dualpath_switch_aad import (
    CausalDualPathMultibandSwitchNet,
    compute_dualpath_mtl_loss,
    extract_causal_multiband_64hz,
)
from src.models.transition_evidence_net import make_raw_64hz_spliced_trials, stitch_continuous_30s_trials
from src.models.v3_unified_multimodal import (
    V3_EEG_FEAT_INDICES,
    V3_GAZE_FEAT_INDICES,
    V3_GAZE_IMU_FEAT_INDICES,
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")

MAESTRO_CAUSAL_BANDS_64HZ: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 29.0),
)


def _compute_causal_audio_vad_np(aud_bkmt: np.ndarray, *, hop_samples: int = 32) -> np.ndarray:
    """Compute causal normalized per-hop speech activity `VAD_k` in `[0, 1]` from `(N, K, M, T)`."""
    n_b, k_cand, _m, n_t = aud_bkmt.shape
    n_hops = n_t // int(hop_samples)
    if n_hops == 0:
        return np.zeros((n_b, 0, k_cand), dtype=np.float32)
    t_use = n_hops * int(hop_samples)
    # Energy over 8 ERB bands per hop
    e_h = np.sqrt(np.mean(aud_bkmt[:, :, :, :t_use].reshape(n_b, k_cand, _m, n_hops, int(hop_samples)) ** 2, axis=(2, 4)) + 1e-8)
    e_bhk = np.transpose(e_h, (0, 2, 1))  # (N, T_hops, K)
    # Causal running 75th-percentile proxy using trailing EMA max so VAD stays strictly causal
    vad = np.zeros_like(e_bhk, dtype=np.float32)
    run_ref = e_bhk[:, 0, :].copy() + 1e-4
    for hi in range(n_hops):
        run_ref = 0.90 * run_ref + 0.10 * np.maximum(e_bhk[:, hi, :], run_ref * 0.5)
        ratio = e_bhk[:, hi, :] / np.maximum(run_ref, 1e-4)
        vad[:, hi, :] = np.clip((ratio - 0.35) / 0.65, 0.0, 1.0)
    return vad


def _train_maestro_dualpath_fold(
    eeg_env_win: np.ndarray,
    eeg_mb_win: np.ndarray,
    aud_win_bkm: np.ndarray,
    y_win: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 8,
    seed: int = 42,
) -> CausalDualPathMultibandSwitchNet:
    """Train 6-ch `CausalDualPathMultibandSwitchNet` on MAESTRO steady + raw-spliced transitions."""
    torch.manual_seed(int(seed))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    net = CausalDualPathMultibandSwitchNet(n_eeg_ch=int(eeg_env_win.shape[-1]), n_bands=int(eeg_mb_win.shape[-1]), mode="dualpath").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    az_base = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG, device=device, dtype=torch.float32))
    e_tr, m_tr, a_tr = torch.from_numpy(eeg_env_win[tr_idx]).to(device), torch.from_numpy(eeg_mb_win[tr_idx]).to(device), torch.from_numpy(aud_win_bkm[tr_idx]).to(device)
    y_tr = torch.from_numpy(y_win[tr_idx]).to(device)
    e_va, m_va, a_va = torch.from_numpy(eeg_env_win[va_idx]).to(device), torch.from_numpy(eeg_mb_win[va_idx]).to(device), torch.from_numpy(aud_win_bkm[va_idx]).to(device)
    y_va = torch.from_numpy(y_win[va_idx]).to(device)

    bs = 64 if device.type == "cuda" else 8
    n_hops_w = e_tr.shape[1] // 32
    k_cand = a_tr.shape[1]
    best_vl = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for _ in range(int(epochs)):
        net.train()
        perm = torch.randperm(e_tr.shape[0], generator=gen, device=device)
        for s0 in range(0, e_tr.shape[0], bs):
            b = perm[s0 : s0 + bs]
            bsz = int(b.numel())
            slot_perm = torch.argsort(torch.rand((bsz, k_cand), generator=gen, device=device), dim=1)
            inv_perm = torch.argsort(slot_perm, dim=1)
            a_b = torch.gather(a_tr[b], 1, slot_perm.view(bsz, k_cand, 1, 1).expand(-1, -1, a_tr.shape[2], a_tr.shape[3]))
            az_b = torch.gather(az_base.unsqueeze(0).expand(bsz, -1), 1, slot_perm)
            y_b = inv_perm[torch.arange(bsz, device=device), y_tr[b]]
            eb, mb = e_tr[b].clone(), m_tr[b].clone()

            # Splice second half of each batch with another partner trial so GRU + hazard learn switches
            y_seq_b = y_b.unsqueeze(1).expand(-1, n_hops_w).clone()
            soft_seq_b = F.one_hot(y_seq_b, num_classes=k_cand).to(torch.float32)
            haz_seq_b = torch.zeros((bsz, n_hops_w), device=device, dtype=torch.float32)
            n_sw = bsz // 2
            if n_sw >= 2:
                sh = torch.roll(torch.arange(n_sw, device=device), shifts=1)
                h_cuts = torch.randint(5, max(6, n_hops_w - 6), (n_sw,), generator=gen, device=device)
                for ii in range(n_sw):
                    h0 = int(h_cuts[ii].item())
                    s_cut = h0 * 32
                    partner = int(sh[ii].item())
                    eb[ii, :s_cut] = e_tr[b[partner], :s_cut]
                    mb[ii, :s_cut] = m_tr[b[partner], :s_cut]
                    a_p = torch.gather(a_tr[b[partner]], 0, slot_perm[ii].view(k_cand, 1, 1).expand(-1, a_tr.shape[2], a_tr.shape[3]))
                    a_b[ii, :, :, :s_cut] = a_p[:, :, :s_cut]
                    y_pre = int(inv_perm[ii, y_tr[b[partner]]].item())
                    y_post = int(y_b[ii].item())
                    y_seq_b[ii, :h0] = y_pre
                    soft_seq_b[ii, :h0] = 0.0
                    soft_seq_b[ii, :h0, y_pre] = 1.0
                    if y_pre != y_post:
                        haz_seq_b[ii, max(0, h0 - 1) : min(n_hops_w, h0 + 4)] = 1.0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = net(eb, mb, a_b, az_b, use_sqi=True)
                loss = compute_dualpath_mtl_loss(out, y_seq_b, soft_seq_b, haz_seq_b, net.crf_trans, lambda_haz=0.6, lambda_crf=0.4, lambda_nce=0.1)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        net.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            vls = []
            for s0 in range(0, e_va.shape[0], bs):
                ov = net(e_va[s0 : s0 + bs], m_va[s0 : s0 + bs], a_va[s0 : s0 + bs], az_base, use_sqi=True)
                yv = y_va[s0 : s0 + bs].unsqueeze(1).expand(-1, n_hops_w)
                vls.append(float(F.cross_entropy(ov["aad_logits"].float().reshape(-1, k_cand), yv.reshape(-1)).item()))
            vl = float(np.mean(vls))
            if vl < best_vl:
                best_vl = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    net.eval()
    return net


def _roll_product_controller(
    p_steady: np.ndarray,
    *,
    eeg_probs: np.ndarray,
    sqi_hop: np.ndarray,
    gaze_scores: np.ndarray,
    gaze_conf: np.ndarray,
    imu_turn: np.ndarray,
    vad: np.ndarray,
    ear_eog: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out `ProductTriggerVerifyController` across `(N, T_hops, K)` sequences."""
    n_tr, t_hops, k_cand = p_steady.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    states = np.empty((n_tr, t_hops), dtype=object)
    suspects = np.zeros((n_tr, t_hops), dtype=np.int64)
    vetoes = np.zeros((n_tr, t_hops), dtype=bool)
    for bi in range(n_tr):
        ctrl = ProductTriggerVerifyController(k_cand=k_cand)
        for ti in range(t_hops):
            res = ctrl.update(
                p_steady[bi, ti],
                eeg_probs=eeg_probs[bi, ti],
                sqi=float(sqi_hop[bi, ti]),
                gaze_scores=gaze_scores[bi, ti],
                gaze_conf=float(gaze_conf[bi, ti]),
                imu_turn_toward=imu_turn[bi, ti],
                vad=vad[bi, ti],
                ear_eog_scores=ear_eog[bi, ti],
            )
            preds[bi, ti] = int(res["selected"])
            states[bi, ti] = res["state"]
            suspects[bi, ti] = int(res["suspect"])
            vetoes[bi, ti] = bool(res["vetoed"])
    return preds, states, suspects, vetoes


def _summarize_product_arm(
    st_preds: np.ndarray,
    st_states: np.ndarray,
    st_susp: np.ndarray,
    sw_preds: np.ndarray,
    sw_states: np.ndarray,
    sw_susp: np.ndarray,
    y_st: np.ndarray,
    y_post: np.ndarray,
    h_sw: np.ndarray,
    s_te: np.ndarray,
    k_cand: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    m = compute_event_switch_metrics(st_preds, y_st, sw_preds, y_post, h_sw)
    ci_lo, ci_hi = s103._subject_bootstrap_ci(st_preds, y_st, s_te, n_boot=300, seed=seed)
    g_asym = simulate_asymmetric_gain_trajectory(sw_preds, sw_states, sw_susp, y_post=y_post, h_switch=h_sw, k_cand=k_cand)
    m["steady_30s_ci95_lo"] = ci_lo
    m["steady_30s_ci95_hi"] = ci_hi
    m["rel_p50_sec"] = g_asym["new_target_gain_release_p50_sec"]
    m["mean_max_channel_gain_step_db_per_hop"] = g_asym["mean_max_channel_gain_step_db_per_hop"]

    # Per-subject 30s accuracy breakdown for worst-subject & dispersion reporting
    subj_accs: list[float] = []
    for sid in np.unique(s_te):
        idx = np.flatnonzero(s_te == sid)
        hits = [float(np.bincount(st_preds[i], minlength=k_cand).argmax() == int(y_st[i])) for i in idx]
        subj_accs.append(float(np.mean(hits)))
    m["subj_30s_acc_list"] = subj_accs
    m["subj_30s_min"] = float(np.min(subj_accs)) if subj_accs else 0.0
    m["subj_30s_std"] = float(np.std(subj_accs)) if subj_accs else 0.0
    return m


def run_product_benchmark(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_env_win: np.ndarray,
    eeg_mb_win: np.ndarray,
    aud_win: np.ndarray,
    win_feats_v3: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    ckpt_dir: Path,
    seeds: list[int],
    fast_gate: bool = True,
    dp_epochs: int = 8,
) -> dict[str, Any]:
    """Run Probe B product benchmark & stress tests across all available GPUs."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}
    run_splits = splits[:1] if fast_gate else splits

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    fold_out: list[dict[str, Any] | None] = [None] * len(run_splits)

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fname, tr_idx, va_idx, te_idx = run_splits[fi]
        dev = torch.device(dev_str)
        t0 = time.perf_counter()
        ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with ctx:
            # Continuous 30s (1920-sample) streams on validation & test splits (for matched calibration + eval)
            e_env_va, _, _ = stitch_continuous_30s_trials(eeg_env_win, subjects, trial_ids, va_idx)
            e_mb_va, _, _ = stitch_continuous_30s_trials(eeg_mb_win, subjects, trial_ids, va_idx)
            aud_va_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, va_idx)
            aud_va = np.ascontiguousarray(np.transpose(aud_va_tkm, (0, 2, 3, 1)))
            x_va_v3, y_va, s_va, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, va_idx)

            e_env_te, _, _ = stitch_continuous_30s_trials(eeg_env_win, subjects, trial_ids, te_idx)
            e_mb_te, _, _ = stitch_continuous_30s_trials(eeg_mb_win, subjects, trial_ids, te_idx)
            aud_te_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, te_idx)
            aud_te = np.ascontiguousarray(np.transpose(aud_te_tkm, (0, 2, 3, 1)))
            x_te_v3, y_te, s_te, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, te_idx)

            # Raw 64 Hz splices (zero synthetic turns)
            yt_t = torch.from_numpy(y_te)
            part = s96._make_partner(yt_t).numpy()
            g_s = torch.Generator().manual_seed(20260 + fold_id)
            h_sw_t, _ = s96.sample_switch_params(len(y_te), device=torch.device("cpu"), generator=g_s)
            h_sw = h_sw_t.numpy().astype(np.int64)
            x_te_sw_t, _ = s100.make_raw_spliced_trajectories_no_synth(
                torch.from_numpy(x_te_v3[part]), yt_t[part], torch.from_numpy(x_te_v3), yt_t, h_sw_t
            )
            x_te_sw = x_te_sw_t.numpy().astype(np.float32)
            e_env_sw = make_raw_64hz_spliced_trials(e_env_te[part], e_env_te, h_sw)
            e_mb_sw = make_raw_64hz_spliced_trials(e_mb_te[part], e_mb_te, h_sw)
            aud_sw = make_raw_64hz_spliced_trials(aud_te[part], aud_te, h_sw, time_axis=3)

            # Load frozen calibrated V3
            v3_models: list[V3RichLatentUnifiedNet] = []
            for sv in seeds:
                cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
                if cp.exists():
                    m = V3RichLatentUnifiedNet().to(dev)
                    m.load_state_dict(torch.load(str(cp), map_location=dev, weights_only=True))
                    m.eval()
                    v3_models.append(m)
            if not v3_models:
                raise FileNotFoundError(f"No V3 checkpoints found in {ckpt_dir} for fold={fold_id}, seeds={seeds}")
            temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

            def _infer_v3_probs(x_arr: np.ndarray) -> np.ndarray:
                chunks = []
                with torch.no_grad():
                    for b0 in range(0, len(x_arr), 256):
                        xt = torch.from_numpy(x_arr[b0 : b0 + 256]).to(device=dev, dtype=torch.float32)
                        lg = np.mean([mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in v3_models], axis=0)
                        chunks.append(s101.softmax_np(lg, temp_t))
                return np.concatenate(chunks, axis=0)

            def _infer_v3_kin_probs(x_arr: np.ndarray) -> np.ndarray:
                """Learned Gaze + 8-ch Head-IMU `rel_yaw` spatial posterior (`V3` with EEG=0)."""
                x_kin = np.array(x_arr, copy=True)
                x_kin[:, :, :, list(V3_EEG_FEAT_INDICES)] = 0.0
                return _infer_v3_probs(x_kin)

            def _kin_log_odds(p_kin: np.ndarray) -> np.ndarray:
                lg = np.log(np.clip(p_kin, 1e-4, 1.0))
                return (lg - np.mean(lg, axis=-1, keepdims=True)).astype(np.float32)

            p_v3_st = _infer_v3_probs(x_te_v3)
            p_v3_sw = _infer_v3_probs(x_te_sw)
            p_kin_st = _infer_v3_kin_probs(x_te_v3)
            p_kin_sw = _infer_v3_kin_probs(x_te_sw)
            kin_sc_st = _kin_log_odds(p_kin_st)
            kin_sc_sw = _kin_log_odds(p_kin_sw)

            # Train fast 6-ch DualPath EEG + EarEOG + SQI adapter on fold tr/va 10s windows
            aud_w_bkm = np.ascontiguousarray(np.transpose(aud_win, (0, 2, 3, 1)))
            dp_net = _train_maestro_dualpath_fold(
                eeg_env_win, eeg_mb_win, aud_w_bkm, y_all, tr_idx, va_idx,
                device=dev, epochs=dp_epochs, seed=seeds[0] + fold_id,
            )
            az_rad_np = np.deg2rad(np.asarray(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))
            az_t = torch.from_numpy(az_rad_np).to(dev)
            w_pop = dp_net.lat_path.lat_head.weight.detach().float().cpu().numpy().reshape(-1)

            def _infer_dp(
                ee_np: np.ndarray,
                mm_np: np.ndarray,
                aa_np: np.ndarray,
                *,
                haz_trig: np.ndarray | None = None,
                kappa: float = 0.0,
                gru_damp: float = 0.0,
                band_mask_np: np.ndarray | None = None,
                temp: float = 1.0,
            ) -> dict[str, np.ndarray]:
                bs = 32 if dev.type == "cuda" else 4
                bm_t = torch.from_numpy(band_mask_np).to(dev) if band_mask_np is not None else None
                acc: dict[str, list[np.ndarray]] = {
                    "aad_logits": [], "hazard_prob": [], "s_env": [], "d_lr": [], "sym_feat": [], "sqi_hop": [], "ear_eog_cue": [],
                }
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    for b0 in range(0, len(ee_np), bs):
                        hb = torch.from_numpy(haz_trig[b0 : b0 + bs]).to(dev) if haz_trig is not None else None
                        o = dp_net(
                            torch.from_numpy(ee_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(mm_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(aa_np[b0 : b0 + bs]).to(dev),
                            az_t,
                            band_mask=bm_t,
                            use_sqi=True,
                            hazard_trig=hb,
                            hazard_kappa=kappa,
                            gru_damp=gru_damp,
                        )
                        for k in acc:
                            acc[k].append(o[k].float().cpu().numpy())
                out_d = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
                out_d["aad_probs"] = s101.softmax_np(out_d["aad_logits"], temp)
                return out_d

            def _run_matched_dp_stream(
                ee_np: np.ndarray,
                mm_np: np.ndarray,
                aa_np: np.ndarray,
                x_v3_arr: np.ndarray,
                subj_arr: np.ndarray,
                *,
                temp: float = 1.0,
                include_kin_hazard: bool = True,
                band_mask_np: np.ndarray | None = None,
                y_ref: np.ndarray | None = None,
            ) -> dict[str, Any]:
                """Identical causal deployment pipeline for steady, switched, validation, and stress streams."""
                vad_arr = _compute_causal_audio_vad_np(aa_np)
                p_v3 = _infer_v3_probs(x_v3_arr)
                p_kin = _infer_v3_kin_probs(x_v3_arr)
                kin_sc = _kin_log_odds(p_kin)

                # Pass 1: causal hazard estimation
                dp_p1 = _infer_dp(ee_np, mm_np, aa_np, band_mask_np=band_mask_np, temp=temp)
                if include_kin_hazard:
                    p_kin_prev = np.concatenate([p_kin[:, :1, :], p_kin[:, :-1, :]], axis=1)
                    kin_tv = np.clip(0.5 * np.sum(np.abs(p_kin - p_kin_prev), axis=-1) * 2.0, 0.0, 1.0)
                    haz_raw = np.maximum(dp_p1["hazard_prob"], kin_tv)
                else:
                    haz_raw = dp_p1["hazard_prob"]
                haz_trig = np.concatenate([np.zeros_like(haz_raw[:, :1]), haz_raw[:, :-1]], axis=1).astype(np.float32)

                # Pass 2: causal hazard-damped inference (kappa=0.75, gru_damp=0.85) on BOTH steady & switched
                dp_damped = _infer_dp(
                    ee_np, mm_np, aa_np,
                    haz_trig=haz_trig, kappa=0.75, gru_damp=0.85,
                    band_mask_np=band_mask_np, temp=temp,
                )

                # Session-level causal spatial dipole adaptation (zero labels)
                g_cf = x_v3_arr[:, :, 0, 16]
                imu_mag = np.max(np.abs(x_v3_arr[:, :, :, 20]), axis=-1)
                k_g = np.argmax(p_kin, axis=-1)
                p_sorted = np.sort(p_kin, axis=-1)
                p_top = p_sorted[:, :, -1]
                p_marg = p_sorted[:, :, -1] - p_sorted[:, :, -2]
                v_top = np.take_along_axis(vad_arr, k_g[:, :, None], axis=-1)[:, :, 0]
                anchor_ok = (g_cf >= 0.70) & (p_top >= 0.44) & (p_marg >= 0.14) & (imu_mag < 0.25) & (v_top >= 0.40)
                az_anch = np.sin(az_rad_np[k_g]).astype(np.float32)
                w_anch = (anchor_ok.astype(np.float32)) * np.clip((p_top - 0.25) / 0.50, 0.2, 1.0).astype(np.float32)
                anch_frac = float(np.mean(anchor_ok))
                anch_acc = float(np.mean(k_g[anchor_ok] == y_ref[:, None].repeat(k_g.shape[1], axis=1)[anchor_ok])) if (y_ref is not None and np.any(anchor_ok)) else 0.0

                s_lat_cal = np.zeros_like(dp_damped["s_env"][:, :, :, 0])
                for sid in np.unique(subj_arr):
                    idx = np.flatnonzero(subj_arr == sid)
                    sl_s, _ = run_causal_dipole_adaptation_session(
                        dp_damped["d_lr"][idx], az_rad_np, pop_weight=w_pop,
                        sqi_nt=dp_damped["sqi_hop"][idx], anchor_az_nt=az_anch[idx], anchor_weight_nt=w_anch[idx],
                        prior_precision=12.0,
                    )
                    s_lat_cal[idx] = sl_s

                nz = torch.from_numpy((np.abs(ee_np).sum(axis=(1, 2)) > 0).astype(np.float32)).to(dev)
                logits_l = []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    for b0 in range(0, len(ee_np), 64):
                        o = dp_net.score_from_paths(
                            torch.from_numpy(dp_damped["s_env"][b0 : b0 + 64]).to(dev),
                            torch.from_numpy(s_lat_cal[b0 : b0 + 64]).to(dev),
                            torch.from_numpy(dp_damped["sym_feat"][b0 : b0 + 64]).to(dev),
                            nz[b0 : b0 + 64],
                            hazard_trig=torch.from_numpy(haz_trig[b0 : b0 + 64]).to(dev),
                            gru_damp=0.85,
                        )
                        logits_l.append(o["aad_logits"].float().cpu().numpy())
                cal_logits = np.concatenate(logits_l, axis=0)
                return {
                    "p_v3": p_v3,
                    "p_kin": p_kin,
                    "kin_sc": kin_sc,
                    "vad": vad_arr,
                    "dp_damped": dp_damped,
                    "cal_logits": cal_logits,
                    "p_dp_cal": s101.softmax_np(cal_logits, temp),
                    "anch_frac": anch_frac,
                    "anch_acc": anch_acc,
                }

            # Issue B fix: Fit temperature dp_temp on 30s validation streams using the EXACT matched damped+adapted pipeline
            va_pipe = _run_matched_dp_stream(e_env_va, e_mb_va, aud_va, x_va_v3, s_va, temp=1.0, include_kin_hazard=True)
            lg_va_t = torch.from_numpy(va_pipe["cal_logits"]).float()
            y_va_t = torch.from_numpy(y_va).unsqueeze(1).expand(-1, lg_va_t.shape[1]).reshape(-1)
            lg_va_flat = lg_va_t.reshape(-1, lg_va_t.shape[-1])
            dp_temp, best_nll = 1.0, float("inf")
            for t_cand in np.linspace(0.6, 3.2, 27):
                nll = float(F.cross_entropy(lg_va_flat / float(t_cand), y_va_t).item())
                if nll < best_nll:
                    best_nll, dp_temp = nll, float(t_cand)

            # Issue A fix: Run the EXACT SAME matched pipeline on BOTH steady and switched test streams
            st_pipe = _run_matched_dp_stream(e_env_te, e_mb_te, aud_te, x_te_v3, s_te, temp=dp_temp, include_kin_hazard=True, y_ref=y_te)
            sw_pipe = _run_matched_dp_stream(e_env_sw, e_mb_sw, aud_sw, x_te_sw, s_te, temp=dp_temp, include_kin_hazard=True)
            st_8_29 = _run_matched_dp_stream(
                e_env_te, e_mb_te, aud_te, x_te_v3, s_te, temp=dp_temp, include_kin_hazard=True,
                band_mask_np=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
            )
            st_eeg = _run_matched_dp_stream(e_env_te, e_mb_te, aud_te, x_te_v3, s_te, temp=dp_temp, include_kin_hazard=False)
            sw_eeg = _run_matched_dp_stream(e_env_sw, e_mb_sw, aud_sw, x_te_sw, s_te, temp=dp_temp, include_kin_hazard=False)

            def _vote_30s_acc(p_arr: np.ndarray) -> float:
                preds = p_arr.argmax(axis=-1)
                return float(np.mean([np.bincount(preds[i], minlength=4).argmax() == int(y_te[i]) for i in range(len(y_te))]))

            s80._log(
                f"[ProbeB Diag Fold {fold_id}] Raw 30s 4w (matched dp_T={dp_temp:.2f}): V3={_vote_30s_acc(st_pipe['p_v3']):.3f} | "
                f"V3_Kin={_vote_30s_acc(st_pipe['p_kin']):.3f} | DP_uncal={_vote_30s_acc(st_pipe['dp_damped']['aad_probs']):.3f} | "
                f"DP_cal_all4={_vote_30s_acc(st_pipe['p_dp_cal']):.3f} | DP_cal_8_29Hz={_vote_30s_acc(st_8_29['p_dp_cal']):.3f} | "
                f"KinAnch={100*st_pipe['anch_frac']:.1f}% (align={100*st_pipe['anch_acc']:.1f}%)"
            )

            def _fuse_dp_primary(p_dp: np.ndarray, p_v: np.ndarray, beta_v3: float = 0.30) -> np.ndarray:
                lg = np.log(np.clip(p_dp, 1e-6, 1.0)) + beta_v3 * np.log(np.clip(p_v, 1e-6, 1.0))
                return s101.softmax_np(lg, 1.0)

            p_comb_st = _fuse_dp_primary(st_pipe["p_dp_cal"], st_pipe["p_v3"], 0.30)
            p_comb_sw = _fuse_dp_primary(sw_pipe["p_dp_cal"], sw_pipe["p_v3"], 0.30)

            arms: dict[str, dict[str, float]] = {}

            def _roll_dest_hmm(ps: np.ndarray, hz: np.ndarray):
                pr = np.zeros(ps.shape[:2], dtype=np.int64)
                st = np.empty(ps.shape[:2], dtype=object)
                su = np.zeros(ps.shape[:2], dtype=np.int64)
                for bi in range(ps.shape[0]):
                    c = DestinationAwareHMMController(k_cand=4, use_seq_llr=True)
                    for ti in range(ps.shape[1]):
                        r = c.update(ps[bi, ti], float(hz[bi, ti]), ps[bi, ti])
                        pr[bi, ti], st[bi, ti], su[bi, ti] = int(r["selected"]), r["state"], int(r.get("suspect", r["selected"]))
                return pr, st, su

            # 1. p0_frozen_v3_hmm (Old V3 + HMM baseline)
            p0_st, p0_st_s, p0_st_su = _roll_dest_hmm(st_pipe["p_v3"], st_pipe["dp_damped"]["hazard_prob"])
            p0_sw, p0_sw_s, p0_sw_su = _roll_dest_hmm(sw_pipe["p_v3"], sw_pipe["dp_damped"]["hazard_prob"])
            arms["p0_frozen_v3_hmm"] = _summarize_product_arm(p0_st, p0_st_s, p0_st_su, p0_sw, p0_sw_s, p0_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 2. p1_dualpath_eeg_hmm (New 6-ch DualPath EEG alone + matched steady/switch hazard damping)
            p1_st, p1_st_s, p1_st_su = _roll_dest_hmm(st_eeg["dp_damped"]["aad_probs"], st_eeg["dp_damped"]["hazard_prob"])
            p1_sw, p1_sw_s, p1_sw_su = _roll_dest_hmm(sw_eeg["dp_damped"]["aad_probs"], sw_eeg["dp_damped"]["hazard_prob"])
            arms["p1_dualpath_eeg_hmm"] = _summarize_product_arm(p1_st, p1_st_s, p1_st_su, p1_sw, p1_sw_s, p1_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 3. p2_dp_primary_v3_hmm (Matched DualPath 1.0 + V3 0.30 + HMM)
            p2h_st, p2h_st_s, p2h_st_su = _roll_dest_hmm(p_comb_st, st_pipe["dp_damped"]["hazard_prob"])
            p2h_sw, p2h_sw_s, p2h_sw_su = _roll_dest_hmm(p_comb_sw, sw_pipe["dp_damped"]["hazard_prob"])
            arms["p2_dp_primary_v3_hmm"] = _summarize_product_arm(p2h_st, p2h_st_s, p2h_st_su, p2h_sw, p2h_sw_s, p2h_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 4. p3_full_product_ctrl (Matched steady & switched streams + ProductTriggerVerifyController)
            p3_st, p3_st_s, p3_st_su, _ = _roll_product_controller(
                p_comb_st, eeg_probs=st_pipe["p_dp_cal"], sqi_hop=st_pipe["dp_damped"]["sqi_hop"],
                gaze_scores=st_pipe["kin_sc"], gaze_conf=x_te_v3[:, :, 0, 16],
                imu_turn=x_te_v3[:, :, :, 25], vad=st_pipe["vad"], ear_eog=st_pipe["dp_damped"]["ear_eog_cue"],
            )
            p3_sw, p3_sw_s, p3_sw_su, _ = _roll_product_controller(
                p_comb_sw, eeg_probs=sw_pipe["p_dp_cal"], sqi_hop=sw_pipe["dp_damped"]["sqi_hop"],
                gaze_scores=sw_pipe["kin_sc"], gaze_conf=x_te_sw[:, :, 0, 16],
                imu_turn=x_te_sw[:, :, :, 25], vad=sw_pipe["vad"], ear_eog=sw_pipe["dp_damped"]["ear_eog_cue"],
            )
            arms["p3_full_product_ctrl"] = _summarize_product_arm(p3_st, p3_st_s, p3_st_su, p3_sw, p3_sw_s, p3_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 5. Stress A: EMG Burst Injection (25% hops corrupted with 13-29 Hz jaw/motion bursts, full matched pipeline)
            rng_s = np.random.default_rng(700 + fold_id)
            emg_mask_st = rng_s.random((len(e_env_te), 60)) < 0.25
            emg_mask_sw = rng_s.random((len(e_env_sw), 60)) < 0.25
            e_env_emg_st, e_mb_emg_st = e_env_te.copy(), e_mb_te.copy()
            e_env_emg_sw, e_mb_emg_sw = e_env_sw.copy(), e_mb_sw.copy()
            for arr_e, arr_m, m_b in ((e_env_emg_st, e_mb_emg_st, emg_mask_st), (e_env_emg_sw, e_mb_emg_sw, emg_mask_sw)):
                for bi in range(arr_e.shape[0]):
                    for hi in range(60):
                        if m_b[bi, hi]:
                            s0, s1 = hi * 32, (hi + 1) * 32
                            arr_m[bi, s0:s1, :, 3] += rng_s.normal(0.0, 4.5, size=(32, 6)).astype(np.float32)
                            arr_e[bi, s0:s1, :] += rng_s.normal(0.0, 3.0, size=(32, 6)).astype(np.float32)
            emg_st_p = _run_matched_dp_stream(e_env_emg_st, e_mb_emg_st, aud_te, x_te_v3, s_te, temp=dp_temp, include_kin_hazard=True)
            emg_sw_p = _run_matched_dp_stream(e_env_emg_sw, e_mb_emg_sw, aud_sw, x_te_sw, s_te, temp=dp_temp, include_kin_hazard=True)
            pe_st, pe_st_s, pe_st_su, _ = _roll_product_controller(
                _fuse_dp_primary(emg_st_p["p_dp_cal"], emg_st_p["p_v3"], 0.30),
                eeg_probs=emg_st_p["p_dp_cal"], sqi_hop=emg_st_p["dp_damped"]["sqi_hop"],
                gaze_scores=emg_st_p["kin_sc"], gaze_conf=x_te_v3[:, :, 0, 16],
                imu_turn=x_te_v3[:, :, :, 25], vad=emg_st_p["vad"], ear_eog=emg_st_p["dp_damped"]["ear_eog_cue"],
            )
            pe_sw, pe_sw_s, pe_sw_su, _ = _roll_product_controller(
                _fuse_dp_primary(emg_sw_p["p_dp_cal"], emg_sw_p["p_v3"], 0.30),
                eeg_probs=emg_sw_p["p_dp_cal"], sqi_hop=emg_sw_p["dp_damped"]["sqi_hop"],
                gaze_scores=emg_sw_p["kin_sc"], gaze_conf=x_te_sw[:, :, 0, 16],
                imu_turn=x_te_sw[:, :, :, 25], vad=emg_sw_p["vad"], ear_eog=emg_sw_p["dp_damped"]["ear_eog_cue"],
            )
            arms["stress_emg_p3"] = _summarize_product_arm(pe_st, pe_st_s, pe_st_su, pe_sw, pe_sw_s, pe_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 6. Issue C fix: True End-to-End Optical Gaze Dropout across BOTH steady & switched streams (zero gaze anywhere!)
            g_drop_idx = sorted(set(V3_GAZE_FEAT_INDICES) | set(V3_GAZE_IMU_FEAT_INDICES))
            x_st_gdrop = x_te_v3.copy()
            x_sw_gdrop = x_te_sw.copy()
            x_st_gdrop[:, :, :, g_drop_idx] = 0.0
            x_sw_gdrop[:, :, :, g_drop_idx] = 0.0
            gd_st_p = _run_matched_dp_stream(e_env_te, e_mb_te, aud_te, x_st_gdrop, s_te, temp=dp_temp, include_kin_hazard=True)
            gd_sw_p = _run_matched_dp_stream(e_env_sw, e_mb_sw, aud_sw, x_sw_gdrop, s_te, temp=dp_temp, include_kin_hazard=True)
            pgd_st, pgd_st_s, pgd_st_su, _ = _roll_product_controller(
                _fuse_dp_primary(gd_st_p["p_dp_cal"], gd_st_p["p_v3"], 0.30),
                eeg_probs=gd_st_p["p_dp_cal"], sqi_hop=gd_st_p["dp_damped"]["sqi_hop"],
                gaze_scores=gd_st_p["kin_sc"], gaze_conf=np.zeros((len(y_te), 60), dtype=np.float32),
                imu_turn=x_te_v3[:, :, :, 25], vad=gd_st_p["vad"], ear_eog=gd_st_p["dp_damped"]["ear_eog_cue"],
            )
            pgd_sw, pgd_sw_s, pgd_sw_su, _ = _roll_product_controller(
                _fuse_dp_primary(gd_sw_p["p_dp_cal"], gd_sw_p["p_v3"], 0.30),
                eeg_probs=gd_sw_p["p_dp_cal"], sqi_hop=gd_sw_p["dp_damped"]["sqi_hop"],
                gaze_scores=gd_sw_p["kin_sc"], gaze_conf=np.zeros((len(y_te), 60), dtype=np.float32),
                imu_turn=x_te_sw[:, :, :, 25], vad=gd_sw_p["vad"], ear_eog=gd_sw_p["dp_damped"]["ear_eog_cue"],
            )
            arms["stress_gaze_dropout"] = _summarize_product_arm(pgd_st, pgd_st_s, pgd_st_su, pgd_sw, pgd_sw_s, pgd_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])

            # 7. Stress C: Casual 1.0s distractor glance injected into kin_sc_st -> Covert Veto test
            kin_glance = st_pipe["kin_sc"].copy()
            g_c_gl = np.maximum(x_te_v3[:, :, 0, 16], 0.85)
            for bi in range(len(y_te)):
                alt = (int(y_te[bi]) + 1) % 4
                kin_glance[bi, 25:27, :] = -0.35
                kin_glance[bi, 25:27, alt] = 0.95
            gl_preds, gl_s, gl_su, gl_vetoes = _roll_product_controller(
                p_comb_st, eeg_probs=st_pipe["p_dp_cal"], sqi_hop=st_pipe["dp_damped"]["sqi_hop"],
                gaze_scores=kin_glance, gaze_conf=g_c_gl,
                imu_turn=x_te_v3[:, :, :, 25], vad=st_pipe["vad"], ear_eog=st_pipe["dp_damped"]["ear_eog_cue"],
            )
            arms["stress_casual_glance"] = _summarize_product_arm(gl_preds, gl_s, gl_su, p3_sw, p3_sw_s, p3_sw_su, y_te, y_te, h_sw, s_te, seed=seeds[0])
            arms["stress_casual_glance"]["covert_veto_rate"] = float(np.mean(np.any(gl_vetoes[:, 25:32], axis=1)))

            # 7. Cheat-proof zero_all verification
            z_v3 = _infer_v3_probs(np.zeros((8, 60, 4, 26), dtype=np.float32))
            z_pr, _, _, _ = _roll_product_controller(
                z_v3, eeg_probs=z_v3, sqi_hop=np.zeros((8, 60), dtype=np.float32),
                gaze_scores=np.zeros((8, 60, 4), dtype=np.float32), gaze_conf=np.zeros((8, 60), dtype=np.float32),
                imu_turn=np.zeros((8, 60, 4), dtype=np.float32), vad=np.zeros((8, 60, 4), dtype=np.float32),
                ear_eog=np.zeros((8, 60, 4), dtype=np.float32),
            )
            zero_spread = float(np.max(np.abs(z_v3 - 0.25)))
            zero_fa = float(np.sum(z_pr[:, 1:] != z_pr[:, :-1]))

            if dev.type == "cuda" and stream_obj is not None:
                stream_obj.synchronize()
            fold_out[fi] = {"arms": arms, "zero_spread": zero_spread, "zero_fa": zero_fa}
            s80._log(f"[ProbeB {regime_name.upper()}] Fold {fi+1}/{len(run_splits)} ({dev_str}) done ({time.perf_counter()-t0:.1f}s)")

    s80._log(f"[ProbeB {regime_name.upper()}] Dispatching {len(run_splits)} fold(s) on {devices}...")
    s88._run_jobs_dynamic(len(run_splits), slots, _fold_job)

    arm_names = list(fold_out[0]["arms"].keys())
    summary: dict[str, Any] = {
        "regime": regime_name,
        "fast_gate": fast_gate,
        "zero_all_spread": max(fr["zero_spread"] for fr in fold_out if fr is not None),
        "zero_all_fa": sum(fr["zero_fa"] for fr in fold_out if fr is not None),
        "arms": {},
    }
    for aname in arm_names:
        all_subj_accs: list[float] = []
        for fr in fold_out:
            if fr is not None:
                all_subj_accs.extend(fr["arms"][aname].get("subj_30s_acc_list", []))
        arm_dict: dict[str, Any] = {}
        for mk in fold_out[0]["arms"][aname]:
            if mk == "subj_30s_acc_list":
                continue
            vals = [float(fr["arms"][aname][mk]) for fr in fold_out if fr is not None and np.isfinite(fr["arms"][aname][mk])]
            arm_dict[mk] = float(np.mean(vals)) if vals else float("nan")
        if all_subj_accs:
            arm_dict["subj_30s_mean"] = float(np.mean(all_subj_accs))
            arm_dict["subj_30s_std"] = float(np.std(all_subj_accs))
            arm_dict["subj_30s_min"] = float(np.min(all_subj_accs))
        summary["arms"][aname] = arm_dict
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Probe B: MAESTRO 4-Speaker Product Switching & Stress Evaluation")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="loso")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--fast-gate", action="store_true")
    p.add_argument("--dp-epochs", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_product_probe_b")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(str(args.b2_npz), allow_pickle=True) as zb:
        eeg_win = np.asarray(zb["eeg"], dtype=np.float32)
        aud_raw = np.asarray(zb["audio" if "audio" in zb.files else "aud"], dtype=np.float32)
        aud_win = np.ascontiguousarray(np.transpose(aud_raw, (0, 2, 1, 3)))
    with np.load(str(args.mh_oof)) as zm:
        ea_np = {128: zm["ea_128"].astype(np.float32), 320: zm["ea_320"].astype(np.float32), 640: zm["ea_640"].astype(np.float32)}
    with np.load(str(args.oof_npz), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(args.imu_npz)) as zi:
        imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
        imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
    with np.load(str(args.gaze_npz)) as zg:
        seq_c = zg["seq_causal"].astype(np.float32)

    s80._log("Extracting strictly causal 4-band + 1-9 Hz 64 Hz ear-EEG features...")
    eeg_mb_win, eeg_env_win = extract_causal_multiband_64hz(
        eeg_win, fs_in=64.0, decim=1, bands_hz=MAESTRO_CAUSAL_BANDS_64HZ, car=False
    )
    win_feats_v3 = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=32, validate_linear_acc=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    report: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        res = run_product_benchmark(
            regime_name=rname, splits=splits, eeg_env_win=eeg_env_win, eeg_mb_win=eeg_mb_win, aud_win=aud_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds, fast_gate=args.fast_gate, dp_epochs=args.dp_epochs,
        )
        report["regimes"][rname] = res
        label_r = f"4-SUBJ GROUPED LOSO" if (rname == "loso" and args.loso_group_size > 1) else rname.upper()
        print(f"\n=== PROBE B PRODUCT BENCHMARK [{label_r}, fast_gate={args.fast_gate}] (zero_all spread={res['zero_all_spread']:.1e}, FA={res['zero_all_fa']:.0f}) ===")
        for ak, av in res["arms"].items():
            extra = f" | Veto={100*av['covert_veto_rate']:.1f}%" if "covert_veto_rate" in av else ""
            subj_s = f" (minS={av['subj_30s_min']:.2f})" if "subj_30s_min" in av else ""
            print(
                f"  {ak:24s} | 30s={av['steady_acc_30s']:.3f}[{av['steady_30s_ci95_lo']:.2f},{av['steady_30s_ci95_hi']:.2f}]{subj_s} "
                f"| DebFA={av['debounced_events_per_hour']:5.1f} | Miss={100*av['miss_rate']:4.1f}% "
                f"P50={av['p50_latency_sec']:4.2f}s RelP50={av['rel_p50_sec']:4.2f}s ESD={av['expected_switch_duration_sec']:4.2f}s"
                f"{extra}"
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = args.out_dir / "product_probe_b_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved Probe B report to {out_json} ({report['elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
