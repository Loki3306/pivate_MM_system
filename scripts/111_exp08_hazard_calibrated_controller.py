"""EXP-08: Hazard-Aware, Validation-Calibrated Product Controller (`Arm D + Hazard Flush + Calibrated TriggerVerify`).

Evaluates 4 controlled arms under identical 4-subject grouped LOSO splits, identical
causal preprocessing, and `KinAnch` disabled:
  - Arm A (`armA_exp07_d`)             : Untouched EXP-07 Arm D baseline
  - Arm B (`armB_d_hazard_flush`)      : Arm D + validation-selected TEN-hazard DualPath damping
  - Arm C (`armC_d_cal_trigger`)       : Arm D + validation-calibrated TriggerVerify (Pareto)
  - Arm D (`armD_d_hazard_cal_trigger`): Arm D + both (hazard-flushed DualPath + calibrated TriggerVerify)
Plus EMG burst and gaze-dropout stress tests on Arm D, per-subject FA/Miss/30s breakdown,
paired subject-level comparison vs Arm A, and `zero_all` / strict causality audits.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import GYRO_SCALE_DPS
from src.deployment.attention_controller import (
    CalibratedLogLinearFusion,
    ProductControllerConfig,
    calibrate_trigger_verify_pareto,
    compute_event_switch_metrics,
    rollout_product_controller,
    simulate_asymmetric_gain_trajectory,
)
from src.models.causal_dualpath_switch_aad import extract_causal_multiband_64hz
from src.models.transition_evidence_net import (
    TEN_FEATURE_DIM,
    build_ten_features,
    make_raw_64hz_spliced_trials,
    stitch_continuous_30s_trials,
)
from src.models.v3_unified_multimodal import (
    _F_IDX,
    _S_IDX,
    V3_EEG_FEAT_INDICES,
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
)
from src.preprocessing.candidate_relative_geometry import extract_headset_gaze_unit_vectors

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")
s104 = importlib.import_module("scripts.104_exp05_transition_suite")
s105 = importlib.import_module("scripts.105_exp06_switching_ablation")
s109 = importlib.import_module("scripts.109_product_multimodal_switch_eval")


def _summarize_arm_per_subject(
    st_p: np.ndarray,
    st_s: np.ndarray,
    st_u: np.ndarray,
    sw_p: np.ndarray,
    sw_s: np.ndarray,
    sw_u: np.ndarray,
    y_st: np.ndarray,
    y_post: np.ndarray,
    h_sw: np.ndarray,
    s_te: np.ndarray,
    ms_per_hop: float,
    seed: int = 42,
) -> dict[str, Any]:
    m = compute_event_switch_metrics(st_p, y_st, sw_p, y_post, h_sw)
    ci_lo, ci_hi = s103._subject_bootstrap_ci(st_p, y_st, s_te, n_boot=300, seed=seed)
    g = simulate_asymmetric_gain_trajectory(sw_p, sw_s, sw_u, y_post=y_post, h_switch=h_sw, k_cand=4)
    m["steady_30s_ci95_lo"] = ci_lo
    m["steady_30s_ci95_hi"] = ci_hi
    m["rel_p50_sec"] = g["new_target_gain_release_p50_sec"]
    m["ms_per_hop"] = float(ms_per_hop)

    per_subj: dict[int, dict[str, float]] = {}
    for sid in np.unique(s_te):
        idx = np.flatnonzero(s_te == sid)
        sm = compute_event_switch_metrics(st_p[idx], y_st[idx], sw_p[idx], y_post[idx], h_sw[idx])
        per_subj[int(sid)] = {
            "steady_acc_30s": float(sm["steady_acc_30s"]),
            "debounced_events_per_hour": float(sm["debounced_events_per_hour"]),
            "miss_rate": float(sm["miss_rate"]),
        }
    m["per_subject"] = per_subj
    m["subj_30s_min"] = float(min(v["steady_acc_30s"] for v in per_subj.values())) if per_subj else 0.0
    return m


def run_exp08_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_win: np.ndarray,
    aud_win: np.ndarray,
    g_unit_win: np.ndarray,
    g_val_win: np.ndarray,
    ry_win: np.ndarray,
    ig_yaw_win: np.ndarray,
    iv_win: np.ndarray,
    win_feats_v3: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    ckpt_dir: Path,
    seeds: list[int],
    devices: list[str] | None = None,
    streams_per_gpu: int = 2,
    dp_epochs: int = 8,
    eeg_epochs: int = 6,
    ten_epochs: int = 12,
    max_folds: int | None = None,
    fast_gate: bool = False,
) -> dict[str, Any]:
    """Run EXP-08 Hazard-Aware Validation-Calibrated Product Controller evaluation."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots = [
        (d, torch.cuda.Stream(device=torch.device(d))) if d.startswith("cuda") else (d, None)
        for d in devices
        for _ in range(streams_per_gpu if d.startswith("cuda") else 1)
    ]

    eeg_mb_win, eeg_env_win = extract_causal_multiband_64hz(
        eeg_win, fs_in=64.0, decim=1, bands_hz=s109.MAESTRO_CAUSAL_BANDS_64HZ, car=False
    )
    run_count = len(splits) if max_folds is None else min(len(splits), max(1, int(max_folds)))
    oof_dev = torch.device(devices[0])
    oof_v3 = s105._build_crossfit_v3_cache(splits, win_feats_v3, y_all, subjects, trial_ids, ckpt_dir, cal_data, seeds, oof_dev)

    arm_names = (
        "armA_exp07_d",
        "armB_d_hazard_flush",
        "armC_d_cal_trigger",
        "armD_d_hazard_cal_trigger",
        "stress_emg_armD",
        "stress_gaze_dropout_armD",
    )
    fold_results: list[dict[str, Any] | None] = [None] * run_count

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fn, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(dev_str)
        t_fold0 = time.perf_counter()
        ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with ctx:
            def _load_split(split_idx: np.ndarray, is_test: bool = False) -> dict[str, np.ndarray]:
                split_trials = set(trial_ids[split_idx].tolist())
                sub_folds = [fold_id] if (is_test or len(splits) == 1) else [fid for fid, *_ in splits if fid != fold_id]
                e_st_l, e_mb_st_l, a_st_l, gu_st_l, gv_st_l, ry_st_l, ig_st_l, iv_st_l = [], [], [], [], [], [], [], []
                e_sw_l, e_mb_sw_l, a_sw_l, gu_sw_l, gv_sw_l, ry_sw_l, ig_sw_l, iv_sw_l = [], [], [], [], [], [], [], []
                p_st_l, p_sw_l, xv3_st_l, xv3_sw_l, y_l, y_pre_l, s_l, h_l = [], [], [], [], [], [], [], []
                for fid in sub_folds:
                    f_idx = oof_v3[fid]["te_idx"]
                    keep = np.ones(len(oof_v3[fid]["t"]), dtype=bool) if (is_test or len(splits) == 1) else np.isin(oof_v3[fid]["t"], list(split_trials))
                    if not np.any(keep):
                        continue
                    e30, _, _ = stitch_continuous_30s_trials(eeg_env_win, subjects, trial_ids, f_idx)
                    emb30, _, _ = stitch_continuous_30s_trials(eeg_mb_win, subjects, trial_ids, f_idx)
                    a30_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, f_idx)
                    a30 = np.ascontiguousarray(np.transpose(a30_tkm, (0, 2, 3, 1)))
                    gu30, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, f_idx)
                    gv30, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, f_idx)
                    ry30, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, f_idx)
                    ig30, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, f_idx)
                    iv30, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, f_idx)
                    xv3, _, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, f_idx)
                    part, h_sw = oof_v3[fid]["part"], oof_v3[fid]["h_sw"]
                    xv3_sw_t, _ = s100.make_raw_spliced_trajectories_no_synth(
                        torch.from_numpy(xv3[part]), torch.from_numpy(oof_v3[fid]["y"][part]),
                        torch.from_numpy(xv3), torch.from_numpy(oof_v3[fid]["y"]), torch.from_numpy(h_sw),
                    )
                    e_st_l.append(e30[keep]); e_mb_st_l.append(emb30[keep]); a_st_l.append(a30[keep])
                    gu_st_l.append(gu30[keep]); gv_st_l.append(gv30[keep]); ry_st_l.append(ry30[keep]); ig_st_l.append(ig30[keep]); iv_st_l.append(iv30[keep])
                    e_sw_l.append(make_raw_64hz_spliced_trials(e30[part], e30, h_sw)[keep])
                    e_mb_sw_l.append(make_raw_64hz_spliced_trials(emb30[part], emb30, h_sw)[keep])
                    a_sw_l.append(make_raw_64hz_spliced_trials(a30[part], a30, h_sw, time_axis=3)[keep])
                    gu_sw_l.append(make_raw_64hz_spliced_trials(gu30[part], gu30, h_sw)[keep])
                    gv_sw_l.append(make_raw_64hz_spliced_trials(gv30[part], gv30, h_sw)[keep])
                    ry_sw_l.append(make_raw_64hz_spliced_trials(ry30[part], ry30, h_sw)[keep])
                    ig_sw_l.append(make_raw_64hz_spliced_trials(ig30[part], ig30, h_sw)[keep])
                    iv_sw_l.append(make_raw_64hz_spliced_trials(iv30[part], iv30, h_sw)[keep])
                    xv3_st_l.append(xv3[keep]); xv3_sw_l.append(xv3_sw_t.numpy().astype(np.float32)[keep])
                    p_st_l.append(oof_v3[fid]["p_st"][keep]); p_sw_l.append(oof_v3[fid]["p_sw"][keep])
                    y_l.append(oof_v3[fid]["y"][keep]); y_pre_l.append(oof_v3[fid]["y"][part][keep])
                    s_l.append(oof_v3[fid]["s"][keep]); h_l.append(h_sw[keep])
                return {
                    "e_st": np.concatenate(e_st_l), "emb_st": np.concatenate(e_mb_st_l), "a_st": np.concatenate(a_st_l),
                    "gu_st": np.concatenate(gu_st_l), "gv_st": np.concatenate(gv_st_l), "ry_st": np.concatenate(ry_st_l), "ig_st": np.concatenate(ig_st_l), "iv_st": np.concatenate(iv_st_l),
                    "e_sw": np.concatenate(e_sw_l), "emb_sw": np.concatenate(e_mb_sw_l), "a_sw": np.concatenate(a_sw_l),
                    "gu_sw": np.concatenate(gu_sw_l), "gv_sw": np.concatenate(gv_sw_l), "ry_sw": np.concatenate(ry_sw_l), "ig_sw": np.concatenate(ig_sw_l), "iv_sw": np.concatenate(iv_sw_l),
                    "xv3_st": np.concatenate(xv3_st_l), "xv3_sw": np.concatenate(xv3_sw_l),
                    "p_st": np.concatenate(p_st_l), "p_sw": np.concatenate(p_sw_l),
                    "y": np.concatenate(y_l), "y_pre": np.concatenate(y_pre_l), "s": np.concatenate(s_l), "h_sw": np.concatenate(h_l),
                }

            tr_b = _load_split(tr_idx, is_test=False)
            va_b = _load_split(va_idx, is_test=False)
            te_b = _load_split(te_idx, is_test=True)

            # 1) Multi-scale EEG + TEN
            aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
            aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
            ms_net = s104._train_multiscale_eeg_fold(
                eeg_win[tr_idx], aud_tr_w, y_all[tr_idx], eeg_win[va_idx], aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=(128 if dev.type == "cuda" else 8), seed=seeds[0] + fold_id,
            )
            ms_tr_st, ms_tr_sw = s104._infer_multiscale_eeg(ms_net, tr_b["e_st"], tr_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, tr_b["e_sw"], tr_b["a_sw"], dev)
            ms_va_st, ms_va_sw = s104._infer_multiscale_eeg(ms_net, va_b["e_st"], va_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, va_b["e_sw"], va_b["a_sw"], dev)
            ms_te_st, ms_te_sw = s104._infer_multiscale_eeg(ms_net, te_b["e_st"], te_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, te_b["e_sw"], te_b["a_sw"], dev)

            def _ten_tgts(b_d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
                yd_sw = np.zeros((len(b_d["y"]), 60), dtype=np.int64)
                yh_sw = np.zeros((len(b_d["y"]), 60), dtype=np.float32)
                for i in range(len(b_d["y"])):
                    h0 = int(b_d["h_sw"][i])
                    yd_sw[i, :h0] = int(b_d["y_pre"][i])
                    yd_sw[i, h0:] = int(b_d["y"][i])
                    yh_sw[i, h0 : min(60, h0 + 6)] = 1.0
                return (
                    np.concatenate([np.broadcast_to(b_d["y"][:, None], (len(b_d["y"]), 60)), yd_sw], axis=0),
                    np.concatenate([np.zeros((len(b_d["y"]), 60), dtype=np.float32), yh_sw], axis=0),
                )

            yd_tr, yh_tr = _ten_tgts(tr_b)
            yd_va, yh_va = _ten_tgts(va_b)
            f_tr = np.concatenate([
                build_ten_features(tr_b["p_st"], ms_tr_st, tr_b["gu_st"], tr_b["gv_st"], tr_b["ry_st"], tr_b["ig_st"], tr_b["iv_st"]),
                build_ten_features(tr_b["p_sw"], ms_tr_sw, tr_b["gu_sw"], tr_b["gv_sw"], tr_b["ry_sw"], tr_b["ig_sw"], tr_b["iv_sw"]),
            ], axis=0)
            f_va = np.concatenate([
                build_ten_features(va_b["p_st"], ms_va_st, va_b["gu_st"], va_b["gv_st"], va_b["ry_st"], va_b["ig_st"], va_b["iv_st"]),
                build_ten_features(va_b["p_sw"], ms_va_sw, va_b["gu_sw"], va_b["gv_sw"], va_b["ry_sw"], va_b["ig_sw"], va_b["iv_sw"]),
            ], axis=0)
            f_te_st = build_ten_features(te_b["p_st"], ms_te_st, te_b["gu_st"], te_b["gv_st"], te_b["ry_st"], te_b["ig_st"], te_b["iv_st"])
            f_te_sw = build_ten_features(te_b["p_sw"], ms_te_sw, te_b["gu_sw"], te_b["gv_sw"], te_b["ry_sw"], te_b["ig_sw"], te_b["iv_sw"])

            ten_mod = s104._train_ten_fold(f_tr, yd_tr, yh_tr, f_va, yd_va, yh_va, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{run_count} TEN trained ({time.perf_counter() - t_fold0:.1f}s)")
            with torch.no_grad():
                o_va_st = ten_mod(torch.from_numpy(f_va[: len(va_b["y"])]).to(dev))
                o_va_sw = ten_mod(torch.from_numpy(f_va[len(va_b["y"]) :]).to(dev))
                o_te_st = ten_mod(torch.from_numpy(f_te_st).to(dev))
                o_te_sw = ten_mod(torch.from_numpy(f_te_sw).to(dev))
                z_ten = float(np.max(np.abs(ten_mod(torch.zeros((2, 60, te_b["p_st"].shape[-1], TEN_FEATURE_DIM), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
            hz_va_st, q_va_st = o_va_st["hazard_prob"].cpu().numpy(), o_va_st["dest_probs"].cpu().numpy()
            hz_va_sw, q_va_sw = o_va_sw["hazard_prob"].cpu().numpy(), o_va_sw["dest_probs"].cpu().numpy()
            hz_te_st, q_te_st = o_te_st["hazard_prob"].cpu().numpy(), o_te_st["dest_probs"].cpu().numpy()
            hz_te_sw, q_te_sw = o_te_sw["hazard_prob"].cpu().numpy(), o_te_sw["dest_probs"].cpu().numpy()

            # 2) DualPath 6-ch EEG (no KinAnch!)
            aud_w_bkm = np.ascontiguousarray(np.transpose(aud_win, (0, 2, 3, 1)))
            dp_net = s109._train_maestro_dualpath_fold(
                eeg_env_win, eeg_mb_win, aud_w_bkm, y_all, tr_idx, va_idx,
                device=dev, epochs=dp_epochs, seed=seeds[0] + fold_id,
            )
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{run_count} DualPath trained ({time.perf_counter() - t_fold0:.1f}s)")
            az_t = torch.from_numpy(np.deg2rad(np.asarray(s109.MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))).to(dev)

            def _infer_dp(
                ee_np: np.ndarray,
                mm_np: np.ndarray,
                aa_np: np.ndarray,
                *,
                haz_trig: np.ndarray | None = None,
                kappa: float = 0.0,
                gru_damp: float = 0.0,
            ) -> dict[str, np.ndarray]:
                bs = 32 if dev.type == "cuda" else 4
                acc: dict[str, list[np.ndarray]] = {"aad_logits": [], "hazard_prob": [], "sqi_hop": [], "ear_eog_cue": []}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    for b0 in range(0, len(ee_np), bs):
                        hb = torch.from_numpy(haz_trig[b0 : b0 + bs]).to(dev) if haz_trig is not None else None
                        o = dp_net(
                            torch.from_numpy(ee_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(mm_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(aa_np[b0 : b0 + bs]).to(dev),
                            az_t,
                            use_sqi=True,
                            hazard_trig=hb,
                            hazard_kappa=kappa,
                            gru_damp=gru_damp,
                        )
                        for k in acc:
                            acc[k].append(o[k].float().cpu().numpy())
                out_d = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
                out_d["aad_probs"] = s101.softmax_np(out_d["aad_logits"], 1.0)
                return out_d

            # Unflushed DualPath
            dp_va_st_0 = _infer_dp(va_b["e_st"], va_b["emb_st"], va_b["a_st"])
            dp_va_sw_0 = _infer_dp(va_b["e_sw"], va_b["emb_sw"], va_b["a_sw"])
            dp_te_st_0 = _infer_dp(te_b["e_st"], te_b["emb_st"], te_b["a_st"])
            dp_te_sw_0 = _infer_dp(te_b["e_sw"], te_b["emb_sw"], te_b["a_sw"])

            # Validation-selected controlled DualPath hazard damping (not an instantaneous hard reset!)
            best_damp: tuple[float, float, float] | None = None
            best_dp_va: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None
            for hk, gd in ((0.25, 0.15), (0.45, 0.25), (0.65, 0.35)):
                d_st_v = _infer_dp(va_b["e_st"], va_b["emb_st"], va_b["a_st"], haz_trig=hz_va_st, kappa=hk, gru_damp=gd)
                d_sw_v = _infer_dp(va_b["e_sw"], va_b["emb_sw"], va_b["a_sw"], haz_trig=hz_va_sw, kappa=hk, gru_damp=gd)
                f_v = CalibratedLogLinearFusion(3).fit([va_b["p_st"], q_va_st, d_st_v["aad_probs"]], va_b["y"])
                pv_st = f_v.predict([va_b["p_st"], q_va_st, d_st_v["aad_probs"]])
                pv_sw = f_v.predict([va_b["p_sw"], q_va_sw, d_sw_v["aad_probs"]])
                # Quick argmax-proxy / 30s + post-switch speed score on val
                acc30_v = float(np.mean(np.argmax(pv_st.mean(axis=1), axis=-1) == va_b["y"]))
                sw_hits = []
                for bi in range(len(va_b["y"])):
                    h0 = int(va_b["h_sw"][bi])
                    sw_hits.append(float(np.mean(np.argmax(pv_sw[bi, h0:], axis=-1) == int(va_b["y"][bi]))))
                score_v = float(np.mean(sw_hits)) + 0.5 * acc30_v
                if best_damp is None or score_v > best_damp[0]:
                    best_damp = (score_v, hk, gd)
                    best_dp_va = (d_st_v, d_sw_v)
            assert best_damp is not None and best_dp_va is not None
            _, hk_best, gd_best = best_damp
            dp_va_st_hz, dp_va_sw_hz = best_dp_va
            dp_te_st_hz = _infer_dp(te_b["e_st"], te_b["emb_st"], te_b["a_st"], haz_trig=hz_te_st, kappa=hk_best, gru_damp=gd_best)
            dp_te_sw_hz = _infer_dp(te_b["e_sw"], te_b["emb_sw"], te_b["a_sw"], haz_trig=hz_te_sw, kappa=hk_best, gru_damp=gd_best)

            # V3 Kinematic scores & VAD
            v3_mods = []
            for sv in seeds:
                cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
                if cp.exists():
                    m = V3RichLatentUnifiedNet().to(dev)
                    m.load_state_dict(torch.load(str(cp), map_location=dev, weights_only=True))
                    m.eval()
                    v3_mods.append(m)
            temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

            def _kin_scores(x_arr: np.ndarray) -> np.ndarray:
                xk = np.array(x_arr, copy=True)
                xk[:, :, :, list(V3_EEG_FEAT_INDICES)] = 0.0
                with torch.no_grad():
                    xt = torch.from_numpy(xk).to(dev)
                    lg = np.mean([mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in v3_mods], axis=0)
                pk = s101.softmax_np(lg, temp_t)
                lpk = np.log(np.clip(pk, 1e-4, 1.0))
                return (lpk - np.mean(lpk, axis=-1, keepdims=True)).astype(np.float32)

            kin_va_st, kin_va_sw = _kin_scores(va_b["xv3_st"]), _kin_scores(va_b["xv3_sw"])
            kin_te_st, kin_te_sw = _kin_scores(te_b["xv3_st"]), _kin_scores(te_b["xv3_sw"])
            vad_va_st, vad_va_sw = s109._compute_causal_audio_vad_np(va_b["a_st"]), s109._compute_causal_audio_vad_np(va_b["a_sw"])
            vad_te_st, vad_te_sw = s109._compute_causal_audio_vad_np(te_b["a_st"]), s109._compute_causal_audio_vad_np(te_b["a_sw"])

            # 3) Fit validation-calibrated log-linear fusion (unflushed vs hazard-flushed)
            fuse_0 = CalibratedLogLinearFusion(3).fit([va_b["p_st"], q_va_st, dp_va_st_0["aad_probs"]], va_b["y"])
            fuse_hz = CalibratedLogLinearFusion(3).fit([va_b["p_st"], q_va_st, dp_va_st_hz["aad_probs"]], va_b["y"])

            p_va_st_0, p_va_sw_0 = fuse_0.predict([va_b["p_st"], q_va_st, dp_va_st_0["aad_probs"]]), fuse_0.predict([va_b["p_sw"], q_va_sw, dp_va_sw_0["aad_probs"]])
            p_te_st_0, p_te_sw_0 = fuse_0.predict([te_b["p_st"], q_te_st, dp_te_st_0["aad_probs"]]), fuse_0.predict([te_b["p_sw"], q_te_sw, dp_te_sw_0["aad_probs"]])

            p_va_st_hz, p_va_sw_hz = fuse_hz.predict([va_b["p_st"], q_va_st, dp_va_st_hz["aad_probs"]]), fuse_hz.predict([va_b["p_sw"], q_va_sw, dp_va_sw_hz["aad_probs"]])
            p_te_st_hz, p_te_sw_hz = fuse_hz.predict([te_b["p_st"], q_te_st, dp_te_st_hz["aad_probs"]]), fuse_hz.predict([te_b["p_sw"], q_te_sw, dp_te_sw_hz["aad_probs"]])

            # 4) Validation-only TriggerVerify constrained Pareto calibration (frozen before test!)
            def _pack_ctrl(p_st_arr, dp_d, kin_arr, xv3_arr, vad_arr, q_arr, hz_arr):
                return {
                    "p_steady": p_st_arr, "eeg_probs": dp_d["aad_probs"], "sqi_hop": dp_d["sqi_hop"],
                    "gaze_scores": kin_arr, "gaze_conf": xv3_arr[:, :, 0, 16], "imu_turn": xv3_arr[:, :, :, 25],
                    "vad": vad_arr, "ear_eog": dp_d["ear_eog_cue"], "ten_dest": q_arr, "ten_hazard": hz_arr,
                }

            cfg_c, val_c_rec, pareto_c = calibrate_trigger_verify_pareto(
                _pack_ctrl(p_va_st_0, dp_va_st_0, kin_va_st, va_b["xv3_st"], vad_va_st, q_va_st, hz_va_st),
                _pack_ctrl(p_va_sw_0, dp_va_sw_0, kin_va_sw, va_b["xv3_sw"], vad_va_sw, q_va_sw, hz_va_sw),
                va_b["y"], va_b["y"], va_b["h_sw"], enable_ten_suspect=True,
                fast_grid=fast_gate, max_val_trials=(240 if fast_gate else 400),
            )
            cfg_d, val_d_rec, pareto_d = calibrate_trigger_verify_pareto(
                _pack_ctrl(p_va_st_hz, dp_va_st_hz, kin_va_st, va_b["xv3_st"], vad_va_st, q_va_st, hz_va_st),
                _pack_ctrl(p_va_sw_hz, dp_va_sw_hz, kin_va_sw, va_b["xv3_sw"], vad_va_sw, q_va_sw, hz_va_sw),
                va_b["y"], va_b["y"], va_b["h_sw"], enable_ten_suspect=True,
                fast_grid=fast_gate, max_val_trials=(240 if fast_gate else 400),
            )
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{run_count} Pareto cal done ({time.perf_counter() - t_fold0:.1f}s)")

            def _eval_arm(p_st_arr, p_sw_arr, dp_st_d, dp_sw_d, cfg: ProductControllerConfig | None, *, gaze_drop: bool = False):
                gc_st = np.zeros_like(te_b["xv3_st"][:, :, 0, 16]) if gaze_drop else te_b["xv3_st"][:, :, 0, 16]
                gc_sw = np.zeros_like(te_b["xv3_sw"][:, :, 0, 16]) if gaze_drop else te_b["xv3_sw"][:, :, 0, 16]
                ks_st = np.zeros_like(kin_te_st) if gaze_drop else kin_te_st
                ks_sw = np.zeros_like(kin_te_sw) if gaze_drop else kin_te_sw
                t0_r = time.perf_counter()
                st_p, st_s, st_u = rollout_product_controller(
                    p_st_arr, eeg_probs=dp_st_d["aad_probs"], sqi_hop=dp_st_d["sqi_hop"],
                    gaze_scores=ks_st, gaze_conf=gc_st, imu_turn=te_b["xv3_st"][:, :, :, 25],
                    vad=vad_te_st, ear_eog=dp_st_d["ear_eog_cue"], ten_dest=q_te_st, ten_hazard=hz_te_st, config=cfg,
                )
                ms_hop = ((time.perf_counter() - t0_r) * 1000.0) / max(1, p_st_arr.shape[0] * p_st_arr.shape[1])
                sw_p, sw_s, sw_u = rollout_product_controller(
                    p_sw_arr, eeg_probs=dp_sw_d["aad_probs"], sqi_hop=dp_sw_d["sqi_hop"],
                    gaze_scores=ks_sw, gaze_conf=gc_sw, imu_turn=te_b["xv3_sw"][:, :, :, 25],
                    vad=vad_te_sw, ear_eog=dp_sw_d["ear_eog_cue"], ten_dest=q_te_sw, ten_hazard=hz_te_sw, config=cfg,
                )
                return _summarize_arm_per_subject(st_p, st_s, st_u, sw_p, sw_s, sw_u, te_b["y"], te_b["y"], te_b["h_sw"], te_b["s"], ms_hop, seed=seeds[0] + fold_id)

            arms: dict[str, Any] = {
                "armA_exp07_d": _eval_arm(p_te_st_0, p_te_sw_0, dp_te_st_0, dp_te_sw_0, ProductControllerConfig(enable_ten_suspect=False)),
                "armB_d_hazard_flush": _eval_arm(p_te_st_hz, p_te_sw_hz, dp_te_st_hz, dp_te_sw_hz, ProductControllerConfig(enable_ten_suspect=False)),
                "armC_d_cal_trigger": _eval_arm(p_te_st_0, p_te_sw_0, dp_te_st_0, dp_te_sw_0, cfg_c),
                "armD_d_hazard_cal_trigger": _eval_arm(p_te_st_hz, p_te_sw_hz, dp_te_st_hz, dp_te_sw_hz, cfg_d),
                "stress_gaze_dropout_armD": _eval_arm(p_te_st_hz, p_te_sw_hz, dp_te_st_hz, dp_te_sw_hz, cfg_d, gaze_drop=True),
            }

            # EMG burst stress test on Arm D
            rng_emg = np.random.default_rng(777 + fold_id)
            emg_e_st = te_b["e_st"].copy()
            emg_e_sw = te_b["e_sw"].copy()
            emg_e_st[:, 640:960, :] += rng_emg.normal(0.0, 2.5, size=(len(emg_e_st), 320, emg_e_st.shape[-1])).astype(np.float32)
            emg_e_sw[:, 640:960, :] += rng_emg.normal(0.0, 2.5, size=(len(emg_e_sw), 320, emg_e_sw.shape[-1])).astype(np.float32)
            dp_emg_st = _infer_dp(emg_e_st, te_b["emb_st"], te_b["a_st"], haz_trig=hz_te_st, kappa=hk_best, gru_damp=gd_best)
            dp_emg_sw = _infer_dp(emg_e_sw, te_b["emb_sw"], te_b["a_sw"], haz_trig=hz_te_sw, kappa=hk_best, gru_damp=gd_best)
            p_emg_st = fuse_hz.predict([te_b["p_st"], q_te_st, dp_emg_st["aad_probs"]])
            p_emg_sw = fuse_hz.predict([te_b["p_sw"], q_te_sw, dp_emg_sw["aad_probs"]])
            arms["stress_emg_armD"] = _eval_arm(p_emg_st, p_emg_sw, dp_emg_st, dp_emg_sw, cfg_d)

            # Zero-all neutrality check on calibrated Arm D controller
            z_p = np.full((2, 60, 4), 0.25, dtype=np.float32)
            z_st, _, _ = rollout_product_controller(
                z_p, eeg_probs=z_p, sqi_hop=np.zeros((2, 60), dtype=np.float32),
                gaze_scores=np.zeros((2, 60, 4), dtype=np.float32), gaze_conf=np.zeros((2, 60), dtype=np.float32),
                imu_turn=np.zeros((2, 60, 4), dtype=np.float32), vad=np.zeros((2, 60, 4), dtype=np.float32),
                ear_eog=np.zeros((2, 60, 4), dtype=np.float32), ten_dest=z_p, ten_hazard=np.zeros((2, 60), dtype=np.float32),
                config=cfg_d,
            )
            z_fa = float(np.sum(z_st[:, 1:] != z_st[:, :-1]))

            fold_results[fi] = {
                "fold_id": fold_id,
                "arms": arms,
                "hk_best": float(hk_best),
                "gd_best": float(gd_best),
                "weights_0": [round(float(x), 3) for x in fuse_0.weights],
                "weights_hz": [round(float(x), 3) for x in fuse_hz.weights],
                "val_d_selected": val_d_rec,
                "pareto_d_size": len(pareto_d),
                "pareto_d_feasible": int(sum(1 for r in pareto_d if r["feasible"])),
                "z_ten": z_ten,
                "z_fa": z_fa,
            }
            s80._log(
                f"[{regime_name.upper()}] Fold {fi + 1}/{run_count} ({dev_str}) done "
                f"({time.perf_counter() - t_fold0:.1f}s | hk={hk_best}, gd={gd_best}, w_hz={fold_results[fi]['weights_hz']})"
            )

    s80._log(f"[{regime_name.upper()}] Dispatching {run_count} fold(s) across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(run_count, slots, _fold_job)
    valid = [f for f in fold_results if f is not None]
    agg: dict[str, Any] = {}
    for aname in arm_names:
        agg[aname] = {
            k: float(np.nanmean([f["arms"][aname][k] for f in valid]))
            for k in (
                "steady_acc_30s", "steady_30s_ci95_lo", "steady_30s_ci95_hi", "subj_30s_min",
                "debounced_events_per_hour", "miss_rate", "p50_latency_sec", "rel_p50_sec",
                "expected_switch_duration_sec", "ms_per_hop",
            )
        }

    # Paired subject-level comparison: Arm D vs Arm A
    paired_deltas: list[dict[str, float]] = []
    for f in valid:
        pa = f["arms"]["armA_exp07_d"]["per_subject"]
        pd = f["arms"]["armD_d_hazard_cal_trigger"]["per_subject"]
        for sid in sorted(pa):
            if sid in pd:
                paired_deltas.append({
                    "subject": float(sid),
                    "d_30s": pd[sid]["steady_acc_30s"] - pa[sid]["steady_acc_30s"],
                    "d_fa_hr": pd[sid]["debounced_events_per_hour"] - pa[sid]["debounced_events_per_hour"],
                    "d_miss": pd[sid]["miss_rate"] - pa[sid]["miss_rate"],
                })

    return {
        "regime": regime_name,
        "arms": agg,
        "paired_subject_deltas_d_minus_a": paired_deltas,
        "folds": valid,
        "zero_all_max": float(max(f["z_ten"] + f["z_fa"] for f in valid)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-08: Hazard-Aware Validation-Calibrated Product Controller")
    ap.add_argument("--b2-npz", type=Path, required=True)
    ap.add_argument("--mh-oof", type=Path, required=True)
    ap.add_argument("--oof-npz", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--imu-npz", type=Path, required=True)
    ap.add_argument("--gaze-npz", type=Path, required=True)
    ap.add_argument("--v3-ckpt-dir", type=Path, required=True)
    ap.add_argument("--regime", choices=["loto", "loso", "both"], default="loso")
    ap.add_argument("--loso-group-size", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="42,100,2026")
    ap.add_argument("--dp-epochs", type=int, default=8)
    ap.add_argument("--eeg-epochs", type=int, default=6)
    ap.add_argument("--ten-epochs", type=int, default=12)
    ap.add_argument("--fast-gate", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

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

    g_unit_win, g_val_win = extract_headset_gaze_unit_vectors(seq_c)
    ry_win = imu_s[:, :, _S_IDX["rel_yaw_rad"]].astype(np.float32)
    ig_yaw_win = np.deg2rad(imu_f[:, :, _F_IDX["gz_corr_s"]] * float(GYRO_SCALE_DPS)).astype(np.float32)
    iv_win = ((imu_s[:, :, _S_IDX["sample_valid"]] > 0.5) & has_imu[:, None]).astype(bool)
    win_feats_v3 = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=32, validate_linear_acc=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    report: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        res = run_exp08_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win,
            g_unit_win=g_unit_win, g_val_win=g_val_win, ry_win=ry_win, ig_yaw_win=ig_yaw_win, iv_win=iv_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds,
            dp_epochs=(6 if args.fast_gate else args.dp_epochs),
            eeg_epochs=(4 if args.fast_gate else args.eeg_epochs),
            ten_epochs=(10 if args.fast_gate else args.ten_epochs),
            max_folds=(1 if args.fast_gate else None),
            fast_gate=args.fast_gate,
        )
        report["regimes"][rname] = res
        print(f"\n=== EXP-08 HAZARD-AWARE CALIBRATED CONTROLLER [{rname.upper()}, fast_gate={args.fast_gate}] (zero_all={res['zero_all_max']:.1e}) ===")
        for aname, av in res["arms"].items():
            print(
                f"  {aname:26s} | 30s={av['steady_acc_30s']:.3f}[{av['steady_30s_ci95_lo']:.2f},{av['steady_30s_ci95_hi']:.2f}] (minS={av['subj_30s_min']:.2f}) "
                f"| DebFA={av['debounced_events_per_hour']:5.1f} | Miss={100.0 * av['miss_rate']:4.1f}% "
                f"P50={av['p50_latency_sec']:4.2f}s RelP50={av['rel_p50_sec']:4.2f}s ESD={av['expected_switch_duration_sec']:4.2f}s "
                f"| {av['ms_per_hop']:.2f}ms/hop"
            )
    (args.out_dir / "exp08_hazard_controller_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved EXP-08 report ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
