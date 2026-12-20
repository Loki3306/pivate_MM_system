"""EXP-07: Controlled 5-Arm Product Decision Fusion (`V3 + TEN + DualPath + TriggerVerify`).

Evaluates the 3-layer wearable product architecture under identical 4-subject grouped LOSO
splits, identical causal preprocessing, and `KinAnch` disabled:
  - Arm A (`armA_v3_hmm`)            : Frozen V3 + DestinationAwareHMMController (no TEN)
  - Arm B (`armB_ten_hmm`)           : Frozen V3 + TEN + DestinationAwareHMMController
  - Arm C (`armC_v3_ten_trigger`)    : Calibrated(V3, TEN) + ProductTriggerVerifyController
  - Arm D (`armD_v3_ten_dp_trigger`) : Calibrated(V3, TEN, DualPath) + ProductTriggerVerifyController
  - Arm E (`armE_no_gaze`)           : Arm D with optical gaze disabled (gaze_conf=0, gaze_scores=0)

Usage:
  python -u scripts/110_exp07_product_decision_fusion.py \
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \
      --regime loso --fast-gate --out-dir /kaggle/working/v3_exp07_fusion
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
    DestinationAwareHMMController,
    ProductTriggerVerifyController,
    compute_event_switch_metrics,
    simulate_asymmetric_gain_trajectory,
)
from src.models.causal_dualpath_switch_aad import extract_causal_multiband_64hz
from src.models.transition_evidence_net import (
    TEN_FEATURE_DIM,
    PrefixCausalMultiScaleEEGNet,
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
s96 = importlib.import_module("scripts.96_unified_steady_switch_gru")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s100 = importlib.import_module("scripts.100_v3_cheatproof_ablation_audit")
s101 = importlib.import_module("scripts.101_v3_controller_eval")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")
s104 = importlib.import_module("scripts.104_exp05_transition_suite")
s105 = importlib.import_module("scripts.105_exp06_switching_ablation")
s109 = importlib.import_module("scripts.109_product_multimodal_switch_eval")


def _roll_trigger_verify(
    p_steady: np.ndarray,
    *,
    eeg_probs: np.ndarray,
    sqi_hop: np.ndarray,
    gaze_scores: np.ndarray,
    gaze_conf: np.ndarray,
    imu_turn: np.ndarray,
    vad: np.ndarray,
    ear_eog: np.ndarray,
    ten_dest: np.ndarray | None = None,
    ten_hazard: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n_tr, t_hops, k_cand = p_steady.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    states = np.empty((n_tr, t_hops), dtype=object)
    suspects = np.zeros((n_tr, t_hops), dtype=np.int64)
    t0 = time.perf_counter()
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
                ten_dest=None if ten_dest is None else ten_dest[bi, ti],
                ten_hazard=None if ten_hazard is None else float(ten_hazard[bi, ti]),
            )
            preds[bi, ti] = int(res["selected"])
            states[bi, ti] = res["state"]
            suspects[bi, ti] = int(res["suspect"])
    ms_per_hop = 1000.0 * (time.perf_counter() - t0) / max(1, n_tr * t_hops)
    return preds, states, suspects, ms_per_hop


def _roll_hmm(p_steady: np.ndarray, hazard: np.ndarray, q_dest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n_tr, t_hops, k_cand = p_steady.shape
    preds = np.zeros((n_tr, t_hops), dtype=np.int64)
    states = np.empty((n_tr, t_hops), dtype=object)
    suspects = np.zeros((n_tr, t_hops), dtype=np.int64)
    t0 = time.perf_counter()
    for bi in range(n_tr):
        c5 = DestinationAwareHMMController(k_cand=k_cand)
        for ti in range(t_hops):
            r = c5.update(p_steady[bi, ti], float(hazard[bi, ti]), q_dest[bi, ti])
            preds[bi, ti] = int(r["selected"])
            states[bi, ti] = r["state"]
            suspects[bi, ti] = int(r.get("suspect", r["selected"]))
    ms_per_hop = 1000.0 * (time.perf_counter() - t0) / max(1, n_tr * t_hops)
    return preds, states, suspects, ms_per_hop


def run_exp07_regime(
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
) -> dict[str, Any]:
    """Run controlled 5-arm EXP-07 Product Decision Fusion."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots = [(d, torch.cuda.Stream(device=torch.device(d))) if d.startswith("cuda") else (d, None) for d in devices for _ in range(streams_per_gpu if d.startswith("cuda") else 1)]

    eeg_mb_win, eeg_env_win = extract_causal_multiband_64hz(
        eeg_win, fs_in=64.0, decim=1, bands_hz=s109.MAESTRO_CAUSAL_BANDS_64HZ, car=False
    )
    run_count = len(splits) if max_folds is None else min(len(splits), max(1, int(max_folds)))
    oof_dev = torch.device(devices[0])
    oof_v3 = s105._build_crossfit_v3_cache(splits, win_feats_v3, y_all, subjects, trial_ids, ckpt_dir, cal_data, seeds, oof_dev)

    arm_names = ("armA_v3_hmm", "armB_ten_hmm", "armC_v3_ten_trigger", "armD_v3_ten_dp_trigger", "armE_no_gaze")
    fold_results: list[dict[str, Any] | None] = [None] * run_count

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fn, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(dev_str)
        t_fold0 = time.perf_counter()
        ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with ctx:
            # 1) Load cross-fit steady & spliced streams for tr, va, te
            def _load_split(split_idx: np.ndarray, is_test: bool = False):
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

            # 2) Multi-scale EEG + TEN (cross-fitted V3 inputs)
            aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
            aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
            ms_net = s104._train_multiscale_eeg_fold(
                eeg_win[tr_idx], aud_tr_w, y_all[tr_idx], eeg_win[va_idx], aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=(128 if dev.type == "cuda" else 8), seed=seeds[0] + fold_id,
            )
            ms_tr_st, ms_tr_sw = s104._infer_multiscale_eeg(ms_net, tr_b["e_st"], tr_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, tr_b["e_sw"], tr_b["a_sw"], dev)
            ms_va_st, ms_va_sw = s104._infer_multiscale_eeg(ms_net, va_b["e_st"], va_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, va_b["e_sw"], va_b["a_sw"], dev)
            ms_te_st, ms_te_sw = s104._infer_multiscale_eeg(ms_net, te_b["e_st"], te_b["a_st"], dev), s104._infer_multiscale_eeg(ms_net, te_b["e_sw"], te_b["a_sw"], dev)

            def _ten_tgts(b_d):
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
                build_ten_features(va_b["p_st"], ms_va_st, va_b["gu_va" if False else "gu_st"], va_b["gv_st"], va_b["ry_st"], va_b["ig_st"], va_b["iv_st"]),
                build_ten_features(va_b["p_sw"], ms_va_sw, va_b["gu_sw"], va_b["gv_sw"], va_b["ry_sw"], va_b["ig_sw"], va_b["iv_sw"]),
            ], axis=0)
            f_te_st = build_ten_features(te_b["p_st"], ms_te_st, te_b["gu_st"], te_b["gv_st"], te_b["ry_st"], te_b["ig_st"], te_b["iv_st"])
            f_te_sw = build_ten_features(te_b["p_sw"], ms_te_sw, te_b["gu_sw"], te_b["gv_sw"], te_b["ry_sw"], te_b["ig_sw"], te_b["iv_sw"])

            ten_mod = s104._train_ten_fold(f_tr, yd_tr, yh_tr, f_va, yd_va, yh_va, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
            with torch.no_grad():
                o_va_st = ten_mod(torch.from_numpy(f_va[: len(va_b["y"])]).to(dev))
                o_te_st = ten_mod(torch.from_numpy(f_te_st).to(dev))
                o_te_sw = ten_mod(torch.from_numpy(f_te_sw).to(dev))
                z_ten = float(np.max(np.abs(ten_mod(torch.zeros((2, 60, te_b["p_st"].shape[-1], TEN_FEATURE_DIM), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
            q_va_st = o_va_st["dest_probs"].cpu().numpy()
            hz_te_st, q_te_st = o_te_st["hazard_prob"].cpu().numpy(), o_te_st["dest_probs"].cpu().numpy()
            hz_te_sw, q_te_sw = o_te_sw["hazard_prob"].cpu().numpy(), o_te_sw["dest_probs"].cpu().numpy()

            # 3) DualPath 6-ch EEG (no KinAnch!)
            aud_w_bkm = np.ascontiguousarray(np.transpose(aud_win, (0, 2, 3, 1)))
            dp_net = s109._train_maestro_dualpath_fold(
                eeg_env_win, eeg_mb_win, aud_w_bkm, y_all, tr_idx, va_idx,
                device=dev, epochs=dp_epochs, seed=seeds[0] + fold_id,
            )
            az_t = torch.from_numpy(np.deg2rad(np.asarray(s109.MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))).to(dev)

            def _infer_dp(ee_np: np.ndarray, mm_np: np.ndarray, aa_np: np.ndarray) -> dict[str, np.ndarray]:
                bs = 32 if dev.type == "cuda" else 4
                acc: dict[str, list[np.ndarray]] = {"aad_logits": [], "hazard_prob": [], "sqi_hop": [], "ear_eog_cue": []}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    for b0 in range(0, len(ee_np), bs):
                        o = dp_net(
                            torch.from_numpy(ee_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(mm_np[b0 : b0 + bs]).to(dev),
                            torch.from_numpy(aa_np[b0 : b0 + bs]).to(dev),
                            az_t,
                            use_sqi=True,
                        )
                        for k in acc:
                            acc[k].append(o[k].float().cpu().numpy())
                out_d = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
                out_d["aad_probs"] = s101.softmax_np(out_d["aad_logits"], 1.0)
                return out_d

            dp_va_st = _infer_dp(va_b["e_st"], va_b["emb_st"], va_b["a_st"])
            dp_te_st = _infer_dp(te_b["e_st"], te_b["emb_st"], te_b["a_st"])
            dp_te_sw = _infer_dp(te_b["e_sw"], te_b["emb_sw"], te_b["a_sw"])

            # 4) Validation-calibrated log-linear fusion (fitted strictly on held-out val subjects!)
            fuse_cd = CalibratedLogLinearFusion(2).fit([va_b["p_st"], q_va_st], va_b["y"])
            fuse_de = CalibratedLogLinearFusion(3).fit([va_b["p_st"], q_va_st, dp_va_st["aad_probs"]], va_b["y"])

            p_c_st, p_c_sw = fuse_cd.predict([te_b["p_st"], q_te_st]), fuse_cd.predict([te_b["p_sw"], q_te_sw])
            p_d_st, p_d_sw = fuse_de.predict([te_b["p_st"], q_te_st, dp_te_st["aad_probs"]]), fuse_de.predict([te_b["p_sw"], q_te_sw, dp_te_sw["aad_probs"]])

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

            kin_st, kin_sw = _kin_scores(te_b["xv3_st"]), _kin_scores(te_b["xv3_sw"])
            vad_st = s109._compute_causal_audio_vad_np(te_b["a_st"])
            vad_sw = s109._compute_causal_audio_vad_np(te_b["a_sw"])

            # 5) Roll out all 5 arms cleanly
            a_st, a_st_s, a_st_u, a_ms = _roll_hmm(te_b["p_st"], np.full_like(hz_te_st, 0.05), te_b["p_st"])
            a_sw, a_sw_s, a_sw_u, _ = _roll_hmm(te_b["p_sw"], np.full_like(hz_te_sw, 0.05), te_b["p_sw"])

            b_st, b_st_s, b_st_u, b_ms = _roll_hmm(te_b["p_st"], hz_te_st, q_te_st)
            b_sw, b_sw_s, b_sw_u, _ = _roll_hmm(te_b["p_sw"], hz_te_sw, q_te_sw)

            c_st, c_st_s, c_st_u, c_ms = _roll_trigger_verify(
                p_c_st, eeg_probs=te_b["p_st"], sqi_hop=dp_te_st["sqi_hop"],
                gaze_scores=kin_st, gaze_conf=te_b["xv3_st"][:, :, 0, 16], imu_turn=te_b["xv3_st"][:, :, :, 25],
                vad=vad_st, ear_eog=dp_te_st["ear_eog_cue"], ten_dest=q_te_st, ten_hazard=hz_te_st,
            )
            c_sw, c_sw_s, c_sw_u, _ = _roll_trigger_verify(
                p_c_sw, eeg_probs=te_b["p_sw"], sqi_hop=dp_te_sw["sqi_hop"],
                gaze_scores=kin_sw, gaze_conf=te_b["xv3_sw"][:, :, 0, 16], imu_turn=te_b["xv3_sw"][:, :, :, 25],
                vad=vad_sw, ear_eog=dp_te_sw["ear_eog_cue"], ten_dest=q_te_sw, ten_hazard=hz_te_sw,
            )

            d_st, d_st_s, d_st_u, d_ms = _roll_trigger_verify(
                p_d_st, eeg_probs=dp_te_st["aad_probs"], sqi_hop=dp_te_st["sqi_hop"],
                gaze_scores=kin_st, gaze_conf=te_b["xv3_st"][:, :, 0, 16], imu_turn=te_b["xv3_st"][:, :, :, 25],
                vad=vad_st, ear_eog=dp_te_st["ear_eog_cue"], ten_dest=q_te_st, ten_hazard=hz_te_st,
            )
            d_sw, d_sw_s, d_sw_u, _ = _roll_trigger_verify(
                p_d_sw, eeg_probs=dp_te_sw["aad_probs"], sqi_hop=dp_te_sw["sqi_hop"],
                gaze_scores=kin_sw, gaze_conf=te_b["xv3_sw"][:, :, 0, 16], imu_turn=te_b["xv3_sw"][:, :, :, 25],
                vad=vad_sw, ear_eog=dp_te_sw["ear_eog_cue"], ten_dest=q_te_sw, ten_hazard=hz_te_sw,
            )

            # Arm E: Gaze disabled
            zero_g_st = np.zeros_like(kin_st)
            zero_g_sw = np.zeros_like(kin_sw)
            zero_gc_st = np.zeros_like(te_b["xv3_st"][:, :, 0, 16])
            zero_gc_sw = np.zeros_like(te_b["xv3_sw"][:, :, 0, 16])
            e_st, e_st_s, e_st_u, e_ms = _roll_trigger_verify(
                p_d_st, eeg_probs=dp_te_st["aad_probs"], sqi_hop=dp_te_st["sqi_hop"],
                gaze_scores=zero_g_st, gaze_conf=zero_gc_st, imu_turn=te_b["xv3_st"][:, :, :, 25],
                vad=vad_st, ear_eog=dp_te_st["ear_eog_cue"], ten_dest=q_te_st, ten_hazard=hz_te_st,
            )
            e_sw, e_sw_s, e_sw_u, _ = _roll_trigger_verify(
                p_d_sw, eeg_probs=dp_te_sw["aad_probs"], sqi_hop=dp_te_sw["sqi_hop"],
                gaze_scores=zero_g_sw, gaze_conf=zero_gc_sw, imu_turn=te_b["xv3_sw"][:, :, :, 25],
                vad=vad_sw, ear_eog=dp_te_sw["ear_eog_cue"], ten_dest=q_te_sw, ten_hazard=hz_te_sw,
            )

            if dev.type == "cuda" and stream_obj is not None:
                stream_obj.synchronize()

            fold_results[fi] = {
                "arms": {
                    "armA_v3_hmm": {"st": a_st, "sw": a_sw, "sw_s": a_sw_s, "sw_u": a_sw_u, "ms": a_ms},
                    "armB_ten_hmm": {"st": b_st, "sw": b_sw, "sw_s": b_sw_s, "sw_u": b_sw_u, "ms": b_ms},
                    "armC_v3_ten_trigger": {"st": c_st, "sw": c_sw, "sw_s": c_sw_s, "sw_u": c_sw_u, "ms": c_ms},
                    "armD_v3_ten_dp_trigger": {"st": d_st, "sw": d_sw, "sw_s": d_sw_s, "sw_u": d_sw_u, "ms": d_ms},
                    "armE_no_gaze": {"st": e_st, "sw": e_sw, "sw_s": e_sw_s, "sw_u": e_sw_u, "ms": e_ms},
                },
                "zero_spread": z_ten,
                "fuse_de_w": fuse_de.weights.tolist(),
                "y_te": te_b["y"], "s_te": te_b["s"], "h_te_sw": te_b["h_sw"],
            }
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{run_count} ({dev_str}) done ({time.perf_counter() - t_fold0:.1f}s | w={np.round(fuse_de.weights, 2).tolist()})")

    s80._log(f"[{regime_name.upper()}] Dispatching {run_count} fold(s) across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(run_count, slots, _fold_job)

    y_te_cat = np.concatenate([fr["y_te"] for fr in fold_results if fr is not None])
    s_te_cat = np.concatenate([fr["s_te"] for fr in fold_results if fr is not None])
    h_sw_cat = np.concatenate([fr["h_te_sw"] for fr in fold_results if fr is not None])
    zero_spread = max(fr["zero_spread"] for fr in fold_results if fr is not None)
    k_cand = int(win_feats_v3.shape[2])

    summary: dict[str, Any] = {"zero_all_max_spread": zero_spread, "arms": {}}
    for aname in arm_names:
        st_arr = np.concatenate([fr["arms"][aname]["st"] for fr in fold_results if fr is not None], axis=0)
        sw_arr = np.concatenate([fr["arms"][aname]["sw"] for fr in fold_results if fr is not None], axis=0)
        sw_s = np.concatenate([fr["arms"][aname]["sw_s"] for fr in fold_results if fr is not None], axis=0)
        sw_u = np.concatenate([fr["arms"][aname]["sw_u"] for fr in fold_results if fr is not None], axis=0)
        m = compute_event_switch_metrics(st_arr, y_te_cat, sw_arr, y_te_cat, h_sw_cat)
        ci_lo, ci_hi = s103._subject_bootstrap_ci(st_arr, y_te_cat, s_te_cat, n_boot=500, seed=seeds[0])
        g_asym = simulate_asymmetric_gain_trajectory(sw_arr, sw_s, sw_u, y_post=y_te_cat, h_switch=h_sw_cat, k_cand=k_cand)
        subj_accs = []
        for sid in np.unique(s_te_cat):
            sm = s_te_cat == sid
            subj_accs.append(float(np.mean([np.bincount(st_arr[sm][i], minlength=k_cand).argmax() == int(y_te_cat[sm][i]) for i in range(int(np.sum(sm)))])))
        m["steady_30s_ci95_lo"] = ci_lo
        m["steady_30s_ci95_hi"] = ci_hi
        m["min_subject_acc"] = float(min(subj_accs)) if subj_accs else 0.0
        m["new_target_gain_release_p50_sec"] = g_asym["new_target_gain_release_p50_sec"]
        m["mean_update_ms_per_hop"] = float(np.mean([fr["arms"][aname]["ms"] for fr in fold_results if fr is not None]))
        summary["arms"][aname] = m
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-07 Product Decision Fusion")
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
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_exp07_fusion")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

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
    report: dict[str, Any] = {"seeds": seeds, "fast_gate": bool(args.fast_gate), "regimes": {}}

    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        res = run_exp07_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win,
            g_unit_win=g_unit_win, g_val_win=g_val_win, ry_win=ry_win, ig_yaw_win=ig_yaw_win, iv_win=iv_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds, devices=devices, streams_per_gpu=2,
            max_folds=(1 if args.fast_gate else None),
        )
        report["regimes"][rname] = res
        print(f"\n=== EXP-07 PRODUCT DECISION FUSION [{rname.upper()}, fast_gate={args.fast_gate}] (zero_all={res['zero_all_max_spread']:.1e}) ===")
        for aname, av in res["arms"].items():
            print(
                f"  {aname:23s} | 30s={av['steady_acc_30s']:.3f}[{av['steady_30s_ci95_lo']:.2f},{av['steady_30s_ci95_hi']:.2f}] (minS={av['min_subject_acc']:.2f}) "
                f"| DebFA={av['debounced_events_per_hour']:5.1f} | Miss={av['miss_rate']*100:4.1f}% P50={av['p50_latency_sec']:4.2f}s RelP50={av['new_target_gain_release_p50_sec']:4.2f}s ESD={av['expected_switch_duration_sec']:4.2f}s "
                f"| {av['mean_update_ms_per_hop']:.2f}ms/hop"
            )
        (args.out_dir / "exp07_product_fusion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    s80._log(f"Saved EXP-07 report ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
