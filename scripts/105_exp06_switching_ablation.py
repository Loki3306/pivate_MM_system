"""EXP-06: Factorized Real-Time Switching Ablation (Carta Alpha-Drop + 3-Phase CRF + Distilled Causal EEG + SPRT Asymmetric Gain).

Runs strictly controlled one-factor-at-a-time ablations over frozen calibrated V3
(`v3_steady_exp01_v2`) across all available GPUs (`s88._run_jobs_dynamic` + CUDA streams):
  1. `arm1_v3_ten_base`      : 16-dim TEN + 5-state HMM (EXP-05D baseline)
  2. `arm2_alpha_crf_3phase` : + 18-dim TEN (8-12 Hz alpha drop + 1s/10s KL) + 3-phase Carta ramp + 2-state CRF
  3. `arm3_whiten_distill`   : + causal_whiten_batch_64hz + V2 ea_640 KL distillation on PrefixCausalMultiScaleEEGNet
  4. `arm4_sprt_asym_gain`   : + SPRT log-likelihood accumulator + Asymmetric Dual-Stage Gain Controller

Usage:
  python -u scripts/105_exp06_switching_ablation.py \
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \
      --v3-ckpt-dir /kaggle/working/v3_steady_exp01_v2/checkpoints \
      --regime both --out-dir /kaggle/working/v3_exp06_switching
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

from src.data.imu_sequence_builder import GYRO_SCALE_DPS
from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    compute_event_switch_metrics,
    simulate_asymmetric_gain_trajectory,
    simulate_gain_trajectory,
)
from src.deployment.subject_calibration import causal_whiten_batch_64hz
from src.models.transition_evidence_net import (
    TEN_FEATURE_DIM,
    TEN_V2_FEATURE_DIM,
    PrefixCausalMultiScaleEEGNet,
    TransitionEvidenceNet,
    build_ten_features,
    build_ten_features_v2,
    build_three_phase_dest_targets,
    compute_ten_loss,
    compute_ten_loss_v2,
    make_raw_64hz_spliced_trials,
    stitch_continuous_30s_trials,
)
from src.models.v3_unified_multimodal import (
    _F_IDX,
    _S_IDX,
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


def _train_distilled_multiscale_eeg(
    eeg_tr: np.ndarray,
    aud_tr: np.ndarray,
    y_tr: np.ndarray,
    ea640_tr: np.ndarray,
    eeg_va: np.ndarray,
    aud_va: np.ndarray,
    y_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 128,
    lambda_distill: float = 0.5,
    distill_temp: float = 1.5,
    seed: int = 42,
) -> PrefixCausalMultiScaleEEGNet:
    """Train PrefixCausalMultiScaleEEGNet with V2 ea_640 KL distillation on 10s horizon."""
    torch.manual_seed(int(seed))
    model = PrefixCausalMultiScaleEEGNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    eeg_tr_t = torch.from_numpy(eeg_tr).to(device=device, dtype=torch.float32)
    aud_tr_t = torch.from_numpy(aud_tr).to(device=device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
    tea_tr_t = torch.from_numpy(ea640_tr).to(device=device, dtype=torch.float32)

    eeg_va_t = torch.from_numpy(eeg_va).to(device=device, dtype=torch.float32)
    aud_va_t = torch.from_numpy(aud_va).to(device=device, dtype=torch.float32)
    y_va_t = torch.from_numpy(y_va).to(device=device, dtype=torch.long)

    best_loss = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    n_tr = eeg_tr_t.shape[0]
    k_cand = aud_tr_t.shape[1]
    gen = torch.Generator(device=device).manual_seed(int(seed))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_horizons = (64, 128, 320, 640)
    temp_d = float(distill_temp)

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s0 in range(0, n_tr, int(batch_size)):
            b = perm[s0 : s0 + int(batch_size)]
            bsz = int(b.numel())
            slot_perm = torch.argsort(torch.rand((bsz, k_cand), generator=gen, device=device), dim=1)
            inv_perm = torch.argsort(slot_perm, dim=1)
            ab_p = torch.gather(aud_tr_t[b], 1, slot_perm.view(bsz, k_cand, 1, 1).expand(-1, -1, aud_tr_t.shape[2], aud_tr_t.shape[3]))
            yp = inv_perm[torch.arange(bsz, device=device), y_tr_t[b]]
            tea_p = torch.gather(tea_tr_t[b], 1, slot_perm)

            opt.zero_grad(set_to_none=True)
            sel_hops = [5, 11, 19] if eeg_tr_t.shape[1] <= 640 else [8, 18, 30, 45, 55]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                h_sel = model.forward_all_hops(eeg_tr_t[b], ab_p, hops_to_eval=sel_hops, horizons_64hz=train_horizons)
                yb = yp.unsqueeze(1).unsqueeze(-1).expand(-1, h_sel.shape[1], h_sel.shape[3])
                loss_ce = F.cross_entropy(h_sel.float().permute(0, 1, 3, 2).reshape(-1, k_cand), yb.reshape(-1))
                # Distill final 10s horizon logits against V2 teacher
                stu_10s = h_sel[:, -1, :, -1].float()
                p_tea = F.softmax(tea_p / temp_d, dim=-1)
                loss_kl = F.kl_div(F.log_softmax(stu_10s / temp_d, dim=-1), p_tea, reduction="batchmean") * (temp_d * temp_d)
                loss = loss_ce + float(lambda_distill) * loss_kl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            va_hops = [5, 11, 19] if eeg_va_t.shape[1] <= 640 else [15, 25, 35, 45, 55]
            va_mh = [
                model.forward_all_hops(
                    eeg_va_t[s0 : s0 + int(batch_size)], aud_va_t[s0 : s0 + int(batch_size)],
                    hops_to_eval=va_hops, horizons_64hz=train_horizons,
                )
                for s0 in range(0, eeg_va_t.shape[0], int(batch_size))
            ]
            va_cat = torch.cat(va_mh, dim=0)
            yv = y_va_t.unsqueeze(1).unsqueeze(-1).expand(-1, va_cat.shape[1], va_cat.shape[3])
            vl = float(F.cross_entropy(va_cat.float().permute(0, 1, 3, 2).reshape(-1, k_cand), yv.reshape(-1)).item())
            sch.step(vl)
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _train_ten_v2_fold(
    f_tr: np.ndarray,
    y_dest_soft_tr: np.ndarray,
    y_haz_tr: np.ndarray,
    f_va: np.ndarray,
    y_dest_soft_va: np.ndarray,
    y_haz_va: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 128,
    seed: int = 42,
) -> TransitionEvidenceNet:
    torch.manual_seed(int(seed))
    model = TransitionEvidenceNet(in_dim=int(f_tr.shape[-1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    xtr = torch.from_numpy(f_tr).to(device=device, dtype=torch.float32)
    ydtr = torch.from_numpy(y_dest_soft_tr).to(device=device, dtype=torch.float32)
    yhtr = torch.from_numpy(y_haz_tr).to(device=device, dtype=torch.float32)
    xva = torch.from_numpy(f_va).to(device=device, dtype=torch.float32)
    ydva = torch.from_numpy(y_dest_soft_va).to(device=device, dtype=torch.float32)
    yhva = torch.from_numpy(y_haz_va).to(device=device, dtype=torch.float32)

    best_loss = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=device).manual_seed(int(seed))
    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(xtr.shape[0], generator=gen, device=device)
        for s0 in range(0, xtr.shape[0], int(batch_size)):
            b = perm[s0 : s0 + int(batch_size)]
            xb = xtr[b].clone()
            drop_r = torch.rand((xb.shape[0], 3), generator=gen, device=device)
            if bool((drop_r[:, 0] < 0.15).any()):
                xb[drop_r[:, 0] < 0.15, :, :, 0:12] = 0.0
            if bool((drop_r[:, 1] < 0.15).any()):
                xb[drop_r[:, 1] < 0.15, :, :, 12:14] = 0.0
            if bool((drop_r[:, 2] < 0.15).any()):
                xb[drop_r[:, 2] < 0.15, :, :, 14:15] = 0.0
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = compute_ten_loss_v2(out, ydtr[b], yhtr[b], model.crf_trans)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(compute_ten_loss_v2(model(xva), ydva, yhva, model.crf_trans).item())
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model


def _roll_5state_full(
    ps_arr: np.ndarray,
    hz_arr: np.ndarray,
    q_arr: np.ndarray,
    *,
    use_sprt: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, t_hops, k_cand = ps_arr.shape
    preds = np.zeros((bsz, t_hops), dtype=np.int64)
    states = np.empty((bsz, t_hops), dtype=object)
    suspects = np.zeros((bsz, t_hops), dtype=np.int64)
    for bi in range(bsz):
        c5 = DestinationAwareHMMController(k_cand=k_cand, use_sprt=use_sprt)
        for ti in range(t_hops):
            res = c5.update(ps_arr[bi, ti], float(hz_arr[bi, ti]), q_arr[bi, ti])
            preds[bi, ti] = int(res["selected"])
            states[bi, ti] = res["state"]
            suspects[bi, ti] = int(res.get("suspect", res["selected"]))
    return preds, states, suspects


def run_exp06_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_win: np.ndarray,
    aud_win: np.ndarray,
    ea640_win: np.ndarray,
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
    eeg_epochs: int = 20,
    ten_epochs: int = 16,
) -> dict[str, Any]:
    """Run controlled one-factor-at-a-time EXP-06 switching ablation."""
    cal_path = ckpt_dir / "v3_calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")).get("folds", {}) if cal_path.exists() else {}

    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            for _ in range(max(1, int(streams_per_gpu))):
                slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    arm_names = ("arm1_v3_ten_base", "arm2_alpha_crf_3phase", "arm3_whiten_distill", "arm4_sprt_asym_gain")
    fold_results: list[dict[str, Any] | None] = [None] * len(splits)

    def _fold_job(fi: int, dev_str: str, stream_obj: Any) -> None:
        fold_id, _fname, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(dev_str)
        t_fold0 = time.perf_counter()
        stream_ctx = torch.cuda.stream(stream_obj) if (dev.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
        with stream_ctx:
            eeg_tr, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, tr_idx)
            aud_tr_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, tr_idx)
            aud_tr = np.ascontiguousarray(np.transpose(aud_tr_tkm, (0, 2, 3, 1)))
            eeg_va, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, va_idx)
            aud_va_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, va_idx)
            aud_va = np.ascontiguousarray(np.transpose(aud_va_tkm, (0, 2, 3, 1)))
            eeg_te, _, _ = stitch_continuous_30s_trials(eeg_win, subjects, trial_ids, te_idx)
            aud_te_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, te_idx)
            aud_te = np.ascontiguousarray(np.transpose(aud_te_tkm, (0, 2, 3, 1)))

            gu_tr, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, tr_idx)
            gv_tr, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, tr_idx)
            ry_tr, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, tr_idx)
            ig_tr, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, tr_idx)
            iv_tr, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, tr_idx)

            gu_va, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, va_idx)
            gv_va, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, va_idx)
            ry_va, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, va_idx)
            ig_va, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, va_idx)
            iv_va, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, va_idx)

            gu_te, _, _ = stitch_continuous_30s_trials(g_unit_win, subjects, trial_ids, te_idx)
            gv_te, _, _ = stitch_continuous_30s_trials(g_val_win, subjects, trial_ids, te_idx)
            ry_te, _, _ = stitch_continuous_30s_trials(ry_win, subjects, trial_ids, te_idx)
            ig_te, _, _ = stitch_continuous_30s_trials(ig_yaw_win, subjects, trial_ids, te_idx)
            iv_te, _, _ = stitch_continuous_30s_trials(iv_win, subjects, trial_ids, te_idx)

            x_tr_v3, y_tr, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, tr_idx)
            x_va_v3, y_va, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, va_idx)
            x_te_v3, y_te, s_te, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, te_idx)

            v3_models: list[V3RichLatentUnifiedNet] = []
            for sv in seeds:
                cp = ckpt_dir / f"v3_unified_s{sv}_fold{fold_id}.pt"
                m = V3RichLatentUnifiedNet().to(dev)
                m.load_state_dict(torch.load(str(cp), map_location=dev, weights_only=True))
                m.eval()
                v3_models.append(m)
            temp_t = float(cal_data.get(str(fold_id), {}).get("mean_T", 1.0))

            def _infer_v3(x_arr: np.ndarray) -> np.ndarray:
                chunks = []
                with torch.no_grad():
                    for b0 in range(0, len(x_arr), 256):
                        xt = torch.from_numpy(x_arr[b0 : b0 + 256]).to(device=dev, dtype=torch.float32)
                        chunks.append(np.mean([mod.forward_sequence(xt)["logits"].float().cpu().numpy() for mod in v3_models], axis=0))
                return np.concatenate(chunks, axis=0)

            def _splice_bundle(x_v3_a: np.ndarray, y_a: np.ndarray, e_a: np.ndarray, a_a: np.ndarray, gu_a: np.ndarray, gv_a: np.ndarray, ry_a: np.ndarray, ig_a: np.ndarray, iv_a: np.ndarray, seed_s: int):
                yt_t = torch.from_numpy(y_a)
                part = s96._make_partner(yt_t).numpy()
                g = torch.Generator().manual_seed(int(seed_s))
                h_sw_t, _ = s96.sample_switch_params(len(y_a), device=torch.device("cpu"), generator=g)
                h_sw = h_sw_t.numpy().astype(np.int64)
                x_v3_sw, _ = s100.make_raw_spliced_trajectories_no_synth(
                    torch.from_numpy(x_v3_a[part]), yt_t[part], torch.from_numpy(x_v3_a), yt_t, h_sw_t
                )
                return (
                    x_v3_sw.numpy().astype(np.float32),
                    make_raw_64hz_spliced_trials(e_a[part], e_a, h_sw),
                    make_raw_64hz_spliced_trials(a_a[part], a_a, h_sw, time_axis=3),
                    make_raw_64hz_spliced_trials(gu_a[part], gu_a, h_sw),
                    make_raw_64hz_spliced_trials(gv_a[part], gv_a, h_sw),
                    make_raw_64hz_spliced_trials(ry_a[part], ry_a, h_sw),
                    make_raw_64hz_spliced_trials(ig_a[part], ig_a, h_sw),
                    make_raw_64hz_spliced_trials(iv_a[part], iv_a, h_sw),
                    h_sw,
                )

            xv3_tr_sw, eeg_tr_sw, aud_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw, h_tr_sw = _splice_bundle(
                x_tr_v3, y_tr, eeg_tr, aud_tr, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr, 1000 + fold_id
            )
            xv3_va_sw, eeg_va_sw, aud_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw, h_va_sw = _splice_bundle(
                x_va_v3, y_va, eeg_va, aud_va, gu_va, gv_va, ry_va, ig_va, iv_va, 2000 + fold_id
            )
            xv3_te_sw, eeg_te_sw, aud_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw, h_te_sw = _splice_bundle(
                x_te_v3, y_te, eeg_te, aud_te, gu_te, gv_te, ry_te, ig_te, iv_te, 20260 + seeds[0] % 97
            )

            p_tr_st, p_tr_sw = s101.softmax_np(_infer_v3(x_tr_v3), temp_t), s101.softmax_np(_infer_v3(xv3_tr_sw), temp_t)
            p_va_st, p_va_sw = s101.softmax_np(_infer_v3(x_va_v3), temp_t), s101.softmax_np(_infer_v3(xv3_va_sw), temp_t)
            p_te_st, p_te_sw = s101.softmax_np(_infer_v3(x_te_v3), temp_t), s101.softmax_np(_infer_v3(xv3_te_sw), temp_t)

            # 1) Base multi-scale EEG (unwhitened, non-distilled) for Arms 1 & 2
            bs_eeg = 128 if dev.type == "cuda" else 8
            aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
            aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
            ms_base = s104._train_multiscale_eeg_fold(
                eeg_win[tr_idx], aud_tr_w, y_all[tr_idx],
                eeg_win[va_idx], aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
            )
            ms_tr_st, ms_tr_sw = s104._infer_multiscale_eeg(ms_base, eeg_tr, aud_tr, dev), s104._infer_multiscale_eeg(ms_base, eeg_tr_sw, aud_tr_sw, dev)
            ms_va_st, ms_va_sw = s104._infer_multiscale_eeg(ms_base, eeg_va, aud_va, dev), s104._infer_multiscale_eeg(ms_base, eeg_va_sw, aud_va_sw, dev)
            ms_te_st, ms_te_sw = s104._infer_multiscale_eeg(ms_base, eeg_te, aud_te, dev), s104._infer_multiscale_eeg(ms_base, eeg_te_sw, aud_te_sw, dev)

            # Targets
            def _ten_targets(y_pre_a: np.ndarray, h_arr: np.ndarray, t_hops: int = 60):
                part = s96._make_partner(torch.from_numpy(y_pre_a)).numpy()
                y_pre = y_pre_a[part]
                yd = np.zeros((len(y_pre_a), t_hops), dtype=np.int64)
                yh = np.zeros((len(y_pre_a), t_hops), dtype=np.float32)
                for i in range(len(y_pre_a)):
                    h0 = int(h_arr[i])
                    yd[i, :h0] = int(y_pre[i])
                    yd[i, h0:] = int(y_pre_a[i])
                    yh[i, h0 : min(t_hops, h0 + 6)] = 1.0
                soft_sw = build_three_phase_dest_targets(y_pre, y_pre_a, h_arr, n_hops=t_hops, k_cand=p_te_st.shape[-1], overlap_hops=6)
                return yd, yh, soft_sw

            yd_tr_sw, yh_tr_sw, soft_tr_sw = _ten_targets(y_tr, h_tr_sw)
            yd_va_sw, yh_va_sw, soft_va_sw = _ten_targets(y_va, h_va_sw)
            k_cand = p_te_st.shape[-1]
            soft_tr_st = np.broadcast_to(np.eye(k_cand, dtype=np.float32)[y_tr][:, None, :], (len(y_tr), 60, k_cand)).copy()
            soft_va_st = np.broadcast_to(np.eye(k_cand, dtype=np.float32)[y_va][:, None, :], (len(y_va), 60, k_cand)).copy()

            yd_tr_all = np.concatenate([np.broadcast_to(y_tr[:, None], (len(y_tr), 60)), yd_tr_sw], axis=0)
            yh_tr_all = np.concatenate([np.zeros((len(y_tr), 60), dtype=np.float32), yh_tr_sw], axis=0)
            yd_va_all = np.concatenate([np.broadcast_to(y_va[:, None], (len(y_va), 60)), yd_va_sw], axis=0)
            yh_va_all = np.concatenate([np.zeros((len(y_va), 60), dtype=np.float32), yh_va_sw], axis=0)
            soft_tr_all = np.concatenate([soft_tr_st, soft_tr_sw], axis=0)
            soft_va_all = np.concatenate([soft_va_st, soft_va_sw], axis=0)

            # ARM 1: 16-dim TEN baseline
            ten16_tr = np.concatenate([
                build_ten_features(p_tr_st, ms_tr_st, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr),
                build_ten_features(p_tr_sw, ms_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw),
            ], axis=0)
            ten16_va = np.concatenate([
                build_ten_features(p_va_st, ms_va_st, gu_va, gv_va, ry_va, ig_va, iv_va),
                build_ten_features(p_va_sw, ms_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw),
            ], axis=0)
            ten16_te_st = build_ten_features(p_te_st, ms_te_st, gu_te, gv_te, ry_te, ig_te, iv_te)
            ten16_te_sw = build_ten_features(p_te_sw, ms_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw)

            m_arm1 = s104._train_ten_fold(ten16_tr, yd_tr_all, yh_tr_all, ten16_va, yd_va_all, yh_va_all, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
            with torch.no_grad():
                z1 = float(np.max(np.abs(m_arm1(torch.zeros((2, 60, k_cand, TEN_FEATURE_DIM), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
                o1_st = m_arm1(torch.from_numpy(ten16_te_st).to(dev))
                o1_sw = m_arm1(torch.from_numpy(ten16_te_sw).to(dev))
            arm1_st, arm1_st_s, arm1_st_u = _roll_5state_full(p_te_st, o1_st["hazard_prob"].cpu().numpy(), o1_st["dest_probs"].cpu().numpy(), use_sprt=False)
            arm1_sw, arm1_sw_s, arm1_sw_u = _roll_5state_full(p_te_sw, o1_sw["hazard_prob"].cpu().numpy(), o1_sw["dest_probs"].cpu().numpy(), use_sprt=False)

            # ARM 2: + Alpha-drop + 1s/10s KL (18-dim) + 3-phase Carta + 2-state CRF
            ten18_tr = np.concatenate([
                build_ten_features_v2(p_tr_st, ms_tr_st, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr, eeg_btc=eeg_tr),
                build_ten_features_v2(p_tr_sw, ms_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw, eeg_btc=eeg_tr_sw),
            ], axis=0)
            ten18_va = np.concatenate([
                build_ten_features_v2(p_va_st, ms_va_st, gu_va, gv_va, ry_va, ig_va, iv_va, eeg_btc=eeg_va),
                build_ten_features_v2(p_va_sw, ms_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw, eeg_btc=eeg_va_sw),
            ], axis=0)
            ten18_te_st = build_ten_features_v2(p_te_st, ms_te_st, gu_te, gv_te, ry_te, ig_te, iv_te, eeg_btc=eeg_te)
            ten18_te_sw = build_ten_features_v2(p_te_sw, ms_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw, eeg_btc=eeg_te_sw)

            m_arm2 = _train_ten_v2_fold(ten18_tr, soft_tr_all, yh_tr_all, ten18_va, soft_va_all, yh_va_all, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
            with torch.no_grad():
                z2 = float(np.max(np.abs(m_arm2(torch.zeros((2, 60, k_cand, TEN_V2_FEATURE_DIM), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
                o2_st = m_arm2(torch.from_numpy(ten18_te_st).to(dev))
                o2_sw = m_arm2(torch.from_numpy(ten18_te_sw).to(dev))
            arm2_st, arm2_st_s, arm2_st_u = _roll_5state_full(p_te_st, o2_st["hazard_prob"].cpu().numpy(), o2_st["dest_probs"].cpu().numpy(), use_sprt=False)
            arm2_sw, arm2_sw_s, arm2_sw_u = _roll_5state_full(p_te_sw, o2_sw["hazard_prob"].cpu().numpy(), o2_sw["dest_probs"].cpu().numpy(), use_sprt=False)

            # ARM 3: + causal_whiten_batch_64hz + V2 ea_640 KL distillation on PrefixCausalMultiScaleEEGNet
            eeg_tr_w_wh = causal_whiten_batch_64hz(eeg_win[tr_idx])
            eeg_va_w_wh = causal_whiten_batch_64hz(eeg_win[va_idx])
            ms_dist = _train_distilled_multiscale_eeg(
                eeg_tr_w_wh, aud_tr_w, y_all[tr_idx], ea640_win[tr_idx],
                eeg_va_w_wh, aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=bs_eeg, seed=seeds[0] + fold_id,
            )
            eeg_tr_wh, eeg_tr_sw_wh = causal_whiten_batch_64hz(eeg_tr), causal_whiten_batch_64hz(eeg_tr_sw)
            eeg_va_wh, eeg_va_sw_wh = causal_whiten_batch_64hz(eeg_va), causal_whiten_batch_64hz(eeg_va_sw)
            eeg_te_wh, eeg_te_sw_wh = causal_whiten_batch_64hz(eeg_te), causal_whiten_batch_64hz(eeg_te_sw)

            md_tr_st, md_tr_sw = s104._infer_multiscale_eeg(ms_dist, eeg_tr_wh, aud_tr, dev), s104._infer_multiscale_eeg(ms_dist, eeg_tr_sw_wh, aud_tr_sw, dev)
            md_va_st, md_va_sw = s104._infer_multiscale_eeg(ms_dist, eeg_va_wh, aud_va, dev), s104._infer_multiscale_eeg(ms_dist, eeg_va_sw_wh, aud_va_sw, dev)
            md_te_st, md_te_sw = s104._infer_multiscale_eeg(ms_dist, eeg_te_wh, aud_te, dev), s104._infer_multiscale_eeg(ms_dist, eeg_te_sw_wh, aud_te_sw, dev)

            ten18d_tr = np.concatenate([
                build_ten_features_v2(p_tr_st, md_tr_st, gu_tr, gv_tr, ry_tr, ig_tr, iv_tr, eeg_btc=eeg_tr_wh),
                build_ten_features_v2(p_tr_sw, md_tr_sw, gu_tr_sw, gv_tr_sw, ry_tr_sw, ig_tr_sw, iv_tr_sw, eeg_btc=eeg_tr_sw_wh),
            ], axis=0)
            ten18d_va = np.concatenate([
                build_ten_features_v2(p_va_st, md_va_st, gu_va, gv_va, ry_va, ig_va, iv_va, eeg_btc=eeg_va_wh),
                build_ten_features_v2(p_va_sw, md_va_sw, gu_va_sw, gv_va_sw, ry_va_sw, ig_va_sw, iv_va_sw, eeg_btc=eeg_va_sw_wh),
            ], axis=0)
            ten18d_te_st = build_ten_features_v2(p_te_st, md_te_st, gu_te, gv_te, ry_te, ig_te, iv_te, eeg_btc=eeg_te_wh)
            ten18d_te_sw = build_ten_features_v2(p_te_sw, md_te_sw, gu_te_sw, gv_te_sw, ry_te_sw, ig_te_sw, iv_te_sw, eeg_btc=eeg_te_sw_wh)

            m_arm3 = _train_ten_v2_fold(ten18d_tr, soft_tr_all, yh_tr_all, ten18d_va, soft_va_all, yh_va_all, device=dev, epochs=ten_epochs, batch_size=128, seed=seeds[0] + fold_id)
            with torch.no_grad():
                z3 = float(np.max(np.abs(m_arm3(torch.zeros((2, 60, k_cand, TEN_V2_FEATURE_DIM), device=dev))["dest_probs"].cpu().numpy() - 0.25)))
                o3_st = m_arm3(torch.from_numpy(ten18d_te_st).to(dev))
                o3_sw = m_arm3(torch.from_numpy(ten18d_te_sw).to(dev))
            hz3_st, q3_st = o3_st["hazard_prob"].cpu().numpy(), o3_st["dest_probs"].cpu().numpy()
            hz3_sw, q3_sw = o3_sw["hazard_prob"].cpu().numpy(), o3_sw["dest_probs"].cpu().numpy()

            arm3_st, arm3_st_s, arm3_st_u = _roll_5state_full(p_te_st, hz3_st, q3_st, use_sprt=False)
            arm3_sw, arm3_sw_s, arm3_sw_u = _roll_5state_full(p_te_sw, hz3_sw, q3_sw, use_sprt=False)

            # ARM 4: + SPRT + Asymmetric Gain Controller
            arm4_st, arm4_st_s, arm4_st_u = _roll_5state_full(p_te_st, hz3_st, q3_st, use_sprt=True)
            arm4_sw, arm4_sw_s, arm4_sw_u = _roll_5state_full(p_te_sw, hz3_sw, q3_sw, use_sprt=True)

            if dev.type == "cuda" and stream_obj is not None:
                stream_obj.synchronize()

            fold_results[fi] = {
                "arms": {
                    "arm1_v3_ten_base": {"st": arm1_st, "sw": arm1_sw, "st_s": arm1_st_s, "sw_s": arm1_sw_s, "st_u": arm1_st_u, "sw_u": arm1_sw_u},
                    "arm2_alpha_crf_3phase": {"st": arm2_st, "sw": arm2_sw, "st_s": arm2_st_s, "sw_s": arm2_sw_s, "st_u": arm2_st_u, "sw_u": arm2_sw_u},
                    "arm3_whiten_distill": {"st": arm3_st, "sw": arm3_sw, "st_s": arm3_st_s, "sw_s": arm3_sw_s, "st_u": arm3_st_u, "sw_u": arm3_sw_u},
                    "arm4_sprt_asym_gain": {"st": arm4_st, "sw": arm4_sw, "st_s": arm4_st_s, "sw_s": arm4_sw_s, "st_u": arm4_st_u, "sw_u": arm4_sw_u},
                },
                "ms_base_te_st": ms_te_st,
                "ms_dist_te_st": md_te_st,
                "zero_spread": max(z1, z2, z3),
                "y_te": y_te, "s_te": s_te, "h_te_sw": h_te_sw,
            }
            s80._log(f"[{regime_name.upper()}] Fold {fi + 1}/{len(splits)} ({dev_str}) done ({time.perf_counter() - t_fold0:.1f}s)")

    s80._log(f"[{regime_name.upper()}] Dispatching {len(splits)} folds across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(len(splits), slots, _fold_job)

    y_te_cat = np.concatenate([fr["y_te"] for fr in fold_results if fr is not None])
    s_te_cat = np.concatenate([fr["s_te"] for fr in fold_results if fr is not None])
    h_sw_cat = np.concatenate([fr["h_te_sw"] for fr in fold_results if fr is not None])
    zero_spread = max(fr["zero_spread"] for fr in fold_results if fr is not None)

    ms_base_st = np.concatenate([fr["ms_base_te_st"] for fr in fold_results if fr is not None], axis=0)
    ms_dist_st = np.concatenate([fr["ms_dist_te_st"] for fr in fold_results if fr is not None], axis=0)
    eeg_1s_base = float(np.mean(ms_base_st[:, 20:, :, 1].argmax(axis=-1) == y_te_cat[:, None]))
    eeg_10s_base = float(np.mean(ms_base_st[:, 20:, :, 4].argmax(axis=-1) == y_te_cat[:, None]))
    eeg_1s_dist = float(np.mean(ms_dist_st[:, 20:, :, 1].argmax(axis=-1) == y_te_cat[:, None]))
    eeg_10s_dist = float(np.mean(ms_dist_st[:, 20:, :, 4].argmax(axis=-1) == y_te_cat[:, None]))

    summary: dict[str, Any] = {
        "zero_all_max_spread": zero_spread,
        "eeg_steady_4w": {
            "base_1s": eeg_1s_base, "base_10s": eeg_10s_base,
            "distilled_1s": eeg_1s_dist, "distilled_10s": eeg_10s_dist,
        },
        "arms": {},
    }
    k_cand = int(ms_base_st.shape[2])
    for aname in arm_names:
        st_arr = np.concatenate([fr["arms"][aname]["st"] for fr in fold_results if fr is not None], axis=0)
        sw_arr = np.concatenate([fr["arms"][aname]["sw"] for fr in fold_results if fr is not None], axis=0)
        sw_s = np.concatenate([fr["arms"][aname]["sw_s"] for fr in fold_results if fr is not None], axis=0)
        sw_u = np.concatenate([fr["arms"][aname]["sw_u"] for fr in fold_results if fr is not None], axis=0)
        m = compute_event_switch_metrics(st_arr, y_te_cat, sw_arr, y_te_cat, h_sw_cat)
        ci_lo, ci_hi = s103._subject_bootstrap_ci(st_arr, y_te_cat, s_te_cat, n_boot=500, seed=seeds[0])
        g_sym = simulate_gain_trajectory(st_arr, k_cand=k_cand)
        g_asym = simulate_asymmetric_gain_trajectory(sw_arr, sw_s, sw_u, y_post=y_te_cat, h_switch=h_sw_cat, k_cand=k_cand)
        m["steady_30s_ci95_lo"] = ci_lo
        m["steady_30s_ci95_hi"] = ci_hi
        m["sym_step_db"] = g_sym["mean_max_channel_gain_step_db_per_hop"]
        m["asym_step_db"] = g_asym["mean_max_channel_gain_step_db_per_hop"]
        m["time_to_release_p50_sec"] = g_asym["time_to_release_p50_sec"]
        m["release_miss_rate"] = g_asym["release_miss_rate"]
        summary["arms"][aname] = m
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-06 Controlled Switching Ablation")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--v3-ckpt-dir", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="both")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--eeg-epochs", type=int, default=20)
    p.add_argument("--ten-epochs", type=int, default=16)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_exp06_switching")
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
    report: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        cdir = s100.resolve_ckpt_dir(args.v3_ckpt_dir, rname, regimes)
        s80._log(f"[{rname.upper()}] Running EXP-06 controlled switching ablation...")
        res = run_exp06_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win, ea640_win=ea_np[640],
            g_unit_win=g_unit_win, g_val_win=g_val_win, ry_win=ry_win, ig_yaw_win=ig_yaw_win, iv_win=iv_win,
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            ckpt_dir=cdir, seeds=seeds, devices=devices, streams_per_gpu=2,
            eeg_epochs=args.eeg_epochs, ten_epochs=args.ten_epochs,
        )
        report["regimes"][rname] = res
        es = res["eeg_steady_4w"]
        print(f"\n=== EXP-06 SWITCHING ABLATION [{rname.upper()}] (zero_all={res['zero_all_max_spread']:.2e} | EEG 1s/10s: {es['base_1s']:.3f}/{es['base_10s']:.3f} -> dist {es['distilled_1s']:.3f}/{es['distilled_10s']:.3f}) ===")
        for aname, av in res["arms"].items():
            print(
                f"  {aname:23s} | 30s={av['steady_30s_acc']:.3f}[{av['steady_30s_ci95_lo']:.2f},{av['steady_30s_ci95_hi']:.2f}] "
                f"| DebFA={av['debounced_fa_per_hr']:5.1f} | Miss={av['miss_rate']*100:4.1f}% P50={av['p50_latency_sec']:4.2f}s "
                f"| RelP50={av['time_to_release_p50_sec']:4.2f}s (RelMiss={av['release_miss_rate']*100:4.1f}%) | SymStep={av['sym_step_db']:.3f}"
            )

    out_json = args.out_dir / "exp06_switching_ablation.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s80._log(f"Saved EXP-06 report to {out_json} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
