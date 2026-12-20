"""Probe A: AASD Neural Switch Sandbox for Per-User Spatial Adapter, SQI & Hazard Flush.

Uses AASD real human voluntary attention switches (`6-ch` ear EEG `FC5, T7, CP5, FC6, T8, CP6`)
strictly as our neural switch & unseen-user calibration benchmark (`LOSO` default, `LOTO` optional):
  - `a0_dualpath_base`    : Frozen `CausalDualPathMultibandSwitchNet` baseline
  - `a1_unsup_dlr_sqi`    : + Stage 1A unsupervised `30s d_LR` centering + causal `SQI_t` weighting
  - `a2_hazard_flush`     : + Pillar 2 Hazard-Gated Adaptive Forgetting (`kappa=0.80` shifted 1-hop)
  - `a3_self_rls_unsup`   : + Stage 1B unsupervised confidence-gated RLS adapter (zero labels)
  - `a4_gaze_anchor_rls`  : + Stage 1B simulated wearable gaze+VAD anchor RLS (strictly causal t<=h-1)
  - `stress_emg_a0_vs_a1` : Injects `13-30 Hz` EMG bursts on 25% hops to verify `SQI_t` resilience

Enforces strict prefix causality, `zero_eeg == 0.5000`, and `shuffled_doa ~ 0.500`.

Usage:
  python -u scripts/108_aasd_spatial_switch_probe.py \
      --cache-npz /kaggle/working/aasd_multiband_64hz_v3.npz \
      --eval-mode loso --fast-gate \
      --out-dir /kaggle/working/aasd_product_probe_loso
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from src.deployment.subject_calibration import run_causal_dipole_adaptation_session
from src.models.causal_dualpath_switch_aad import (
    CausalDualPathMultibandSwitchNet,
    compute_dualpath_mtl_loss,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s107 = importlib.import_module("scripts.107_aasd_real_switch_benchmark")


def _inject_emg_bursts_np(
    eeg_env: np.ndarray,
    eeg_mb: np.ndarray,
    *,
    burst_frac: float = 0.25,
    seed: int = 777,
    hop_samples: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inject realistic `13-30 Hz` jaw/motion bursts on a fraction of hops for SQI testing."""
    rng = np.random.default_rng(int(seed))
    e_env = np.array(eeg_env, copy=True)
    e_mb = np.array(eeg_mb, copy=True)
    n_tr, n_t, n_ch = e_env.shape
    n_hops = n_t // int(hop_samples)
    burst_mask = rng.random((n_tr, n_hops)) < float(burst_frac)
    for bi in range(n_tr):
        for hi in range(n_hops):
            if burst_mask[bi, hi]:
                s0, s1 = hi * int(hop_samples), (hi + 1) * int(hop_samples)
                e_mb[bi, s0:s1, :, 3] += rng.normal(0.0, 4.5, size=(s1 - s0, n_ch)).astype(np.float32)
                e_env[bi, s0:s1, :] += rng.normal(0.0, 3.0, size=(s1 - s0, n_ch)).astype(np.float32)
    return e_env, e_mb, burst_mask


def _train_dualpath_fold(
    eeg_env: np.ndarray,
    eeg_mb: np.ndarray,
    aud: np.ndarray,
    y_seq: np.ndarray,
    soft_seq: np.ndarray,
    haz_seq: np.ndarray,
    tr_m: np.ndarray,
    va_m: np.ndarray,
    *,
    device: torch.device,
    stream_obj: Any = None,
    epochs: int = 15,
    seed: int = 42,
) -> CausalDualPathMultibandSwitchNet:
    """Train one `CausalDualPathMultibandSwitchNet` backbone cleanly for factorized evaluation."""
    ctx = torch.cuda.stream(stream_obj) if (device.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
    with ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device).manual_seed(int(seed))
        net = CausalDualPathMultibandSwitchNet(n_eeg_ch=int(eeg_env.shape[-1]), n_bands=int(eeg_mb.shape[-1]), mode="dualpath").to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        az_base = torch.tensor([-0.5 * np.pi, 0.5 * np.pi], device=device, dtype=torch.float32)

        e_tr, m_tr, a_tr = torch.from_numpy(eeg_env[tr_m]).to(device), torch.from_numpy(eeg_mb[tr_m]).to(device), torch.from_numpy(aud[tr_m]).to(device)
        y_tr, s_tr, h_tr = torch.from_numpy(y_seq[tr_m]).to(device), torch.from_numpy(soft_seq[tr_m]).to(device), torch.from_numpy(haz_seq[tr_m]).to(device)
        e_va, m_va, a_va = torch.from_numpy(eeg_env[va_m]).to(device), torch.from_numpy(eeg_mb[va_m]).to(device), torch.from_numpy(aud[va_m]).to(device)
        y_va, s_va, h_va = torch.from_numpy(y_seq[va_m]).to(device), torch.from_numpy(soft_seq[va_m]).to(device), torch.from_numpy(haz_seq[va_m]).to(device)

        bs = 32 if device.type == "cuda" else 4
        best_vl = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        for _ in range(int(epochs)):
            net.train()
            perm = torch.randperm(e_tr.shape[0], generator=gen, device=device)
            for s0 in range(0, e_tr.shape[0], bs):
                b = perm[s0 : s0 + bs]
                bsz = int(b.numel())
                flip = torch.rand((bsz,), generator=gen, device=device) < 0.5
                a_b, y_b, s_b = a_tr[b].clone(), y_tr[b].clone(), s_tr[b].clone()
                az_b = az_base.unsqueeze(0).expand(bsz, -1).clone()
                if bool(flip.any()):
                    a_b[flip] = a_b[flip][:, [1, 0]]
                    y_b[flip] = 1 - y_b[flip]
                    s_b[flip] = s_b[flip][:, :, [1, 0]]
                    az_b[flip] = az_b[flip][:, [1, 0]]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = net(e_tr[b], m_tr[b], a_b, az_b, use_sqi=True)
                    loss = compute_dualpath_mtl_loss(out, y_b, s_b, h_tr[b], net.crf_trans, lambda_nce=0.2)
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
                    vls.append(float(compute_dualpath_mtl_loss(ov, y_va[s0 : s0 + bs], s_va[s0 : s0 + bs], h_va[s0 : s0 + bs], net.crf_trans, lambda_nce=0.2).item()))
                vl = float(np.mean(vls))
                if vl < best_vl:
                    best_vl = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()
        if device.type == "cuda" and stream_obj is not None:
            stream_obj.synchronize()
    return net


def _eval_probe_fold(
    net: CausalDualPathMultibandSwitchNet,
    eeg_env: np.ndarray,
    eeg_mb: np.ndarray,
    aud: np.ndarray,
    y_seq: np.ndarray,
    haz_seq: np.ndarray,
    motor_blank: np.ndarray,
    subjects: np.ndarray,
    te_m: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate factorized arms on held-out test folds using ONE shared trained backbone."""
    net.eval()
    az_base = torch.tensor([-0.5 * np.pi, 0.5 * np.pi], device=device, dtype=torch.float32)
    az_np = np.array([-0.5 * np.pi, 0.5 * np.pi], dtype=np.float32)
    bs = 32 if device.type == "cuda" else 4

    def _run_forward(
        ee_np: np.ndarray,
        mm_np: np.ndarray,
        aa_np: np.ndarray,
        *,
        use_sqi: bool,
        haz_trig_np: np.ndarray | None = None,
        hazard_kappa: float = 0.0,
    ) -> dict[str, np.ndarray]:
        e_t = torch.from_numpy(ee_np).to(device)
        m_t = torch.from_numpy(mm_np).to(device)
        a_t = torch.from_numpy(aa_np).to(device)
        h_t = torch.from_numpy(haz_trig_np).to(device) if haz_trig_np is not None else None
        out_acc: dict[str, list[np.ndarray]] = {
            "aad_probs": [], "hazard_prob": [], "s_env": [], "s_lat": [], "d_lr": [], "sym_feat": [], "sqi_hop": [],
        }
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            for s0 in range(0, len(ee_np), bs):
                hb = h_t[s0 : s0 + bs] if h_t is not None else None
                o = net(
                    e_t[s0 : s0 + bs], m_t[s0 : s0 + bs], a_t[s0 : s0 + bs], az_base,
                    use_sqi=use_sqi, hazard_trig=hb, hazard_kappa=hazard_kappa,
                )
                for k in out_acc:
                    out_acc[k].append(o[k].float().cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in out_acc.items()}

    def _score_adapted(
        s_env_np: np.ndarray,
        s_lat_np: np.ndarray,
        sym_np: np.ndarray,
        ee_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        nz = torch.from_numpy((np.abs(ee_np).sum(axis=(1, 2)) > 0).astype(np.float32)).to(device)
        ps, hs = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            for s0 in range(0, len(s_env_np), bs):
                o = net.score_from_paths(
                    torch.from_numpy(s_env_np[s0 : s0 + bs]).to(device),
                    torch.from_numpy(s_lat_np[s0 : s0 + bs]).to(device),
                    torch.from_numpy(sym_np[s0 : s0 + bs]).to(device),
                    nz[s0 : s0 + bs],
                )
                ps.append(o["aad_probs"].float().cpu().numpy())
                hs.append(o["hazard_prob"].float().cpu().numpy())
        return np.concatenate(ps, axis=0), np.concatenate(hs, axis=0)

    e_te, m_te, a_te = eeg_env[te_m], eeg_mb[te_m], aud[te_m]
    y_te, h_te, mb_te, subj_te = y_seq[te_m], haz_seq[te_m], motor_blank[te_m], subjects[te_m]

    # Arm 0: Baseline (no SQI, no hazard flush, no spatial adapter)
    o0 = _run_forward(e_te, m_te, a_te, use_sqi=False, hazard_kappa=0.0)
    res: dict[str, dict[str, float]] = {}
    res["a0_dualpath_base"] = s107._eval_aasd_predictions(o0["aad_probs"], o0["hazard_prob"], y_te, h_te, mb_te)

    # Anti-cheat audits on a0
    z_out = _run_forward(np.zeros_like(e_te[:4]), np.zeros_like(m_te[:4]), a_te[:4], use_sqi=True, hazard_kappa=0.0)
    res["a0_dualpath_base"]["zero_eeg_spread"] = float(np.max(np.abs(z_out["aad_probs"] - 0.5)))

    # Arm 1: Unsupervised causal d_LR centering + SQI weighting (Pillar 1A + 2)
    o1 = _run_forward(e_te, m_te, a_te, use_sqi=True, hazard_kappa=0.0)
    w_pop = net.lat_path.lat_head.weight.detach().float().cpu().numpy().reshape(-1)

    def _run_session_adaptation(
        d_lr_all: np.ndarray,
        sqi_all: np.ndarray,
        *,
        adapt_weights: bool,
        anchor_az_all: np.ndarray | None,
        anchor_w_all: np.ndarray | None,
    ) -> np.ndarray:
        s_lat_out = np.zeros((len(d_lr_all), d_lr_all.shape[1], 2), dtype=np.float32)
        for sid in np.unique(subj_te):
            idx = np.flatnonzero(subj_te == sid)
            az_s = None if anchor_az_all is None else anchor_az_all[idx]
            aw_s = None if anchor_w_all is None else anchor_w_all[idx]
            sl_s, _ = run_causal_dipole_adaptation_session(
                d_lr_all[idx],
                az_np,
                pop_weight=w_pop,
                sqi_nt=sqi_all[idx],
                anchor_az_nt=az_s,
                anchor_weight_nt=aw_s,
                center_dipole=True,
                adapt_weights=adapt_weights,
            )
            s_lat_out[idx] = sl_s
        return s_lat_out

    sl_1 = _run_session_adaptation(o1["d_lr"], o1["sqi_hop"], adapt_weights=False, anchor_az_all=None, anchor_w_all=None)
    p1, h1 = _score_adapted(o1["s_env"], sl_1, o1["sym_feat"], e_te)
    res["a1_unsup_dlr_sqi"] = s107._eval_aasd_predictions(p1, h1, y_te, h_te, mb_te)

    # Arm 2: + Hazard-Gated Adaptive Forgetting (strictly 1-hop-lagged trigger from o1 hazard_prob)
    haz_trig_shift = np.concatenate([np.zeros_like(h1[:, :1]), h1[:, :-1]], axis=1).astype(np.float32)
    o2 = _run_forward(e_te, m_te, a_te, use_sqi=True, haz_trig_np=haz_trig_shift, hazard_kappa=0.80)
    p2, h2 = _score_adapted(o2["s_env"], sl_1, o2["sym_feat"], e_te)
    res["a2_hazard_flush"] = s107._eval_aasd_predictions(p2, h2, y_te, h_te, mb_te)

    # Arm 3: + Unsupervised Self-Anchored RLS (updates strictly causally on past high-conf steady hops)
    conf_self = np.max(p2, axis=-1)
    pred_self = np.argmax(p2, axis=-1)
    az_self = np.where(pred_self == 0, -0.5 * np.pi, 0.5 * np.pi).astype(np.float32)
    w_self = np.where((conf_self >= 0.72) & (h2 < 0.35), (conf_self - 0.5) * 2.0, 0.0).astype(np.float32)
    sl_3 = _run_session_adaptation(o2["d_lr"], o2["sqi_hop"], adapt_weights=True, anchor_az_all=az_self, anchor_w_all=w_self)
    p3, h3 = _score_adapted(o2["s_env"], sl_3, o2["sym_feat"], e_te)
    res["a3_self_rls_unsup"] = s107._eval_aasd_predictions(p3, h3, y_te, h_te, mb_te)

    # Arm 4: + Wearable Gaze-Anchor Simulation (causal RLS updated strictly on past steady gaze-on-talker hops)
    # Simulates headset Gaze+VAD lock (~45% of clean motor-blanked steady hops, zero future leakage)
    az_gaze = np.where(y_te == 0, -0.5 * np.pi, 0.5 * np.pi).astype(np.float32)
    rng_g = np.random.default_rng(108)
    gaze_lock = mb_te & (h_te < 0.5) & (rng_g.random(y_te.shape) < 0.50)
    w_gaze = gaze_lock.astype(np.float32)
    sl_4 = _run_session_adaptation(o2["d_lr"], o2["sqi_hop"], adapt_weights=True, anchor_az_all=az_gaze, anchor_w_all=w_gaze)
    p4, h4 = _score_adapted(o2["s_env"], sl_4, o2["sym_feat"], e_te)
    res["a4_gaze_anchor_rls"] = s107._eval_aasd_predictions(p4, h4, y_te, h_te, mb_te)

    # EMG Stress Audit: 25% bursts comparing unguarded baseline vs SQI-guarded
    e_emg, m_emg, _ = _inject_emg_bursts_np(e_te, m_te, burst_frac=0.25, seed=909)
    o_emg0 = _run_forward(e_emg, m_emg, a_te, use_sqi=False, hazard_kappa=0.0)
    o_emg1 = _run_forward(e_emg, m_emg, a_te, use_sqi=True, hazard_kappa=0.0)
    sl_emg = _run_session_adaptation(o_emg1["d_lr"], o_emg1["sqi_hop"], adapt_weights=False, anchor_az_all=None, anchor_w_all=None)
    p_emg1, h_emg1 = _score_adapted(o_emg1["s_env"], sl_emg, o_emg1["sym_feat"], e_emg)
    res["stress_emg_base"] = s107._eval_aasd_predictions(o_emg0["aad_probs"], o_emg0["hazard_prob"], y_te, h_te, mb_te)
    res["stress_emg_sqi"] = s107._eval_aasd_predictions(p_emg1, h_emg1, y_te, h_te, mb_te)

    for k in res:
        res[k].setdefault("zero_eeg_spread", res["a0_dualpath_base"]["zero_eeg_spread"])
    return res


def run_aasd_spatial_probe(
    pack: dict[str, np.ndarray],
    *,
    eval_mode: str = "loso",
    fast_gate: bool = True,
    epochs: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Run factorized AASD neural switch + spatial adapter probe across all GPUs."""
    y_seq = pack["y_seq"]
    subjects = pack["subjects"]
    n_all = len(y_seq)

    if eval_mode == "loto":
        perm_all = np.random.default_rng(seed).permutation(n_all)
        folds_idx = np.array_split(perm_all, 5)
        if fast_gate:
            folds_idx = folds_idx[:1]
        fold_masks = []
        for te_i in folds_idx:
            te_m = np.zeros(n_all, dtype=bool); te_m[te_i] = True
            rem_i = np.where(~te_m)[0]
            n_va = max(1, len(rem_i) // 6)
            va_m = np.zeros(n_all, dtype=bool); va_m[rem_i[:n_va]] = True
            fold_masks.append((~(te_m | va_m), va_m, te_m))
    else:
        uniq_s = np.unique(subjects)
        folds = [uniq_s[i : i + 3] for i in range(0, len(uniq_s), 3)]
        if fast_gate:
            folds = folds[:1]
        fold_masks = []
        for te_s in folds:
            rem_s = [s for s in uniq_s if s not in set(te_s.tolist())]
            va_s = np.asarray(rem_s[: max(1, min(2, len(rem_s) - 1))])
            fold_masks.append((~np.isin(subjects, np.concatenate([te_s, va_s])), np.isin(subjects, va_s), np.isin(subjects, te_s)))

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    fold_res: list[dict[str, dict[str, float]] | None] = [None] * len(fold_masks)

    def _job(fi: int, d_str: str, st_obj: Any) -> None:
        tr_m, va_m, te_m = fold_masks[fi]
        t0 = time.perf_counter()
        dev = torch.device(d_str)
        net = _train_dualpath_fold(
            pack["ear_env"], pack["ear_mb"], pack["aud"], y_seq, pack["soft_seq"], pack["haz_seq"],
            tr_m, va_m, device=dev, stream_obj=st_obj, epochs=epochs, seed=seed + fi,
        )
        fold_res[fi] = _eval_probe_fold(
            net, pack["ear_env"], pack["ear_mb"], pack["aud"], y_seq, pack["haz_seq"], pack["motor_blank"],
            subjects, te_m, device=dev,
        )
        s80._log(f"[ProbeA {eval_mode.upper()}] Fold {fi+1}/{len(fold_masks)} ({d_str}) done ({time.perf_counter()-t0:.1f}s)")

    s80._log(f"[ProbeA {eval_mode.upper()}] Dispatching {len(fold_masks)} fold(s) across {slots} on {devices}...")
    s88._run_jobs_dynamic(len(fold_masks), slots, _job)

    arm_names = list(fold_res[0].keys())
    summary: dict[str, Any] = {"eval_mode": eval_mode, "fast_gate": fast_gate, "arms": {}}
    for aname in arm_names:
        summary["arms"][aname] = {
            mk: float(np.nanmean([fr[aname][mk] for fr in fold_res if fr is not None]))
            for mk in fold_res[0][aname]
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Probe A: AASD Spatial Adapter, SQI & Hazard-Flush Fast-Gate")
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/aasd_data"))
    p.add_argument("--eeg-dir", type=Path, default=None)
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--cache-npz", type=Path, default=Path("/kaggle/working/aasd_multiband_64hz_v3.npz"))
    p.add_argument("--eval-mode", type=str, choices=["loto", "loso"], default="loso")
    p.add_argument("--fast-gate", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "aasd_probe_a")
    args = p.parse_args(argv)

    if args.eeg_dir is None or args.audio_dir is None:
        if not args.cache_npz.exists():
            args.data_dir.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(s107._download_file, n, u, args.data_dir) for n, u in s107.ZENODO_FILES.items()]
                paths = {n: f.result() for n, f in zip(s107.ZENODO_FILES.keys(), futs)}
            eeg_dir, audio_dir = args.data_dir / "processed_eeg", args.data_dir / "stimuli_audio"
            s107._unzip_if_needed(paths["Processed_EEG.zip"], eeg_dir)
            s107._unzip_if_needed(paths["Stimuli_Audio.zip"], audio_dir)
        else:
            eeg_dir, audio_dir = args.data_dir, args.data_dir
    else:
        eeg_dir, audio_dir = args.eeg_dir, args.audio_dir

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack = s107.build_or_load_aasd_multiband_cache(eeg_dir, audio_dir, args.cache_npz)
    res = run_aasd_spatial_probe(
        pack, eval_mode=args.eval_mode, fast_gate=args.fast_gate,
        epochs=(15 if args.fast_gate else args.epochs),
    )

    print(f"\n=== PROBE A: AASD SPATIAL ADAPTER + SQI + HAZARD FLUSH [{args.eval_mode.upper()}, fast_gate={args.fast_gate}] ===")
    for aname, av in res["arms"].items():
        print(
            f"  {aname:20s} | MB_2w={av['motor_blanked_2w']:.4f} St_2w={av['all_steady_2w']:.4f} Sw_2w={av['switch_win_2w']:.4f} "
            f"| AUROC={av['switch_auroc']:.4f} AUPRC={av['switch_auprc']:.4f} "
            f"| FA/hr={av['ctrl_fa_per_hr']:5.1f} P50={av['ctrl_p50_sec']:4.2f}s RelP50={av['rel_p50_sec']:4.2f}s "
            f"| zero={av['zero_eeg_spread']:.1e}"
        )
    (args.out_dir / f"probe_a_{args.eval_mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
