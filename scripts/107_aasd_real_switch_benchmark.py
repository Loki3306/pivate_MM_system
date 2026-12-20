"""AASD Real-Switch Factorized Benchmark (`HSTN` + `MAMR-DPNet` Causal 6-ch Adaptation + Cheat Audits).

Benchmarks strictly prefix-causal, candidate-slot permutation-equivariant switching & AAD
on real human voluntary attention switches (`179`=Left -90 deg, `184`=Right +90 deg) with
explicit anti-cheat audits:
  - `arm1_multilag_env_6ch` : Path A only (1-9 Hz multi-lag 0..187.5 ms Gammatone+Onset coupling)
  - `arm2_alphabeta_lat_6ch`: Path B only restricted to 8-30 Hz (alpha+beta, zero EarEOG) + DOA proj
  - `arm3_all4band_lat_6ch` : Path B with all 4 causal bands (1-30 Hz: quantifies delta/EarEOG delta)
  - `arm4_dualpath_mtl_6ch` : Path A + Path B + 2-state CRF + Within-Trial Pre/Post-Switch InfoNCE
  - `audit_motor_5ch`       : C3/C1/Cz/C2/C4 motor-only probe (quantifies button-press motor artifact)
  - `audit_zero_eeg` & `audit_shuffled_doa`: negative controls (must be ~0.5000)

Usage:
  python -u scripts/107_aasd_real_switch_benchmark.py \
      --eeg-dir "$(find /kaggle/input -type d -name 'Processed EEG' | head -n 1)" \
      --audio-dir "$(find /kaggle/input -type d -name 'Stimuli Audio' | head -n 1)" \
      --cache-npz /kaggle/working/aasd_multiband_64hz_v3.npz \
      --eval-mode loto --fast-gate \
      --out-dir /kaggle/working/aasd_dualpath_loto_gate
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
import urllib.request
import zipfile

import numpy as np
import scipy.io as sio
import scipy.io.wavfile as wavfile
import scipy.signal as sps
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    simulate_asymmetric_gain_trajectory,
)
from src.models.causal_dualpath_switch_aad import (
    CausalDualPathMultibandSwitchNet,
    compute_dualpath_mtl_loss,
    extract_causal_multiband_64hz,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s104 = importlib.import_module("scripts.104_exp05_transition_suite")

# Standard 62-ch Neuroscan Quick-Cap (0-indexed)
EAR_6CH_MAESTRO: tuple[int, ...] = (15, 23, 33, 21, 31, 39)   # FC5, T7, CP5, FC6, T8, CP6
EAR_6CH_CEEGRID: tuple[int, ...] = (14, 23, 32, 22, 31, 40)   # FT7, T7, TP7, FT8, T8, TP8
MOTOR_6CH_PROBE: tuple[int, ...] = (24, 25, 26, 28, 29, 30)   # C5, C3, C1, C2, C4, C6 (3L + 3R motor)

ZENODO_FILES: dict[str, str] = {
    "Processed_EEG.zip": "https://zenodo.org/records/17413336/files/Processed%20EEG.zip?download=1",
    "Stimuli_Audio.zip": "https://zenodo.org/records/17413336/files/Stimuli%20Audio.zip?download=1",
}


def _download_file(name: str, url: str, out_dir: Path) -> Path:
    dst = out_dir / name
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst
    tmp = out_dir / f"{name}.part"
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dst)
    return dst


def _unzip_if_needed(zip_path: Path, target_dir: Path) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(target_dir))


def inspect_aasd_schema(eeg_dir: Path, audio_dir: Path) -> None:
    mats = sorted(eeg_dir.rglob("*.mat"))
    wavs = sorted(audio_dir.rglob("*.wav"))
    print(f"\n=== AASD SCHEMA SUMMARY ===")
    print(f"Total .mat files: {len(mats)} | Total .wav files: {len(wavs)}")
    if mats:
        d = sio.loadmat(str(mats[0]), squeeze_me=True, struct_as_record=False)
        for k, v in d.items():
            if not k.startswith("__") and hasattr(v, "data"):
                raw = np.asarray(v.data, dtype=np.float32)
                print(f"  {k}: .data={raw.shape} .event={np.asarray(v.event).shape}")
                if raw.shape[0] >= 62:
                    flat = raw.reshape(raw.shape[0], -1)
                    c_fc5_ft7 = float(np.corrcoef(flat[15], flat[14])[0, 1])
                    c_fc5_o2 = float(np.corrcoef(flat[15], flat[60])[0, 1])
                    c_t7_tp7 = float(np.corrcoef(flat[23], flat[32])[0, 1])
                    print(f"  Neuroscan-62 check: corr(FC5,FT7)={c_fc5_ft7:.3f} vs corr(FC5,O2)={c_fc5_o2:.3f} | corr(T7,TP7)={c_t7_tp7:.3f}")


def _extract_8band_erb_64hz(wav_path: Path, n_samples_64hz: int = 3840) -> np.ndarray:
    """Extract `(2, 8, 3840)` causal 1-9 Hz 8-band power-law speech envelopes from stereo WAV."""
    sr, wdata = wavfile.read(str(wav_path))
    x = wdata.astype(np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    x = x[:, :2] / max(1.0, float(np.max(np.abs(x))))

    edges = np.geomspace(100.0, min(7000.0, 0.45 * sr), 9)
    out = np.zeros((2, 8, n_samples_64hz), dtype=np.float32)
    sos_bp = sps.butter(2, [1.0, 9.0], btype="bandpass", fs=64.0, output="sos")
    for b in range(8):
        sos = sps.butter(2, [edges[b], edges[b + 1]], btype="bandpass", fs=sr, output="sos")
        y_bp = sps.sosfilt(sos, x, axis=0)
        env = np.abs(y_bp) ** 0.6
        sos_lp = sps.butter(2, 16.0, btype="lowpass", fs=sr, output="sos")
        env_lp = sps.sosfilt(sos_lp, env, axis=0)
        idx = np.linspace(0, len(env_lp) - 1, n_samples_64hz).astype(np.int64)
        out[:, b, :] = sps.sosfilt(sos_bp, env_lp[idx, :].T, axis=1)

    mu = np.mean(out, axis=(0, 2), keepdims=True)
    sd = np.std(out, axis=(0, 2), keepdims=True) + 1e-6
    return ((out - mu) / sd).astype(np.float32)


def build_or_load_aasd_multiband_cache(
    eeg_dir: Path,
    audio_dir: Path,
    cache_path: Path,
    *,
    hop_samples: int = 32,
) -> dict[str, np.ndarray]:
    """Build or load compact 6-ch ear + 6-ch motor multiband 64 Hz cache."""
    if cache_path.exists():
        with np.load(str(cache_path), allow_pickle=True) as z:
            return {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    wavs = sorted(audio_dir.rglob("*.wav"))
    wav_map: dict[int, Path] = {}
    for wp in wavs:
        digits = "".join(c for c in wp.stem if c.isdigit())
        if digits:
            wav_map[int(digits)] = wp

    print(f"[AASD] Extracting 8-band 64 Hz envelopes for {len(wav_map)} stimuli...")
    aud_by_id: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {wid: pool.submit(_extract_8band_erb_64hz, wp, 3840) for wid, wp in wav_map.items()}
        for wid, fut in futs.items():
            aud_by_id[wid] = fut.result()

    mats = sorted(eeg_dir.rglob("*.mat"))
    ear_mb_l, ear_env_l, mot_mb_l, mot_env_l = [], [], [], []
    aud_l, y_l, haz_l, soft_l, mb_mask_l, subj_l = [], [], [], [], [], []
    n_hops = 3840 // int(hop_samples)  # 120 hops (60s)
    checked_layout = False

    for mp in mats:
        sid = int("".join(c for c in mp.stem if c.isdigit()) or "0")
        d = sio.loadmat(str(mp), squeeze_me=True, struct_as_record=False)
        eeg_struct = d["EEG_new"]
        raw = np.asarray(eeg_struct.data, dtype=np.float32)  # (C, 7680, N_trials)
        ev = np.asarray(eeg_struct.event)
        n_tr = raw.shape[2]

        if not checked_layout and raw.shape[0] >= 62:
            flat = raw.reshape(raw.shape[0], -1)
            print(
                f"[AASD] Neuroscan-62 spatial check ({mp.name}): "
                f"corr(FC5,FT7)={float(np.corrcoef(flat[15], flat[14])[0, 1]):.3f} vs "
                f"corr(FC5,O2)={float(np.corrcoef(flat[15], flat[60])[0, 1]):.3f}"
            )
            checked_layout = True

        # Slice 6-ch near-ear and 6-ch motor probe at 128 Hz BEFORE causal multiband filtering
        ear_128 = np.transpose(raw[list(EAR_6CH_MAESTRO)], (2, 1, 0))  # (N_tr, 7680, 6)
        mot_128 = np.transpose(raw[list(MOTOR_6CH_PROBE)], (2, 1, 0))  # (N_tr, 7680, 6)
        ear_mb_64, ear_env_64 = extract_causal_multiband_64hz(ear_128, fs_in=128.0, decim=2, car=True)
        mot_mb_64, mot_env_64 = extract_causal_multiband_64hz(mot_128, fs_in=128.0, decim=2, car=True)

        ev_by_ep: dict[int, list[tuple[int, float]]] = {ep: [] for ep in range(1, n_tr + 1)}
        for row in ev:
            code_str = str(row[0]).strip()
            if not code_str.isdigit():
                continue
            code, lat, ep = int(code_str), float(row[1]), int(row[4])
            if 1 <= ep <= n_tr:
                ev_by_ep[ep].append((code, lat))

        for ep_i in range(1, n_tr + 1):
            evs = sorted(ev_by_ep[ep_i], key=lambda x: x[1])
            stim_id = None
            switches: list[tuple[int, int]] = []
            ep_start_128 = (ep_i - 1) * 7680.0 + 1.0
            for code, lat in evs:
                if code in aud_by_id and stim_id is None:
                    stim_id = code
                elif code in (179, 184):
                    h = int(np.clip(round(((lat - ep_start_128) / 2.0) / float(hop_samples)), 0, n_hops - 1))
                    switches.append((h, 0 if code == 179 else 1))
            if stim_id is None or not switches:
                continue

            y_seq = np.zeros(n_hops, dtype=np.int64)
            hz_seq = np.zeros(n_hops, dtype=np.float32)
            soft_seq = np.zeros((n_hops, 2), dtype=np.float32)
            motor_blank = np.ones(n_hops, dtype=bool)
            cur_lbl = switches[0][1]
            y_seq[: switches[0][0]] = cur_lbl
            soft_seq[: switches[0][0], cur_lbl] = 1.0
            for si, (h_sw, lbl) in enumerate(switches):
                h_next = switches[si + 1][0] if si + 1 < len(switches) else n_hops
                y_seq[h_sw:h_next] = lbl
                # Blank +/- 2.0s (+/- 4 hops) around EVERY keypress for motor-free steady evaluation
                motor_blank[max(0, h_sw - 4) : min(n_hops, h_sw + 5)] = False
                if si > 0 and lbl != switches[si - 1][1]:
                    hz_seq[max(0, h_sw - 1) : min(n_hops, h_sw + 4)] = 1.0
                    pre_lbl = switches[si - 1][1]
                    for t in range(h_sw, min(h_next, h_sw + 4)):
                        a_t = float(t - h_sw + 1) / 5.0
                        soft_seq[t, pre_lbl] = 1.0 - a_t
                        soft_seq[t, lbl] = a_t
                    if h_sw + 4 < h_next:
                        soft_seq[h_sw + 4 : h_next, lbl] = 1.0
                else:
                    soft_seq[h_sw:h_next, lbl] = 1.0

            ear_mb_l.append(ear_mb_64[ep_i - 1])
            ear_env_l.append(ear_env_64[ep_i - 1])
            mot_mb_l.append(mot_mb_64[ep_i - 1])
            mot_env_l.append(mot_env_64[ep_i - 1])
            aud_l.append(aud_by_id[stim_id])
            y_l.append(y_seq)
            haz_l.append(hz_seq)
            soft_l.append(soft_seq)
            mb_mask_l.append(motor_blank)
            subj_l.append(sid)

    pack = {
        "ear_mb": np.stack(ear_mb_l, axis=0).astype(np.float32),
        "ear_env": np.stack(ear_env_l, axis=0).astype(np.float32),
        "mot_mb": np.stack(mot_mb_l, axis=0).astype(np.float32),
        "mot_env": np.stack(mot_env_l, axis=0).astype(np.float32),
        "aud": np.stack(aud_l, axis=0).astype(np.float32),
        "y_seq": np.stack(y_l, axis=0).astype(np.int64),
        "haz_seq": np.stack(haz_l, axis=0).astype(np.float32),
        "soft_seq": np.stack(soft_l, axis=0).astype(np.float32),
        "motor_blank": np.stack(mb_mask_l, axis=0).astype(bool),
        "subjects": np.asarray(subj_l, dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), **pack)
    print(f"[AASD] Cached {len(ear_mb_l)} 60s multiband trials to {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return pack


def _eval_aasd_predictions(
    aad_probs: np.ndarray,
    haz_probs: np.ndarray,
    y_seq: np.ndarray,
    haz_seq: np.ndarray,
    motor_blank: np.ndarray,
) -> dict[str, float]:
    """Evaluate raw + controller metrics including motor-blanked (|t - t_key| > 2s) accuracy."""
    raw_preds = aad_probs.argmax(axis=-1)
    mb_2w = float(np.mean(raw_preds[motor_blank] == y_seq[motor_blank])) if np.any(motor_blank) else 0.0
    steady_m = haz_seq < 0.5
    all_steady_2w = float(np.mean(raw_preds[steady_m] == y_seq[steady_m])) if np.any(steady_m) else 0.0
    sw_win_2w = float(np.mean(raw_preds[~steady_m] == y_seq[~steady_m])) if np.any(~steady_m) else 0.0
    auroc, auprc = s104._binary_auroc_auprc(haz_seq.ravel(), haz_probs.ravel())

    # Rollout DestinationAwareHMMController(use_seq_llr=True) + Asymmetric Gain
    ctrl_preds = np.zeros_like(y_seq)
    ctrl_states = np.empty_like(y_seq, dtype=object)
    ctrl_susp = np.zeros_like(y_seq)
    for bi in range(y_seq.shape[0]):
        c = DestinationAwareHMMController(k_cand=2, use_seq_llr=True, llr_thresh=1.5)
        for ti in range(y_seq.shape[1]):
            r = c.update(aad_probs[bi, ti], float(haz_probs[bi, ti]), aad_probs[bi, ti])
            ctrl_preds[bi, ti] = int(r["selected"])
            ctrl_states[bi, ti] = r["state"]
            ctrl_susp[bi, ti] = int(r.get("suspect", r["selected"]))

    lats, misses, fa_flips = [], 0, 0
    steady_hops = int(np.sum(steady_m))
    for i in range(y_seq.shape[0]):
        for t in range(1, y_seq.shape[1]):
            if steady_m[i, t] and steady_m[i, t - 1] and ctrl_preds[i, t] != ctrl_preds[i, t - 1]:
                fa_flips += 1
        sw_pts = np.where(y_seq[i, 1:] != y_seq[i, :-1])[0] + 1
        for h0 in sw_pts:
            yt = int(y_seq[i, h0])
            post = ctrl_preds[i, h0 : min(y_seq.shape[1], h0 + 16)]
            det = next((idx for idx in range(len(post) - 1) if int(post[idx]) == yt and int(post[idx + 1]) == yt), None)
            if det is not None:
                lats.append((det + 1) * 0.5)
            else:
                misses += 1

    # Asymmetric gain release latency on first switch per trial
    first_sw = np.array([int(np.where(y_seq[i, 1:] != y_seq[i, :-1])[0][0] + 1) if np.any(y_seq[i, 1:] != y_seq[i, :-1]) else 0 for i in range(len(y_seq))])
    y_after = np.array([int(y_seq[i, first_sw[i]]) for i in range(len(y_seq))])
    g_asym = simulate_asymmetric_gain_trajectory(ctrl_preds, ctrl_states, ctrl_susp, y_post=y_after, h_switch=first_sw, k_cand=2)

    return {
        "motor_blanked_2w": mb_2w,
        "all_steady_2w": all_steady_2w,
        "switch_win_2w": sw_win_2w,
        "switch_auroc": auroc,
        "switch_auprc": auprc,
        "ctrl_fa_per_hr": float(fa_flips / max(1e-6, steady_hops * 0.5 / 3600.0)),
        "ctrl_p50_sec": float(np.median(lats)) if lats else float("nan"),
        "ctrl_miss_rate": float(misses / max(1, len(lats) + misses)),
        "rel_p50_sec": g_asym["new_target_gain_release_p50_sec"],
    }


def _train_eval_dualpath_arm(
    eeg_env: np.ndarray,
    eeg_mb: np.ndarray,
    aud: np.ndarray,
    y_seq: np.ndarray,
    soft_seq: np.ndarray,
    haz_seq: np.ndarray,
    motor_blank: np.ndarray,
    tr_m: np.ndarray,
    va_m: np.ndarray,
    te_m: np.ndarray,
    *,
    mode: str,
    band_mask_np: np.ndarray | None,
    lambda_nce: float,
    device: torch.device,
    stream_obj: Any = None,
    epochs: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one CausalDualPathMultibandSwitchNet arm + run zero_eeg & shuffled_doa audits."""
    ctx = torch.cuda.stream(stream_obj) if (device.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
    with ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device).manual_seed(int(seed))
        net = CausalDualPathMultibandSwitchNet(n_eeg_ch=int(eeg_env.shape[-1]), n_bands=int(eeg_mb.shape[-1]), mode=mode).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        az_base = torch.tensor([-0.5 * np.pi, 0.5 * np.pi], device=device, dtype=torch.float32)  # -90 deg, +90 deg
        bm_t = torch.from_numpy(band_mask_np).to(device=device, dtype=torch.float32) if band_mask_np is not None else None

        e_tr, m_tr, a_tr = torch.from_numpy(eeg_env[tr_m]).to(device), torch.from_numpy(eeg_mb[tr_m]).to(device), torch.from_numpy(aud[tr_m]).to(device)
        y_tr, s_tr, h_tr = torch.from_numpy(y_seq[tr_m]).to(device), torch.from_numpy(soft_seq[tr_m]).to(device), torch.from_numpy(haz_seq[tr_m]).to(device)
        e_va, m_va, a_va = torch.from_numpy(eeg_env[va_m]).to(device), torch.from_numpy(eeg_mb[va_m]).to(device), torch.from_numpy(aud[va_m]).to(device)
        y_va, s_va, h_va = torch.from_numpy(y_seq[va_m]).to(device), torch.from_numpy(soft_seq[va_m]).to(device), torch.from_numpy(haz_seq[va_m]).to(device)
        e_te, m_te, a_te = torch.from_numpy(eeg_env[te_m]).to(device), torch.from_numpy(eeg_mb[te_m]).to(device), torch.from_numpy(aud[te_m]).to(device)

        bs = 32 if device.type == "cuda" else 4
        best_vl = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        for _ in range(int(epochs)):
            net.train()
            perm = torch.randperm(e_tr.shape[0], generator=gen, device=device)
            for s0 in range(0, e_tr.shape[0], bs):
                b = perm[s0 : s0 + bs]
                bsz = int(b.numel())
                # Candidate slot permutation augmentation (preserves exact slot equivariance!)
                flip = torch.rand((bsz,), generator=gen, device=device) < 0.5
                a_b = a_tr[b].clone()
                y_b = y_tr[b].clone()
                s_b = s_tr[b].clone()
                az_b = az_base.unsqueeze(0).expand(bsz, -1).clone()
                if bool(flip.any()):
                    a_b[flip] = a_b[flip][:, [1, 0]]
                    y_b[flip] = 1 - y_b[flip]
                    s_b[flip] = s_b[flip][:, :, [1, 0]]
                    az_b[flip] = az_b[flip][:, [1, 0]]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = net(e_tr[b], m_tr[b], a_b, az_b, band_mask=bm_t)
                    loss = compute_dualpath_mtl_loss(out, y_b, s_b, h_tr[b], net.crf_trans, lambda_nce=lambda_nce)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                vls = []
                for s0 in range(0, e_va.shape[0], bs):
                    ov = net(e_va[s0 : s0 + bs], m_va[s0 : s0 + bs], a_va[s0 : s0 + bs], az_base, band_mask=bm_t)
                    vls.append(float(compute_dualpath_mtl_loss(ov, y_va[s0 : s0 + bs], s_va[s0 : s0 + bs], h_va[s0 : s0 + bs], net.crf_trans, lambda_nce=lambda_nce).item()))
                vl = float(np.mean(vls))
                if vl < best_vl:
                    best_vl = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()

        def _infer_all(ee_t: torch.Tensor, mm_t: torch.Tensor, aa_t: torch.Tensor, az_in: torch.Tensor):
            ps, hs = [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                for s0 in range(0, ee_t.shape[0], bs):
                    az_s = az_in[s0 : s0 + bs] if az_in.ndim == 2 else az_in
                    o = net(ee_t[s0 : s0 + bs], mm_t[s0 : s0 + bs], aa_t[s0 : s0 + bs], az_s, band_mask=bm_t)
                    ps.append(o["aad_probs"].float().cpu().numpy())
                    hs.append(o["hazard_prob"].float().cpu().numpy())
            return np.concatenate(ps, axis=0), np.concatenate(hs, axis=0)

        p_clean, h_clean = _infer_all(e_te, m_te, a_te, az_base)
        metrics = _eval_aasd_predictions(p_clean, h_clean, y_seq[te_m], haz_seq[te_m], motor_blank[te_m])

        # Anti-cheat controls: zero_eeg and shuffled_doa
        p_zero, _ = _infer_all(torch.zeros_like(e_te[:4]), torch.zeros_like(m_te[:4]), a_te[:4], az_base)
        metrics["zero_eeg_spread"] = float(np.max(np.abs(p_zero - 0.5)))

        # Shuffled DOA signs (randomly flip az_base per trial)
        rng_shuf = torch.Generator(device=device).manual_seed(999 + seed)
        az_shuf = az_base.unsqueeze(0).expand(e_te.shape[0], -1).clone()
        fl = torch.rand((e_te.shape[0],), generator=rng_shuf, device=device) < 0.5
        az_shuf[fl] = az_shuf[fl][:, [1, 0]]
        p_shuf, _ = _infer_all(e_te, m_te, a_te, az_shuf)
        mb_te = motor_blank[te_m]
        metrics["shuffled_doa_mb_2w"] = float(np.mean(p_shuf.argmax(axis=-1)[mb_te] == y_seq[te_m][mb_te])) if np.any(mb_te) else 0.5

        if device.type == "cuda" and stream_obj is not None:
            stream_obj.synchronize()
    return metrics


def run_aasd_dualpath_benchmark(
    pack: dict[str, np.ndarray],
    *,
    eval_mode: str = "loto",
    fast_gate: bool = False,
    epochs: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Run factorized 5-arm AASD dual-path benchmark across all available GPUs."""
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

    arm_specs = [
        ("arm1_multilag_env_6ch",  "ear", "env_only", None, 0.0),
        ("arm2_alphabeta_lat_6ch", "ear", "lat_only", np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), 0.0),
        ("arm3_all4band_lat_6ch",  "ear", "lat_only", np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), 0.0),
        ("arm4_dualpath_mtl_6ch",  "ear", "dualpath", np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), 0.2),
        ("audit_motor_6ch",        "mot", "lat_only", np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), 0.0),
    ]

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            for _ in range(2):
                slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    jobs = [(fi, spec) for fi in range(len(fold_masks)) for spec in arm_specs]
    results_map: dict[tuple[int, str], dict[str, Any]] = {}

    def _job(j_idx: int, d_str: str, st_obj: Any) -> None:
        fi, (aname, src_k, mode_s, bm_np, l_nce) = jobs[j_idx]
        tr_m, va_m, te_m = fold_masks[fi]
        t0 = time.perf_counter()
        e_env = pack["ear_env"] if src_k == "ear" else pack["mot_env"]
        e_mb = pack["ear_mb"] if src_k == "ear" else pack["mot_mb"]
        res = _train_eval_dualpath_arm(
            e_env, e_mb, pack["aud"], y_seq, pack["soft_seq"], pack["haz_seq"], pack["motor_blank"],
            tr_m, va_m, te_m,
            mode=mode_s, band_mask_np=bm_np, lambda_nce=l_nce,
            device=torch.device(d_str), stream_obj=st_obj, epochs=epochs, seed=seed + fi,
        )
        results_map[(fi, aname)] = res
        s80._log(f"[AASD {eval_mode.upper()}] Fold {fi+1}/{len(fold_masks)} {aname} ({d_str}) done ({time.perf_counter()-t0:.1f}s) | mb_2w={res['motor_blanked_2w']:.3f} AUROC={res['switch_auroc']:.3f}")

    s80._log(f"[AASD {eval_mode.upper()}] Dispatching {len(jobs)} jobs across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    summary: dict[str, Any] = {"eval_mode": eval_mode, "fast_gate": fast_gate, "arms": {}}
    for aname, *_ in arm_specs:
        arm_folds = [results_map[(fi, aname)] for fi in range(len(fold_masks))]
        summary["arms"][aname] = {k: float(np.nanmean([af[k] for af in arm_folds])) for k in arm_folds[0]}
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AASD Causal Dual-Path Multi-Band Switch + AAD Benchmark")
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/aasd_data"))
    p.add_argument("--eeg-dir", type=Path, default=None)
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--cache-npz", type=Path, default=Path("/kaggle/working/aasd_multiband_64hz_v3.npz"))
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--eval-mode", type=str, choices=["loto", "loso"], default="loto")
    p.add_argument("--fast-gate", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "aasd_dualpath")
    args = p.parse_args(argv)

    if args.eeg_dir is None or args.audio_dir is None:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_download_file, n, u, args.data_dir) for n, u in ZENODO_FILES.items()]
            paths = {n: f.result() for n, f in zip(ZENODO_FILES.keys(), futs)}
        eeg_dir, audio_dir = args.data_dir / "processed_eeg", args.data_dir / "stimuli_audio"
        _unzip_if_needed(paths["Processed_EEG.zip"], eeg_dir)
        _unzip_if_needed(paths["Stimuli_Audio.zip"], audio_dir)
    else:
        eeg_dir, audio_dir = args.eeg_dir, args.audio_dir

    if args.inspect_only:
        inspect_aasd_schema(eeg_dir, audio_dir)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack = build_or_load_aasd_multiband_cache(eeg_dir, audio_dir, args.cache_npz)
    res = run_aasd_dualpath_benchmark(
        pack, eval_mode=args.eval_mode, fast_gate=args.fast_gate,
        epochs=(15 if args.fast_gate else args.epochs),
    )

    print(f"\n=== AASD DUAL-PATH MULTIBAND BENCHMARK [{args.eval_mode.upper()}, fast_gate={args.fast_gate}] ===")
    for aname, av in res["arms"].items():
        print(
            f"  {aname:23s} | MB_2w={av['motor_blanked_2w']:.4f} St_2w={av['all_steady_2w']:.4f} Sw_2w={av['switch_win_2w']:.4f} "
            f"| AUROC={av['switch_auroc']:.4f} AUPRC={av['switch_auprc']:.4f} "
            f"| FA/hr={av['ctrl_fa_per_hr']:5.1f} P50={av['ctrl_p50_sec']:4.2f}s RelP50={av['rel_p50_sec']:4.2f}s "
            f"| zero={av['zero_eeg_spread']:.1e} shufDOA={av['shuffled_doa_mb_2w']:.3f}"
        )
    (args.out_dir / f"aasd_dualpath_{args.eval_mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
