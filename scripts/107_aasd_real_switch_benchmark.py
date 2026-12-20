"""AASD (Auditory Attention Switching Dataset, Zenodo 17413336) Real-Switch Benchmark.

Evaluates prefix-causal multi-scale EEG + TransitionEvidenceNet (Base vs Carta Alpha-dB +
3-Phase Soft Dual-Encoding + 2-State Binary CRF) + DestinationAwareHMMController (Base vs
Seq-LLR + Asymmetric Gain) on REAL voluntary human attention switches (`179`=Left, `184`=Right).

Usage:
  python -u scripts/107_aasd_real_switch_benchmark.py \
      --eeg-dir "$(find /kaggle/input -type d -name 'Processed EEG' | head -n 1)" \
      --audio-dir "$(find /kaggle/input -type d -name 'Stimuli Audio' | head -n 1)" \
      --fast-gate --out-dir /kaggle/working/aasd_real_switch_gate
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_controller import (
    DestinationAwareHMMController,
    simulate_asymmetric_gain_trajectory,
)
from src.deployment.subject_calibration import causal_whiten_batch_64hz
from src.models.transition_evidence_net import (
    PrefixCausalMultiScaleEEGNet,
    TransitionEvidenceNet,
    compute_prefix_causal_alpha_change_db,
    compute_ten_loss,
    compute_ten_loss_v2,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s104 = importlib.import_module("scripts.104_exp05_transition_suite")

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
    print(f"Total .mat files: {len(mats)} | sample: {[str(p.relative_to(eeg_dir)) for p in mats[:5]]}")
    print(f"Total .wav files: {len(wavs)} | sample: {[str(p.relative_to(audio_dir)) for p in wavs[:5]]}")
    if mats:
        d = sio.loadmat(str(mats[0]), squeeze_me=True, struct_as_record=False)
        for k, v in d.items():
            if not k.startswith("__") and hasattr(v, "data"):
                print(f"  {k}: .data={np.asarray(v.data).shape} .event={np.asarray(v.event).shape}")


def _extract_8band_erb_64hz(wav_path: Path, n_samples_64hz: int = 3840) -> np.ndarray:
    """Extract `(2, 8, 3840)` causal 8-band power-law speech envelopes from stereo WAV."""
    sr, wdata = wavfile.read(str(wav_path))
    x = wdata.astype(np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    x = x[:, :2] / max(1.0, float(np.max(np.abs(x))))

    # 8 ERB-spaced bands from 100 Hz to 7000 Hz, cortical 1-9 Hz modulation envelope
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
        dec = env_lp[idx, :].T  # (2, 3840)
        out[:, b, :] = sps.sosfilt(sos_bp, dec, axis=1)

    # Candidate-symmetric per-band normalization (zero level-leakage)
    mu = np.mean(out, axis=(0, 2), keepdims=True)
    sd = np.std(out, axis=(0, 2), keepdims=True) + 1e-6
    return ((out - mu) / sd).astype(np.float32)


def build_or_load_aasd_cache(
    eeg_dir: Path,
    audio_dir: Path,
    cache_path: Path,
    *,
    hop_samples: int = 32,
) -> dict[str, np.ndarray]:
    """Load and cache AASD 64 Hz EEG, 8-band audio envelopes, and real switch labels."""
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
    eeg_list, aud_list, y_list, haz_list, soft_list, subj_list = [], [], [], [], [], []
    n_hops = 3840 // int(hop_samples)  # 120 hops (60s)

    for mp in mats:
        sid = int("".join(c for c in mp.stem if c.isdigit()) or "0")
        d = sio.loadmat(str(mp), squeeze_me=True, struct_as_record=False)
        eeg_struct = d["EEG_new"]
        raw = np.asarray(eeg_struct.data, dtype=np.float32)  # (C, 7680, N_trials)
        ev = np.asarray(eeg_struct.event)
        n_tr = raw.shape[2]

        # Group events by epoch (col 4, 1-indexed)
        ev_by_ep: dict[int, list[tuple[int, float]]] = {ep: [] for ep in range(1, n_tr + 1)}
        for row in ev:
            code_str = str(row[0]).strip()
            if not code_str.isdigit():
                continue
            code = int(code_str)
            lat = float(row[1])
            ep = int(row[4])
            if 1 <= ep <= n_tr:
                ev_by_ep[ep].append((code, lat))

        # Resample 128 Hz -> 64 Hz cleanly (N_trials, 3840, C)
        eeg_64 = sps.resample_poly(raw, 1, 2, axis=1).transpose(2, 1, 0).astype(np.float32)

        for ep_i in range(1, n_tr + 1):
            evs = sorted(ev_by_ep[ep_i], key=lambda x: x[1])
            stim_id = None
            switches: list[tuple[int, int]] = []  # (hop_idx, target 0=Left/1=Right)
            ep_start_128 = (ep_i - 1) * 7680.0 + 1.0
            for code, lat in evs:
                if code in aud_by_id and stim_id is None:
                    stim_id = code
                elif code in (179, 184):
                    h = int(np.clip(round(((lat - ep_start_128) / 2.0) / float(hop_samples)), 0, n_hops - 1))
                    lbl = 0 if code == 179 else 1
                    switches.append((h, lbl))
            if stim_id is None or not switches:
                continue

            # Build per-hop attended speaker y_bt and real switch hazard window [h_sw-1, h_sw+4)
            y_seq = np.zeros(n_hops, dtype=np.int64)
            hz_seq = np.zeros(n_hops, dtype=np.float32)
            soft_seq = np.zeros((n_hops, 2), dtype=np.float32)
            cur_lbl = switches[0][1]
            y_seq[: switches[0][0]] = cur_lbl
            for si, (h_sw, lbl) in enumerate(switches):
                h_next = switches[si + 1][0] if si + 1 < len(switches) else n_hops
                y_seq[h_sw:h_next] = lbl
                if si > 0 and lbl != switches[si - 1][1]:
                    # Real voluntary switch event! Mark hazard [h_sw-1, h_sw+4)
                    hz_seq[max(0, h_sw - 1) : min(n_hops, h_sw + 4)] = 1.0
                    # Soft dual-encoding ramp around switch [h_sw, h_sw+4)
                    pre_lbl = switches[si - 1][1]
                    for t in range(h_sw, min(n_next := h_next, h_sw + 4)):
                        a_t = float(t - h_sw + 1) / 5.0
                        soft_seq[t, pre_lbl] = 1.0 - a_t
                        soft_seq[t, lbl] = a_t
                    if h_sw + 4 < n_next:
                        soft_seq[h_sw + 4 : n_next, lbl] = 1.0
                else:
                    soft_seq[h_sw:h_next, lbl] = 1.0
            soft_seq[: switches[0][0], cur_lbl] = 1.0

            eeg_list.append(eeg_64[ep_i - 1])
            aud_list.append(aud_by_id[stim_id])
            y_list.append(y_seq)
            haz_list.append(hz_seq)
            soft_list.append(soft_seq)
            subj_list.append(sid)

    pack = {
        "eeg": np.stack(eeg_list, axis=0).astype(np.float32),
        "aud": np.stack(aud_list, axis=0).astype(np.float32),
        "y_seq": np.stack(y_list, axis=0).astype(np.int64),
        "haz_seq": np.stack(haz_list, axis=0).astype(np.float32),
        "soft_seq": np.stack(soft_list, axis=0).astype(np.float32),
        "subjects": np.asarray(subj_list, dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), **pack)
    print(f"[AASD] Cached {len(eeg_list)} 60s real-switch trials to {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return pack


def _build_aasd_ten_features(
    ms_scores: np.ndarray,
    eeg_btc: np.ndarray,
    *,
    include_alpha_kl: bool = True,
) -> np.ndarray:
    """Build candidate-equivariant `(B, 120, 2, D)` TEN features from multi-scale EEG + alpha-dB."""
    bsz, n_t, k_cand, n_h = ms_scores.shape
    p_10 = np.exp(ms_scores[:, :, :, 4] - np.max(ms_scores[:, :, :, 4], axis=-1, keepdims=True))
    p_10 = p_10 / np.maximum(np.sum(p_10, axis=-1, keepdims=True), 1e-12)
    lp = np.log(np.clip(p_10, 1e-7, 1.0))
    m_t = lp - np.max(lp, axis=-1, keepdims=True)
    dm_t = m_t - np.concatenate([m_t[:, :1], m_t[:, :-1]], axis=1)
    v_t = (m_t - np.concatenate([np.repeat(m_t[:, :1], 3, axis=1), m_t[:, :-3]], axis=1)) / 1.5
    ent = -np.sum(p_10 * lp, axis=-1, keepdims=True) / np.log(2.0)
    ent_k = np.repeat(ent, k_cand, axis=-1)

    p_scales = []
    for wi in range(n_h):
        pw = np.exp(ms_scores[:, :, :, wi] - np.max(ms_scores[:, :, :, wi], axis=-1, keepdims=True))
        p_scales.append(pw / np.maximum(np.sum(pw, axis=-1, keepdims=True), 1e-12))
    p_mh = np.stack(p_scales, axis=-1)  # (B, T, K, 5)
    d_05 = p_mh[:, :, :, 0] - p_mh[:, :, :, 4]
    d_10 = p_mh[:, :, :, 1] - p_mh[:, :, :, 4]
    d_20 = p_mh[:, :, :, 2] - p_mh[:, :, :, 4]

    cols = [m_t, dm_t, v_t, ent_k, p_mh[:, :, :, 0], p_mh[:, :, :, 1], p_mh[:, :, :, 2], p_mh[:, :, :, 3], p_mh[:, :, :, 4], d_05, d_10, d_20]
    if include_alpha_kl:
        alpha_db = compute_prefix_causal_alpha_change_db(eeg_btc, hop_samples=32, tau_sec=5.0)[:, :n_t]
        alpha_k = np.repeat(alpha_db[:, :, None], k_cand, axis=-1)
        p1 = np.clip(p_mh[:, :, :, 1], 1e-6, 1.0)
        p10 = np.clip(p_mh[:, :, :, 4], 1e-6, 1.0)
        kl = np.repeat(np.sum(p1 * np.log(p1 / p10), axis=-1, keepdims=True), k_cand, axis=-1)
        cols.extend([alpha_k, kl])
    return np.nan_to_num(np.stack(cols, axis=-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _eval_real_switch_controller(
    preds: np.ndarray,
    states: np.ndarray,
    suspects: np.ndarray,
    y_seq: np.ndarray,
    haz_seq: np.ndarray,
) -> dict[str, float]:
    """Evaluate steady accuracy, real-switch detection latency, FA/hr, and release latency."""
    steady_mask = haz_seq < 0.5
    steady_acc = float(np.mean(preds[steady_mask] == y_seq[steady_mask])) if np.any(steady_mask) else 0.0
    sw_acc = float(np.mean(preds[~steady_mask] == y_seq[~steady_mask])) if np.any(~steady_mask) else 0.0

    # Real switch onset hops: rising edge of (y_seq[t] != y_seq[t-1])
    lats, misses, rel_lats = [], 0, []
    fa_flips = 0
    steady_hops = int(np.sum(steady_mask))
    for i in range(y_seq.shape[0]):
        for t in range(1, y_seq.shape[1]):
            if steady_mask[i, t] and steady_mask[i, t - 1] and preds[i, t] != preds[i, t - 1]:
                fa_flips += 1
        sw_pts = np.where(y_seq[i, 1:] != y_seq[i, :-1])[0] + 1
        for h0 in sw_pts:
            yt = int(y_seq[i, h0])
            post = preds[i, h0 : min(y_seq.shape[1], h0 + 16)]
            det = None
            for idx in range(len(post) - 1):
                if int(post[idx]) == yt and int(post[idx + 1]) == yt:
                    det = idx
                    break
            if det is not None:
                lats.append((det + 1) * 0.5)
            else:
                misses += 1
    fa_hr = float(fa_flips / max(1e-6, steady_hops * 0.5 / 3600.0))
    p50 = float(np.median(lats)) if lats else float("nan")
    miss_r = float(misses / max(1, len(lats) + misses))
    return {"steady_2w": steady_acc, "switch_2w": sw_acc, "fa_per_hr": fa_hr, "p50_sec": p50, "miss_rate": miss_r}


def _preprocess_aasd_eeg_64hz(eeg_btc: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Apply 1-9 Hz cortical bandpass + CAR + causal per-channel z-score."""
    sos_bp = sps.butter(2, [1.0, 9.0], btype="bandpass", fs=64.0, output="sos")
    x = sps.sosfilt(sos_bp, np.asarray(eeg_btc, dtype=np.float64), axis=1)
    # Common average reference across channels at each sample (strictly instantaneous)
    x = x - np.mean(x, axis=2, keepdims=True)
    bsz, n_t, _ = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    mu = np.mean(x[:, :32, :], axis=1, keepdims=True)
    var = np.var(x[:, :32, :], axis=1, keepdims=True) + 1e-4
    for s0 in range(0, n_t, 32):
        s1 = min(n_t, s0 + 32)
        chunk = x[:, s0:s1, :]
        if s0 > 0:
            m_c = np.mean(chunk, axis=1, keepdims=True)
            v_c = np.mean((chunk - mu) ** 2, axis=1, keepdims=True)
            mu = (1.0 - alpha) * mu + alpha * m_c
            var = (1.0 - alpha) * var + alpha * v_c
        out[:, s0:s1, :] = np.clip((chunk - mu) / np.sqrt(var + 1e-4), -6.0, 6.0).astype(np.float32)
    return out


def run_aasd_benchmark(
    pack: dict[str, np.ndarray],
    *,
    fast_gate: bool = False,
    eval_mode: str = "loto",
    eeg_epochs: int = 30,
    ten_epochs: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    eeg = _preprocess_aasd_eeg_64hz(pack["eeg"])
    aud = pack["aud"]
    y_seq = pack["y_seq"]
    haz_seq = pack["haz_seq"]
    soft_seq = pack["soft_seq"]
    subjects = pack["subjects"]

    uniq_s = np.unique(subjects)
    if eval_mode == "loto":
        # 5-fold trial-stratified LOTO across all subjects (every subject contributes train & test trials)
        n_all = len(y_seq)
        rng_loto = np.random.default_rng(seed)
        perm_all = rng_loto.permutation(n_all)
        folds_idx = np.array_split(perm_all, 5)
        if fast_gate:
            folds_idx = folds_idx[:1]
        fold_masks = []
        for te_i in folds_idx:
            te_m = np.zeros(n_all, dtype=bool)
            te_m[te_i] = True
            rem_i = np.where(~te_m)[0]
            n_va = max(1, len(rem_i) // 6)
            va_m = np.zeros(n_all, dtype=bool)
            va_m[rem_i[:n_va]] = True
            tr_m = ~(te_m | va_m)
            fold_masks.append((tr_m, va_m, te_m))
    else:
        folds = [uniq_s[i : i + 3] for i in range(0, len(uniq_s), 3)]
        if fast_gate:
            folds = folds[:1]
        fold_masks = []
        for te_s in folds:
            rem_s = [s for s in uniq_s if s not in set(te_s.tolist())]
            va_s = np.asarray(rem_s[:2])
            tr_m = ~np.isin(subjects, np.concatenate([te_s, va_s]))
            va_m = np.isin(subjects, va_s)
            te_m = np.isin(subjects, te_s)
            fold_masks.append((tr_m, va_m, te_m))

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots = [(d, torch.cuda.Stream(device=torch.device(d))) if d.startswith("cuda") else (d, None) for d in devices]

    fold_res: list[dict[str, Any] | None] = [None] * len(fold_masks)

    def _job(fi: int, d_str: str, st_obj: Any) -> None:
        dev = torch.device(d_str)
        ctx = torch.cuda.stream(st_obj) if (dev.type == "cuda" and st_obj is not None) else contextlib.nullcontext()
        with ctx:
            tr_m, va_m, te_m = fold_masks[fi]

            # Train PrefixCausalMultiScaleEEGNet directly on 60s trials with strong regularization
            torch.manual_seed(seed + fi)
            ms_net = PrefixCausalMultiScaleEEGNet(n_eeg_ch=int(eeg.shape[-1]), dropout=0.3).to(dev)
            opt = torch.optim.AdamW(ms_net.parameters(), lr=1e-3, weight_decay=1e-2)
            scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

            etr = torch.from_numpy(eeg[tr_m]).to(dev)
            atr = torch.from_numpy(aud[tr_m]).to(dev)
            ytr = torch.from_numpy(y_seq[tr_m]).to(dev)
            eva = torch.from_numpy(eeg[va_m]).to(dev)
            ava = torch.from_numpy(aud[va_m]).to(dev)
            yva = torch.from_numpy(y_seq[va_m]).to(dev)

            gen = torch.Generator(device=dev).manual_seed(seed + fi)
            bs = 32 if dev.type == "cuda" else 4
            sel_hops = list(range(8, 120, 4))
            # Supervise EEG on 2s & 5s horizons where labels are locally consistent
            train_h = (128, 320)
            best_vl, best_sd = float("inf"), {k: v.detach().cpu().clone() for k, v in ms_net.state_dict().items()}

            for ep_i in range(int(eeg_epochs)):
                ms_net.train()
                perm = torch.randperm(etr.shape[0], generator=gen, device=dev)
                tr_hits, tr_tot = 0, 0
                for s0 in range(0, etr.shape[0], bs):
                    b = perm[s0 : s0 + bs]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                        hs = ms_net.forward_all_hops(etr[b], atr[b], hops_to_eval=sel_hops, horizons_64hz=train_h)
                        yb = ytr[b][:, sel_hops].unsqueeze(-1).expand(-1, -1, hs.shape[3])
                        loss = F.cross_entropy(hs.float().permute(0, 1, 3, 2).reshape(-1, 2), yb.reshape(-1))
                    tr_hits += int((hs.argmax(dim=2) == yb).sum().item())
                    tr_tot += int(yb.numel())
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(ms_net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                ms_net.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    v_hs = ms_net.forward_all_hops(eva, ava, hops_to_eval=sel_hops, horizons_64hz=train_h)
                    yv = yva[:, sel_hops].unsqueeze(-1).expand(-1, -1, v_hs.shape[3])
                    vl = float(F.cross_entropy(v_hs.float().permute(0, 1, 3, 2).reshape(-1, 2), yv.reshape(-1)).item())
                    va_acc = float((v_hs.argmax(dim=2) == yv).float().mean().item())
                    if ep_i in (0, int(eeg_epochs) - 1):
                        print(f"[AASD Fold {fi}] ep={ep_i+1}/{eeg_epochs} tr_acc={tr_hits/max(1,tr_tot):.4f} va_acc={va_acc:.4f} va_loss={vl:.4f}")
                    if vl < best_vl:
                        best_vl = vl
                        best_sd = {k: v.detach().cpu().clone() for k, v in ms_net.state_dict().items()}

            ms_net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            ms_net.eval()

            ms_tr = s104._infer_multiscale_eeg(ms_net, eeg[tr_m], aud[tr_m], dev, batch_size=32)
            ms_va = s104._infer_multiscale_eeg(ms_net, eeg[va_m], aud[va_m], dev, batch_size=32)
            ms_te = s104._infer_multiscale_eeg(ms_net, eeg[te_m], aud[te_m], dev, batch_size=32)

            # Base TEN (12-dim) vs Full Carta+CRF TEN (14-dim: +alpha_dB + KL + 3-phase soft + CRF)
            f_tr_b, f_va_b, f_te_b = _build_aasd_ten_features(ms_tr, eeg[tr_m], include_alpha_kl=False), _build_aasd_ten_features(ms_va, eeg[va_m], include_alpha_kl=False), _build_aasd_ten_features(ms_te, eeg[te_m], include_alpha_kl=False)
            f_tr_c, f_va_c, f_te_c = _build_aasd_ten_features(ms_tr, eeg[tr_m], include_alpha_kl=True), _build_aasd_ten_features(ms_va, eeg[va_m], include_alpha_kl=True), _build_aasd_ten_features(ms_te, eeg[te_m], include_alpha_kl=True)

            def _train_ten(fx_tr, fx_va, use_crf: bool):
                m = TransitionEvidenceNet(in_dim=fx_tr.shape[-1]).to(dev)
                o = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
                xt, xv = torch.from_numpy(fx_tr).to(dev), torch.from_numpy(fx_va).to(dev)
                ht, hv = torch.from_numpy(haz_seq[tr_m]).to(dev), torch.from_numpy(haz_seq[va_m]).to(dev)
                yt_h = torch.from_numpy(y_seq[tr_m]).to(dev)
                yv_h = torch.from_numpy(y_seq[va_m]).to(dev)
                st_t = torch.from_numpy(soft_seq[tr_m]).to(dev)
                sv_t = torch.from_numpy(soft_seq[va_m]).to(dev)
                bl, bsd = float("inf"), {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                ten_bs = 128
                for _ in range(int(ten_epochs)):
                    m.train()
                    perm_t = torch.randperm(xt.shape[0], generator=gen, device=dev)
                    for s0 in range(0, xt.shape[0], ten_bs):
                        b = perm_t[s0 : s0 + ten_bs]
                        o.zero_grad(set_to_none=True)
                        out = m(xt[b])
                        loss = compute_ten_loss_v2(out, st_t[b], ht[b], m.crf_trans, use_crf=True) if use_crf else compute_ten_loss(out, yt_h[b], ht[b])
                        loss.backward()
                        o.step()
                    m.eval()
                    with torch.no_grad():
                        vls = []
                        for s0 in range(0, xv.shape[0], ten_bs):
                            vo = m(xv[s0 : s0 + ten_bs])
                            v_l = compute_ten_loss_v2(vo, sv_t[s0 : s0 + ten_bs], hv[s0 : s0 + ten_bs], m.crf_trans, use_crf=True) if use_crf else compute_ten_loss(vo, yv_h[s0 : s0 + ten_bs], hv[s0 : s0 + ten_bs])
                            vls.append(float(v_l.item()))
                        vl = float(np.mean(vls))
                        if vl < bl:
                            bl, bsd = vl, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                m.load_state_dict({k: v.to(dev) for k, v in bsd.items()})
                m.eval()
                return m

            m_base = _train_ten(f_tr_b, f_va_b, use_crf=False)
            m_carta = _train_ten(f_tr_c, f_va_c, use_crf=True)

            with torch.no_grad():
                ob = m_base(torch.from_numpy(f_te_b).to(dev))
                oc = m_carta(torch.from_numpy(f_te_c).to(dev))
                hb, qb = ob["hazard_prob"].cpu().numpy(), ob["dest_probs"].cpu().numpy()
                hc, qc = oc["hazard_prob"].cpu().numpy(), oc["dest_probs"].cpu().numpy()

            # 2s + 5s EEG posterior as steady input p_s
            p_eeg_te = np.exp(ms_te[:, :, :, 2] - np.max(ms_te[:, :, :, 2], axis=-1, keepdims=True))
            p_eeg_te = p_eeg_te / np.maximum(np.sum(p_eeg_te, axis=-1, keepdims=True), 1e-12)

            def _roll(hz, q, use_llr: bool):
                pr = np.zeros_like(y_seq[te_m])
                sts = np.empty_like(pr, dtype=object)
                susp = np.zeros_like(pr)
                for bi in range(pr.shape[0]):
                    c = DestinationAwareHMMController(k_cand=2, use_seq_llr=use_llr, llr_thresh=1.5)
                    for ti in range(pr.shape[1]):
                        r = c.update(p_eeg_te[bi, ti], float(hz[bi, ti]), q[bi, ti])
                        pr[bi, ti], sts[bi, ti], susp[bi, ti] = r["selected"], r["state"], r.get("suspect", r["selected"])
                return pr, sts, susp

            pr_b, st_b, su_b = _roll(hb, qb, False)
            pr_c, st_c, su_c = _roll(hc, qc, True)
            au_b, ap_b = s104._binary_auroc_auprc(haz_seq[te_m].ravel(), hb.ravel())
            au_c, ap_c = s104._binary_auroc_auprc(haz_seq[te_m].ravel(), hc.ravel())

            fold_res[fi] = {
                "eeg_2s_2w": float(np.mean(ms_te[:, 10:, :, 2].argmax(axis=-1) == y_seq[te_m][:, 10:])),
                "eeg_10s_2w": float(np.mean(ms_te[:, 10:, :, 4].argmax(axis=-1) == y_seq[te_m][:, 10:])),
                "base_ten": {"auroc": au_b, "auprc": ap_b, **_eval_real_switch_controller(pr_b, st_b, su_b, y_seq[te_m], haz_seq[te_m])},
                "carta_crf_llr": {"auroc": au_c, "auprc": ap_c, **_eval_real_switch_controller(pr_c, st_c, su_c, y_seq[te_m], haz_seq[te_m])},
            }
            if dev.type == "cuda" and st_obj is not None:
                st_obj.synchronize()

    s88._run_jobs_dynamic(len(fold_masks), slots, _job)
    valid = [r for r in fold_res if r is not None]
    out = {
        "eeg_2s_2w": float(np.mean([r["eeg_2s_2w"] for r in valid])),
        "eeg_10s_2w": float(np.mean([r["eeg_10s_2w"] for r in valid])),
        "base_ten": {k: float(np.nanmean([r["base_ten"][k] for r in valid])) for k in valid[0]["base_ten"]},
        "carta_crf_llr": {k: float(np.nanmean([r["carta_crf_llr"][k] for r in valid])) for k in valid[0]["carta_crf_llr"]},
    }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AASD Real-Switch Benchmark")
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/aasd_data"))
    p.add_argument("--eeg-dir", type=Path, default=None)
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--cache-npz", type=Path, default=Path("/kaggle/working/aasd_64hz_cache.npz"))
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--fast-gate", action="store_true")
    p.add_argument("--eval-mode", type=str, choices=["loto", "loso"], default="loto")
    p.add_argument("--eeg-epochs", type=int, default=30)
    p.add_argument("--ten-epochs", type=int, default=20)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "aasd_real_switch")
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
    pack = build_or_load_aasd_cache(eeg_dir, audio_dir, args.cache_npz)
    res = run_aasd_benchmark(
        pack, fast_gate=args.fast_gate, eval_mode=args.eval_mode,
        eeg_epochs=(25 if args.fast_gate else args.eeg_epochs),
        ten_epochs=(20 if args.fast_gate else args.ten_epochs),
    )
    print(f"\n=== AASD REAL-SWITCH BENCHMARK (fast_gate={args.fast_gate} | EEG 2s={res['eeg_2s_2w']:.4f} 10s={res['eeg_10s_2w']:.4f}) ===")
    for arm in ("base_ten", "carta_crf_llr"):
        v = res[arm]
        print(f"  {arm:14s} | AUROC={v['auroc']:.4f} AUPRC={v['auprc']:.4f} | steady_2w={v['steady_2w']:.4f} switch_2w={v['switch_2w']:.4f} | FA/hr={v['fa_per_hr']:.1f} P50={v['p50_sec']:.2f}s Miss={v['miss_rate']*100:.1f}%")
    (args.out_dir / "aasd_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
