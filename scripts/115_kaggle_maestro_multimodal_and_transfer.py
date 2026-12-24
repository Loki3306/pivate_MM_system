"""Track 2 & Track 3: MAESTRO-6/8/10 Multimodal Evaluation & DTU->MAESTRO Transfer.

Rebuilt strictly around verified repository components (`GEMINI.md` Sections 4-5):
  - Training objective: Exact `L3` (`SubjectBatchSampler` batch_size=32, trial-disjoint within-subject
    segmented CLIP InfoNCE, segmented `null_hinges`, FP32 VICReg `anti_collapse`, `within_nce`,
    `SpatialHead` aux, `AudioOnlyAdversary`, `clip_grad_norm_(1.0)`, `ReduceLROnPlateau`, and
    `real_couple_acc - perm_null_acc` inner-val selection) — avoiding the ~26.8% random-batch CE collapse.
  - Model (MAESTRO tracks): `s64.build_h1b_model` (`ref_c`, `direction="centred"`, `norm_mode="group"`,
    `SegmentedCouplingHead`, `n_segments=5`, `audio_n_bands=8`).
  - Clean 30-ch Scalp CAR (`fixed_full_scalp_car` excluding `M1/M2` and per-subject `metadata/bad_channels.csv`):
    `M1/M2` are flagged bad in 8/16 MAESTRO subjects; 30-ch clean scalp CAR cancels the online cap
    reference algebraically and is 100% montage-independent across `MAESTRO_6 / 8 / 10`.
  - Mode-B caches: Loads `b2_packed_8000.npz` directly (already 4-8 Hz mod-eq & quantile-matched; no
    double transform) + `stage3_6_oof_predictions.npz` + `stage3_8_gaze_cache.npz` + `imu_seq_64hz_v1.npz`
    + `split_manifest_52_12_16_20.json`.
  - Regimes: Evaluates BOTH 5-Fold `LOTO` (official `52/12/16/20` content-disjoint split) AND 4-Fold
    Grouped `LOSO` (4x4 unseen subjects).
  - Speed: Stage 1 Fast Gate (`MAESTRO_6_B2_REF` LOTO Fold 0, asserting `4w_10s >= 0.34`), followed by
    GIL-free `mp.get_context("spawn")` multi-GPU worker processes with memory-mapped `.npy` banks and
    `streams_per_gpu=2` per GPU process.

Usage:
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --smoke-only
  python -u scripts/115_kaggle_maestro_multimodal_and_transfer.py --epochs 25
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor
from src.models.maestro_losses import anti_collapse
from src.models.ref_c_aad import RefCAADModel, SegmentedCouplingHead
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW
from src.preprocessing.montage import MAESTRO_32_CHANNELS
from src.synchronization.clock_alignment import map_eeg_to_unix
from src.synchronization.timing_parser import parse_timing_json

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

MAESTRO_MONTAGES: dict[str, tuple[str, ...]] = {
    "MAESTRO_6": ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
    "MAESTRO_8": ("FC5", "T7", "CP5", "P7", "FC6", "T8", "CP6", "P8"),
    "MAESTRO_10": ("F7", "FC5", "T7", "CP5", "P7", "F8", "FC6", "T8", "CP6", "P8"),
}
MAESTRO_10_IDX: dict[str, int] = {ch: i for i, ch in enumerate(MAESTRO_MONTAGES["MAESTRO_10"])}
MONTAGE_INDICES: dict[str, list[int]] = {
    name: [MAESTRO_10_IDX[ch] for ch in chs] for name, chs in MAESTRO_MONTAGES.items()
}
PINNED_MAESTRO_REV = "534710be3a1132a83774bb6a80b7bf3f69a6d511"
WINDOW_ENDPOINTS_64: tuple[int, ...] = (640, 960, 1280, 1600, 1920)
_FAST_IDX: dict[str, int] = {c: i for i, c in enumerate(FAST_CHANNELS)}
_SLOW_IDX: dict[str, int] = {c: i for i, c in enumerate(SLOW_CHANNELS)}

# Feature indices inside `compute_candidate_relative_features(..., include_gaze_free_yaw=True)` (16 dims)
_GAZE_REL_IDX = [0, 1, 2, 3, 4, 5, 11]
_IMU_REL_IDX = [6, 7, 8, 9, 10, 13, 14, 15]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [MAESTRO-MM] {msg}", flush=True)


def _available_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _resolve_hf_token_silent() -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        s = UserSecretsClient().get_secret("HF_TOKEN")
        if s and s.strip():
            os.environ["HF_TOKEN"] = s.strip()
            return s.strip()
    except Exception:
        pass
    try:
        from huggingface_hub import get_token

        t = get_token()
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    return None


def _discover_dtu_ckpt_dir(explicit: Path | None, search_root: Path) -> Path | None:
    if explicit is not None and (explicit / "fold_00.pt").exists():
        return explicit
    for base in (Path("/kaggle/working"), search_root):
        if not base.exists():
            continue
        for fp in sorted(base.rglob("fold_00.pt")):
            if fp.parent.name.upper() == "DTU_6":
                return fp.parent
    return None


def _discover_inputs(search_root: Path) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {
        "oof_npz": None,
        "b2_npz": None,
        "gaze_npz": None,
        "imu_npz": None,
        "manifest_json": None,
    }
    if not search_root.exists():
        return found
    for fp in sorted(search_root.rglob("*.npz")):
        nl = fp.name.lower()
        if found["oof_npz"] is None and "oof_predictions" in nl:
            found["oof_npz"] = fp
        elif found["b2_npz"] is None and "b2_packed" in nl:
            found["b2_npz"] = fp
        elif found["gaze_npz"] is None and "gaze_cache" in nl:
            found["gaze_npz"] = fp
        elif found["imu_npz"] is None and "imu_seq_64hz" in nl:
            found["imu_npz"] = fp
    for fp in sorted(search_root.rglob("*.json")):
        if found["manifest_json"] is None and "split_manifest" in fp.name.lower():
            found["manifest_json"] = fp
    return found


def _build_dtu_transfer_model(n_classes: int = 4) -> RefCAADModel:
    """Exact DTU_6 encoder topology used by `scripts/114` for Track 3 checkpoint loading."""
    return RefCAADModel(
        n_eeg_ch=6,
        D_eeg=16,
        D_common=16,
        layers=5,
        direction="past",
        dropout=0.1,
        adversary=True,
        n_classes=int(n_classes),
        norm_mode="step_layer",
        eeg_backbone="ref_c",
        n_segments=5,
        use_onset_audio=False,
        use_multilag=False,
        use_bilateral=True,
        audio_n_bands=8,
    )


def _load_dtu_encoder_weights(model: RefCAADModel, ckpt_path: Path, device: torch.device) -> int:
    ck = torch.load(str(ckpt_path), map_location=device)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    own = model.state_dict()
    filtered = {
        k: v
        for k, v in sd.items()
        if k in own and own[k].shape == v.shape and not k.startswith("head.")
    }
    if len(filtered) < 15:
        raise AssertionError(
            f"DTU_6 transfer loaded only {len(filtered)} matching encoder tensors from {ckpt_path} (expected >= 15)"
        )
    model.load_state_dict(filtered, strict=False)
    return len(filtered)


def _fast_l3_loss_and_forward(
    model: RefCAADModel,
    eb: torch.Tensor,
    ab_p: torch.Tensor,
    yp: torch.Tensor,
    yb_canon: torch.Tensor,
    slot_perm: torch.Tensor,
    subj_b: torch.Tensor,
    trial_b: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """Vectorized zero-list `L3` training forward & loss matching `H1b` (`scripts/54` + `scripts/88`)."""
    bsz, n_cand, n_m, n_t = ab_p.shape
    device = eb.device
    brain_enc = model.encode({"eeg": eb})["eeg"]  # (B, T_crop, D)
    z = model.audio_encoder(ab_p.reshape(bsz * n_cand * n_m, n_t, 1))
    a_stack = z.view(bsz, n_cand, n_m, z.shape[1], z.shape[2])  # (B, K, M, T_crop, D)

    assert model.band_logits is not None
    band_w = F.softmax(model.band_logits, dim=0)
    assert isinstance(model.head, SegmentedCouplingHead)
    b_segs = torch.tensor_split(brain_enc, model.head.n_segments, dim=1)
    a_segs = torch.tensor_split(a_stack, model.head.n_segments, dim=3)
    corrs = [model.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
    c_all = torch.cat(corrs, dim=-1)
    band_s = model.head.seg_w(c_all).squeeze(-1) * model.head.log_tau.exp()
    s_stack = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
    couple_logits = s_stack - s_stack.mean(dim=1, keepdim=True)

    a_weighted = torch.einsum("m,bkmtd->bktd", band_w, a_stack)
    spk_logits = model.spatial_heads["eeg"](brain_enc)
    slot_sp = torch.gather(spk_logits, 1, slot_perm)
    logits = couple_logits + slot_sp

    loss_task = F.cross_entropy(logits.float(), yp, label_smoothing=0.1)
    loss_nce = F.cross_entropy(couple_logits.float(), yp, label_smoothing=0.05)
    loss_aux = F.cross_entropy(spk_logits.float(), yb_canon)
    loss_adv = (
        F.cross_entropy(model.adversary([a_weighted[:, k] for k in range(n_cand)], lam=1.0).float(), yp)
        if model.adversary is not None
        else logits.new_zeros((), dtype=torch.float32)
    )

    with torch.amp.autocast("cuda", enabled=False):
        brain_f = brain_enc.float()
        aud_pos = a_weighted[torch.arange(bsz, device=device), yp].float()

        # Pairwise segmented coupling matrix S_ij across all n_segments
        bf_segs = torch.tensor_split(brain_f, model.head.n_segments, dim=1)
        af_segs = torch.tensor_split(aud_pos, model.head.n_segments, dim=1)
        tol = float(model.head.norm_tol)
        c_pair_list = []
        for b_s, a_s in zip(bf_segs, af_segs):
            bc = b_s - b_s.mean(dim=1, keepdim=True)
            ac = a_s - a_s.mean(dim=1, keepdim=True)
            nb = bc.norm(dim=1, keepdim=True)
            na = ac.norm(dim=1, keepdim=True)
            b_safe = torch.where(nb > tol, bc / (nb + 1e-6), torch.zeros_like(bc))
            a_safe = torch.where(na > tol, ac / (na + 1e-6), torch.zeros_like(ac))
            c_pair_list.append(torch.einsum("itd,jtd->ijd", b_safe, a_safe))
        c_pair = torch.cat(c_pair_list, dim=-1)  # (B, B, S*D)
        s_ij = model.head.seg_w(c_pair).squeeze(-1).float() * model.head.log_tau.exp().float()

        same_subj = subj_b[:, None] == subj_b[None, :]
        diff_trial = trial_b[:, None] != trial_b[None, :]
        neg_valid = same_subj & diff_trial
        diag = torch.eye(bsz, dtype=torch.bool, device=device)
        clip_valid = diag | neg_valid

        s_masked = s_ij.masked_fill(~clip_valid, float("-inf"))
        tgt = torch.arange(bsz, device=device)
        u_row = clip_valid.sum(dim=1) >= 2
        u_col = clip_valid.sum(dim=0) >= 2
        s_row = torch.where(u_row[:, None], s_masked, torch.zeros_like(s_ij))
        s_col = torch.where(u_col[:, None], s_masked.t(), torch.zeros_like(s_ij))
        r_den = u_row.float().sum().clamp(min=1.0)
        c_den = u_col.float().sum().clamp(min=1.0)
        row_ce = (F.cross_entropy(s_row, tgt, reduction="none") * u_row.float()).sum() / r_den
        col_ce = (F.cross_entropy(s_col, tgt, reduction="none") * u_col.float()).sum() / c_den
        loss_clip = 0.5 * (row_ce + col_ce)

        has_neg = neg_valid.any(dim=1)
        rand_w = torch.where(neg_valid, torch.rand((bsz, bsz), generator=gen, device=device), -1.0)
        neg_idx = rand_w.argmax(dim=1)
        s_real = s_ij.diagonal()
        zero_term = F.softplus(0.5 - s_real).mean()
        s_perm = s_ij[torch.arange(bsz, device=device), neg_idx]
        perm_vec = F.softplus(s_perm - s_real + 0.5)
        perm_term = (perm_vec * has_neg.float()).sum() / has_neg.float().sum().clamp(min=1.0)
        loss_null = zero_term + perm_term

        loss_vic = anti_collapse(brain_f)

        return (
            loss_task
            + 0.3 * loss_nce
            + 0.3 * loss_aux
            + 0.3 * loss_adv
            + 1.0 * loss_clip
            + 0.5 * loss_null
            + 0.1 * loss_vic
        )


def _fit_predict_l2_logreg(
    x_tr: np.ndarray,
    y_tr_01: np.ndarray,
    x_te: np.ndarray,
    *,
    lam: float = 20.0,
) -> np.ndarray:
    """Fit L2-regularized logistic regression via BFGS on training folds and return P(y=1) on test."""
    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.maximum(np.std(x_tr, axis=0, keepdims=True), 1e-6)
    xtr = np.asarray((x_tr - mu) / sd, dtype=np.float64)
    xte = np.asarray((x_te - mu) / sd, dtype=np.float64)
    y_pm = np.where(np.asarray(y_tr_01) > 0.5, 1.0, -1.0)
    n, d = xtr.shape
    lam_n = float(lam) / max(1.0, float(n))

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = xtr @ w + b
        yz = y_pm * z
        loss = float(np.mean(np.logaddexp(0.0, -yz)) + 0.5 * lam_n * np.dot(w, w))
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(yz, -30.0, 30.0)))
        coeff = (-y_pm * sig_neg) / max(1.0, float(n))
        gw = xtr.T @ coeff + lam_n * w
        gb = float(np.sum(coeff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="BFGS")
    w_hat, b_hat = res.x[:d], float(res.x[d])
    z_te = np.clip(xte @ w_hat + b_hat, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_te))


def run_smoke_gate() -> dict[str, Any]:
    """Verify montages, clean scalp CAR parity, H1b zero-EEG invariant, L3 backward, DTU_6 topology, and BFGS."""
    t0 = time.perf_counter()
    _log("Running Stage 0 pre-flight smoke gate ...")

    m32_upper = {c.upper() for c in MAESTRO_32_CHANNELS}
    for name, chs in MAESTRO_MONTAGES.items():
        for c in chs:
            assert c.upper() in m32_upper, f"{name} channel {c} missing from MAESTRO_32_CHANNELS"
            assert c.upper() not in ("M1", "M2"), f"{name} must not include reference {c}"

    scalp_ref = tuple(c for c in MAESTRO_32_CHANNELS if c.upper() not in ("M1", "M2"))
    rng = np.random.default_rng(7)
    raw_500 = (15.0 * rng.standard_normal((1500, len(MAESTRO_32_CHANNELS)))).astype(np.float64)
    p6 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_6"],
        fs_in=500,
        notch_hz=60.0,
        ref_mode="fixed_full_scalp_car",
        ref_channels=scalp_ref,
    )
    p10 = StatefulCausalEEGPreprocessor(
        MAESTRO_32_CHANNELS,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
        fs_in=500,
        notch_hz=60.0,
        ref_mode="fixed_full_scalp_car",
        ref_channels=scalp_ref,
    )
    y6 = p6.process_chunk(raw_500)
    y10 = p10.process_chunk(raw_500)
    assert float(np.max(np.abs(y6 - y10[:, MONTAGE_INDICES["MAESTRO_6"]]))) < 1e-6

    for name, chs in MAESTRO_MONTAGES.items():
        m = s64.build_h1b_model(n_eeg_ch=len(chs), n_segments=5, audio_n_bands=8).eval()
        with torch.no_grad():
            e_z = torch.zeros(2, 640, len(chs))
            a_bkmt = torch.randn(2, 4, 8, 640)
            lg_z = s80._fast_pure_coupling_forward(m, e_z, a_bkmt)
            assert lg_z.shape == (2, 4), f"{name} bad shape {lg_z.shape}"
            z_max = float(lg_z.abs().max().item())
            assert z_max == 0.0, f"{name} zero_eeg expected 0.0 on centred/group H1b, got {z_max}"

    # Verify L3 forward + backward
    m_tr_l3 = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8).train()
    gen_s = torch.Generator(device="cpu").manual_seed(0)
    eb_s = torch.randn(8, 640, 6)
    ab_s = torch.randn(8, 4, 8, 640)
    yb_s = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    sp_s = torch.stack([torch.randperm(4) for _ in range(8)], dim=0)
    yp_s = torch.argsort(sp_s, dim=1)[torch.arange(8), yb_s]
    sb_s = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    tb_s = torch.arange(8, dtype=torch.long)
    loss_s = _fast_l3_loss_and_forward(m_tr_l3, eb_s, ab_s, yp_s, yb_s, sp_s, sb_s, tb_s, gen_s)
    assert torch.isfinite(loss_s), f"L3 smoke loss not finite: {loss_s}"
    loss_s.backward()

    m_tr = _build_dtu_transfer_model(n_classes=4).eval()
    with torch.no_grad():
        lg_tr = s80._fast_pure_coupling_forward(m_tr, torch.randn(2, 640, 6), torch.randn(2, 4, 8, 640))
        assert lg_tr.shape == (2, 4)

    xs = rng.standard_normal((80, 4))
    ys = (xs[:, 0] > 0).astype(np.float64)
    p = _fit_predict_l2_logreg(xs[:60], ys[:60], xs[60:], lam=10.0)
    assert p.shape == (20,) and np.all(np.isfinite(p))

    elapsed = time.perf_counter() - t0
    _log(f"Stage 0 smoke gate PASSED in {elapsed:.2f}s (clean_scalp_car=30ch, zero_eeg_max=0.00e+00, L3_loss={float(loss_s):.3f})")
    return {"passed": True, "elapsed_sec": round(elapsed, 3)}


def _extract_one_maestro_10ch_trial(task: tuple[str, str, str, tuple[str, ...]]) -> tuple[str, str, np.ndarray]:
    """Top-level picklable worker: extract `(5, 640, 10)` causal clean-30ch-scalp-CAR rolling_30s EEG."""
    sid, tid, hf_root_str, clean_scalp_ref = task
    hf_root = Path(hf_root_str)
    eeg_pq = hf_root / "data" / "eeg" / f"subject={sid}" / f"trial={tid}.parquet"
    timing_fp = hf_root / "media" / "timing" / f"subject={sid}" / f"trial={tid}.json"

    tinfo = parse_timing_json(json.loads(timing_fp.read_text(encoding="utf-8")))
    df = pd.read_parquet(eeg_pq)
    ch_cols = [c for c in df.columns if c.startswith("ch_")]
    ch_names = [c[3:] for c in ch_cols]
    eeg_raw = df[ch_cols].to_numpy(dtype=np.float64)
    t_sec = df["t_sec"].to_numpy(dtype=np.float64)

    anchor = float(tinfo.anchor_unix)
    dur_sec = float(min(tinfo.overlap_sec, 30.0))
    eeg_unix = map_eeg_to_unix(t_sec, tinfo)
    pre_mask = (eeg_unix >= anchor - 0.5) & (eeg_unix < anchor)
    act_mask = (eeg_unix >= anchor) & (eeg_unix <= anchor + dur_sec)

    eeg_pre = np.asarray(eeg_raw[pre_mask], dtype=np.float64)
    eeg_act = np.asarray(eeg_raw[act_mask], dtype=np.float64)
    target_act = int(round(dur_sec * EEG_FS_RAW))
    if eeg_act.shape[0] > target_act:
        eeg_act = eeg_act[:target_act]
    elif 0 < target_act - eeg_act.shape[0] <= EEG_FS_RAW:
        pad_n = target_act - eeg_act.shape[0]
        eeg_act = np.concatenate([eeg_act, np.zeros((pad_n, eeg_act.shape[1]), dtype=np.float64)], axis=0)

    eeg_prep = StatefulCausalEEGPreprocessor(
        ch_names,
        selected_channels=MAESTRO_MONTAGES["MAESTRO_10"],
        fs_in=EEG_FS_RAW,
        fs_out=64,
        notch_hz=60.0,
        norm_mode="rolling_30s",
        ref_mode="fixed_full_scalp_car",
        ref_channels=clean_scalp_ref,
    )
    if eeg_pre.shape[0] > 0:
        eeg_prep.process_chunk(eeg_pre, emit_64hz=False)

    e64_chunks = []
    step = 250  # 500 ms chunks at 500 Hz
    for s0 in range(0, eeg_act.shape[0], step):
        c_out = eeg_prep.process_chunk(eeg_act[s0 : s0 + step], emit_64hz=True)
        if c_out.shape[0] > 0:
            e64_chunks.append(c_out)
    if not e64_chunks:
        raise RuntimeError(f"Empty 64 Hz EEG emitted for {sid} {tid}")
    e64 = np.concatenate(e64_chunks, axis=0)
    if e64.shape[0] < WINDOW_ENDPOINTS_64[-1]:
        raise RuntimeError(f"Short 64 Hz EEG ({e64.shape[0]} < {WINDOW_ENDPOINTS_64[-1]}) for {sid} {tid}")

    wins = np.empty((len(WINDOW_ENDPOINTS_64), 640, 10), dtype=np.float32)
    last_end = 0
    for wi, end_64 in enumerate(WINDOW_ENDPOINTS_64):
        raw_w = e64[end_64 - 640 : end_64]
        hop_w = e64[last_end:end_64]
        last_end = end_64
        norm_w, _ = eeg_prep.finalize_window(raw_w, new_hop_64hz_tc=hop_w, end_sample_64=end_64)
        wins[wi] = norm_w
    return sid, tid, wins


def build_or_load_maestro_10ch_8000(
    *,
    oof_subjects: np.ndarray,
    oof_y4: np.ndarray,
    cache_path: Path,
    hf_cache_dir: Path,
) -> np.ndarray | None:
    """Build or load `(8000, 640, 10)` causal clean-30ch-scalp-CAR MAESTRO EEG aligned 1-to-1 with `oof_predictions`."""
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if "eeg_10" in z.files and z["eeg_10"].shape == (len(oof_y4), 640, 10):
                _log(f"Loaded cached 10-ch clean-scalp-CAR MAESTRO EEG: {cache_path} shape={z['eeg_10'].shape}")
                return z["eeg_10"].astype(np.float32)

    try:
        from huggingface_hub import snapshot_download

        tok = _resolve_hf_token_silent()
        _log("Prefetching MAESTRO metadata/EEG/timing only (reuses cached files, zero .flac downloads) ...")
        t_dl0 = time.perf_counter()
        hf_root = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                revision=PINNED_MAESTRO_REV,
                allow_patterns=["metadata/trials.csv", "metadata/bad_channels.csv", "data/eeg/**", "media/timing/**"],
                local_dir=str(hf_cache_dir),
                max_workers=32,
                token=tok,
            )
        )
        _log(f"HF prefetch complete in {time.perf_counter() - t_dl0:.1f}s -> {hf_root}")

        trials_df = pd.read_csv(hf_root / "metadata" / "trials.csv")
        trials_df = trials_df[trials_df["kind"] == "main"].copy()
        bad_df = pd.read_csv(hf_root / "metadata" / "bad_channels.csv")
        subj_bads_map: dict[str, set[str]] = {}
        for _, brow in bad_df.iterrows():
            s_key = str(brow["subject_id"])
            raw_b = str(brow["bad_channels"])
            bset = {c.strip().upper() for c in raw_b.split(";") if c.strip() and c.strip().lower() != "nan"}
            subj_bads_map[s_key] = bset

        subj_list = [f"S{i:02d}" for i in range(1, 17)]
        expected_n = len(subj_list) * len(trials_df) * len(WINDOW_ENDPOINTS_64)
        if expected_n != len(oof_y4):
            raise RuntimeError(
                f"Expected {expected_n} windows from {len(subj_list)}x{len(trials_df)} main trials, got oof len={len(oof_y4)}"
            )

        tasks: list[tuple[str, str, str, tuple[str, ...]]] = []
        t_ctr = 0
        for sid in subj_list:
            s_int = int(sid.lstrip("S"))
            bads_u = subj_bads_map.get(sid, set())
            clean_scalp_ref = tuple(
                c for c in MAESTRO_32_CHANNELS if c.upper() not in ("M1", "M2") and c.upper() not in bads_u
            )
            assert len(clean_scalp_ref) >= 20, f"Too few clean scalp ref channels for {sid}: {len(clean_scalp_ref)}"
            for _, row in trials_df.iterrows():
                tid = str(row["trial_id"])
                att_spk = int(row["attended_speaker"]) - 1
                base = t_ctr * len(WINDOW_ENDPOINTS_64)
                for w in range(len(WINDOW_ENDPOINTS_64)):
                    if int(oof_subjects[base + w]) != s_int or int(oof_y4[base + w]) != att_spk:
                        raise RuntimeError(
                            f"1-to-1 trials.csv vs oof_predictions mismatch at trial {t_ctr} ({sid} {tid} w={w}): "
                            f"trials.csv=({s_int}, {att_spk}) vs oof=({int(oof_subjects[base + w])}, {int(oof_y4[base + w])})"
                        )
                tasks.append((sid, tid, str(hf_root), clean_scalp_ref))
                t_ctr += 1
        _log(f"Verified exact 1-to-1 alignment across {t_ctr} main trials (clean 30-ch scalp CAR, excluding M1/M2 & bads).")

        n_workers = min(4, os.cpu_count() or 4)
        _log(f"Extracting {len(tasks)} raw MAESTRO-10 EEG trials across {n_workers} CPU processes ...")
        t_ex0 = time.perf_counter()
        pair_to_slot = {(s, t): idx for idx, (s, t, _, _) in enumerate(tasks)}
        eeg_10 = np.empty((len(oof_y4), 640, 10), dtype=np.float32)

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_extract_one_maestro_10ch_trial, tk) for tk in tasks]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                sid, tid, wins = fut.result()
                slot = pair_to_slot[(sid, tid)]
                eeg_10[slot * 5 : (slot + 1) * 5] = wins
                if done_i % 400 == 0 or done_i == len(tasks):
                    _log(f"  Extracted {done_i}/{len(tasks)} EEG trials in {time.perf_counter() - t_ex0:.1f}s")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, eeg_10=eeg_10)
        _log(f"Saved 10-ch clean-scalp-CAR MAESTRO EEG cache -> {cache_path}")
        return eeg_10
    except Exception as exc:
        _log(f"HF MAESTRO-10 EEG build failed ({type(exc).__name__}: {exc}); falling back to B2 6-ch only:")
        traceback.print_exc()
        return None


def _verify_eeg10_vs_b2_ref(eeg_10: np.ndarray, b2_eeg_ref: np.ndarray, n_check: int = 50) -> float:
    """Verify Pearson correlation >= 0.85 between 6-ch CAR of `eeg_10` and `b2_eeg_ref`."""
    idx6 = MONTAGE_INDICES["MAESTRO_6"]
    x6 = np.asarray(eeg_10[:n_check, :, idx6], dtype=np.float64)
    x6_car = x6 - x6.mean(axis=-1, keepdims=True)
    ref = np.asarray(b2_eeg_ref[:n_check], dtype=np.float64)
    ref_car = ref - ref.mean(axis=-1, keepdims=True)

    a = x6_car.reshape(-1)
    b = ref_car.reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    corr = float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    _log(f"EEG-10 (MAESTRO_6 slice, 6-ch CAR) vs b2_eeg_ref Pearson r = {corr:.4f} (n_check={n_check})")
    if not np.isfinite(corr) or corr < 0.85:
        raise AssertionError(f"MAESTRO-10 vs b2_eeg_ref alignment check FAILED: Pearson r={corr:.4f} < 0.85!")
    return corr


def _load_verified_b2_and_mm_caches(inputs: dict[str, Path | None]) -> dict[str, np.ndarray]:
    """Load verified Mode-B 8,000-window caches directly (`b2_packed` already has modeq4_8 + qmatch)."""
    assert inputs["b2_npz"] and inputs["gaze_npz"] and inputs["imu_npz"] and inputs["oof_npz"]
    _log("Loading verified Mode-B caches (`b2_packed`, `stage3_6_oof`, `stage3_8_gaze_cache`, `imu_seq_64hz_v1`) ...")
    t0 = time.perf_counter()

    zb = np.load(str(inputs["b2_npz"]), allow_pickle=False)
    zo = np.load(str(inputs["oof_npz"]), allow_pickle=True)
    zg = np.load(str(inputs["gaze_npz"]), allow_pickle=False)
    zi = np.load(str(inputs["imu_npz"]), allow_pickle=False)

    b2_eeg = zb["eeg"].astype(np.float32)  # (8000, 640, 6)
    aud_4 = zb["audio"].astype(np.float32)  # (8000, 4, 640, 8) - already modeq4_8 + qmatch!
    aud_bkmt = np.ascontiguousarray(np.transpose(aud_4, (0, 1, 3, 2)), dtype=np.float32)  # (8000, 4, 8, 640)

    y4 = np.asarray(zo["y_all"], dtype=np.int64)
    subjects = np.asarray(zo["subjects"], dtype=np.int64)
    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    contents = np.asarray(zo["contents"], dtype=np.int64) if "contents" in zo.files else trial_ids

    assert b2_eeg.shape[0] == len(y4) == aud_bkmt.shape[0], "Cache length mismatch across b2_packed and oof_predictions"

    seq_g = zg["seq_causal"].astype(np.float32)
    imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
    imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
    has_imu = zi["has_imu"].astype(bool)

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_g)
    imu_gyro = np.deg2rad(
        imu_fast[:, :, [_FAST_IDX["gx_corr_s"], _FAST_IDX["gy_corr_s"], _FAST_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    imu_acc = (
        imu_fast[:, :, [_FAST_IDX["acc_dyn_x_s"], _FAST_IDX["acc_dyn_y_s"], _FAST_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    imu_val = (imu_slow[:, :, _SLOW_IDX["sample_valid"]] > 0.5).astype(np.float32)
    imu_val[~has_imu] = 0.0

    n_win = len(y4)
    az_4 = np.tile(np.asarray(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32)[None, :], (n_win, 1))
    c_dirs = azimuth_deg_to_head_unit_vec(az_4)
    doa_c = np.ones((n_win, 4), dtype=np.float32)
    rel16_4 = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(imu_gyro),
        imu_acc_head=torch.from_numpy(imu_acc),
        imu_valid=torch.from_numpy(imu_val.astype(np.float32)),
        fs=64.0,
        validate_linear_acc=False,
        include_gaze_free_yaw=True,
    ).numpy().astype(np.float32)

    s0 = np.empty(n_win, dtype=np.int64)
    s1 = np.empty(n_win, dtype=np.int64)
    y2 = np.empty(n_win, dtype=np.int64)
    for i in range(n_win):
        tgt = int(y4[i])
        comp = (tgt + 2) % 4
        flip = ((int(subjects[i]) + int(trial_ids[i])) % 2) == 1
        if flip:
            s0[i], s1[i], y2[i] = comp, tgt, 1
        else:
            s0[i], s1[i], y2[i] = tgt, comp, 0

    _log(
        f"Caches ready in {time.perf_counter() - t0:.1f}s | windows={n_win} "
        f"| subjects={len(np.unique(subjects))} | trials={len(set(zip(subjects.tolist(), trial_ids.tolist())))}"
    )
    return {
        "b2_eeg": b2_eeg,
        "aud_bkmt": aud_bkmt,
        "rel16_4": rel16_4,
        "y4": y4,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "contents": contents,
        "s0": s0,
        "s1": s1,
        "y2": y2,
    }


@torch.no_grad()
def _eval_val_couple_contrib(
    model: RefCAADModel,
    eeg_dev: torch.Tensor,
    aud_bkmt_dev: torch.Tensor,
    y_dev: torch.Tensor,
    va_t: torch.Tensor,
    va_perms: list[torch.Tensor],
    use_cuda: bool,
    chunk: int = 256,
) -> tuple[float, float, float]:
    """Inner-val `real_couple_acc - mean(perm_null_accs)` matching `scripts/54` & `scripts/88`."""
    model.eval()
    n_va = va_t.numel()
    b_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor] = []
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for s0_i in range(0, n_va, chunk):
            idx = va_t[s0_i : s0_i + chunk]
            b_list.append(model.encode({"eeg": eeg_dev[idx].float()})["eeg"].float())
            ab = aud_bkmt_dev[idx].float()
            bsz, nc, nm, nt = ab.shape
            z = model.audio_encoder(ab.reshape(bsz * nc * nm, nt, 1))
            a_list.append(z.view(bsz, nc, nm, z.shape[1], z.shape[2]).float())

    b_all = torch.cat(b_list, dim=0)
    a_all = torch.cat(a_list, dim=0)
    assert model.band_logits is not None and isinstance(model.head, SegmentedCouplingHead)
    band_w = F.softmax(model.band_logits.float(), dim=0)
    va_y = y_dev[va_t]

    def _score(b_enc: torch.Tensor) -> torch.Tensor:
        outs = []
        for s0_i in range(0, n_va, chunk):
            bs_chunk = b_enc[s0_i : s0_i + chunk]
            as_chunk = a_all[s0_i : s0_i + chunk]
            b_segs = torch.tensor_split(bs_chunk, model.head.n_segments, dim=1)
            a_segs = torch.tensor_split(as_chunk, model.head.n_segments, dim=3)
            corrs = [model.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
            c_all = torch.cat(corrs, dim=-1)
            band_s = model.head.seg_w(c_all).squeeze(-1).float() * model.head.log_tau.exp().float()
            sr = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
            outs.append(sr - sr.mean(dim=1, keepdim=True))
        return torch.cat(outs, dim=0)

    lg_real = _score(b_all)
    real_acc = float((lg_real.argmax(dim=1) == va_y).float().mean().item())
    va_ce = float(F.cross_entropy(lg_real, va_y).item())
    null_accs = [float((_score(b_all[p]).argmax(dim=1) == va_y).float().mean().item()) for p in va_perms]
    null_mean = sum(null_accs) / max(1, len(null_accs))
    return real_acc - null_mean, real_acc, va_ce


def _train_one_fold_l3_vram(
    *,
    eeg_d: torch.Tensor,
    aud_d: torch.Tensor,
    y_d: torch.Tensor,
    subj_d: torch.Tensor,
    trial_d: torch.Tensor,
    subjects_np: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    n_ch: int,
    fold_id: int,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    seed: int,
    dtu_ckpt_dir: Path | None,
    stream_obj: Any = None,
) -> dict[str, np.ndarray]:
    """Train one fold with exact `L3` objective + `SubjectBatchSampler` and return pure-coupling OOF + controls."""
    dev = eeg_d.device
    use_cuda = dev.type == "cuda"
    stream_ctx = torch.cuda.stream(stream_obj) if (use_cuda and stream_obj is not None) else nullcontext()
    f_seed = int(seed + fold_id * 17 + n_ch)

    with stream_ctx:
        if use_cuda:
            torch.cuda.set_device(dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(f_seed)
        torch.manual_seed(f_seed)

        if dtu_ckpt_dir is not None:
            model = _build_dtu_transfer_model(n_classes=4).to(dev)
            _load_dtu_encoder_weights(model, dtu_ckpt_dir / f"fold_{fold_id % 6:02d}.pt", dev)
        else:
            model = s64.build_h1b_model(n_eeg_ch=n_ch, n_segments=5, audio_n_bands=8).to(dev)

        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=1e-4, use_cuda=use_cuda)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        va_t = torch.from_numpy(va_idx).to(device=dev, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=dev, dtype=torch.long, non_blocking=use_cuda)
        va_perms = [
            torch.from_numpy(np.random.default_rng(7 + k).permutation(len(va_idx))).to(device=dev, dtype=torch.long)
            for k in range(3)
        ]

        best_score = (-1e9, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(f_seed * 1009 + ep)
            flat_np, offsets = s88._build_subject_batches(tr_idx, subjects_np, int(batch_size), rng_ep, min_batch=4)
            flat_gpu = torch.from_numpy(flat_np).to(device=dev, dtype=torch.long, non_blocking=use_cuda)

            for s0_i, s1_i in offsets:
                b = flat_gpu[s0_i:s1_i]
                bsz = b.numel()
                eb = eeg_d[b]
                ab = aud_d[b]
                yb = y_d[b]
                sb = subj_d[b]
                tb = trial_d[b]

                slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=dev), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
                yp = inv_perm[torch.arange(bsz, device=dev), yb]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    loss = _fast_l3_loss_and_forward(model, eb.float(), ab_p.float(), yp, yb, slot_perm, sb, tb, gen)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            v_contrib, _, va_ce = _eval_val_couple_contrib(model, eeg_d, aud_d, y_d, va_t, va_perms, use_cuda)
            sch.step(v_contrib)
            sc = (round(v_contrib, 5), -va_ce)
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        model.load_state_dict(best_state)
        model.eval()

        rng_c = np.random.default_rng(f_seed + 777)
        t_perm = torch.from_numpy(rng_c.permutation(eeg_d.shape[1])).to(device=dev, dtype=torch.long)
        e_perm = te_t[torch.from_numpy(rng_c.permutation(te_t.numel())).to(device=dev, dtype=torch.long)]

        def _forward_batched(e_src: torch.Tensor, a_idx_t: torch.Tensor, use_zero: bool = False, use_tshuf: bool = False) -> np.ndarray:
            outs = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for p in range(0, a_idx_t.numel(), 128):
                    ab = aud_d[a_idx_t[p : p + 128]].float()
                    if use_zero:
                        eb = torch.zeros((ab.shape[0], eeg_d.shape[1], n_ch), device=dev, dtype=torch.float32)
                    else:
                        eb = e_src[p : p + 128].float()
                        if use_tshuf:
                            eb = eb[:, t_perm, :]
                    outs.append(s80._fast_pure_coupling_forward(model, eb, ab).float())
            return torch.cat(outs, dim=0).cpu().numpy().astype(np.float32)

        te_eeg_sub = eeg_d[te_t]
        out_real = _forward_batched(te_eeg_sub, te_t)
        out_zero = _forward_batched(te_eeg_sub, te_t, use_zero=True)
        out_shuf = _forward_batched(te_eeg_sub, te_t, use_tshuf=True)
        out_mis = _forward_batched(eeg_d[e_perm], te_t)

    if use_cuda and stream_obj is not None:
        stream_obj.synchronize()
    return {"real": out_real, "zero": out_zero, "shuf": out_shuf, "mis": out_mis}


def _gpu_worker_process(
    dev_str: str,
    mmap_dir_str: str,
    job_out_dir_str: str,
    jobs_for_dev: list[dict[str, Any]],
    epochs: int,
    patience: int,
    batch_size: int,
    streams_per_gpu: int,
    lr: float,
    seed: int,
) -> None:
    """Dedicated per-GPU worker process (eliminates cross-GPU Python GIL contention)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    dev = torch.device(dev_str)
    use_cuda = dev.type == "cuda"
    if use_cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    mmap_dir = Path(mmap_dir_str)
    job_out_dir = Path(job_out_dir_str)
    dt = torch.float16 if use_cuda else torch.float32

    aud_d = torch.from_numpy(np.array(np.load(mmap_dir / "aud_bkmt.npy", mmap_mode="r"))).to(device=dev, dtype=dt)
    y_d = torch.from_numpy(np.array(np.load(mmap_dir / "y4.npy", mmap_mode="r"))).to(device=dev, dtype=torch.long)
    subjects_np = np.array(np.load(mmap_dir / "subjects.npy", mmap_mode="r"))
    trial_ids_np = np.array(np.load(mmap_dir / "trial_ids.npy", mmap_mode="r"))
    subj_d = torch.from_numpy(subjects_np).to(device=dev, dtype=torch.long)
    trial_d = torch.from_numpy(trial_ids_np).to(device=dev, dtype=torch.long)

    # Group jobs by `eeg_key` so each condition's EEG tensor is loaded onto GPU once
    by_eeg_key: dict[str, list[dict[str, Any]]] = {}
    for jb in jobs_for_dev:
        by_eeg_key.setdefault(jb["eeg_key"], []).append(jb)

    n_slots = max(1, int(streams_per_gpu)) if use_cuda else 1
    for eeg_key, sub_jobs in by_eeg_key.items():
        eeg_np = np.array(np.load(mmap_dir / f"{eeg_key}.npy", mmap_mode="r"))
        eeg_d = torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt)
        n_ch = int(eeg_d.shape[2])
        streams = [torch.cuda.Stream(device=dev) for _ in range(n_slots)] if use_cuda else [None]

        def _run_slot(slot_i: int) -> None:
            st = streams[slot_i]
            for idx in range(slot_i, len(sub_jobs), n_slots):
                jb = sub_jobs[idx]
                t_j0 = time.perf_counter()
                ck_dir = Path(jb["dtu_ckpt_dir"]) if jb["dtu_ckpt_dir"] else None
                res = _train_one_fold_l3_vram(
                    eeg_d=eeg_d,
                    aud_d=aud_d,
                    y_d=y_d,
                    subj_d=subj_d,
                    trial_d=trial_d,
                    subjects_np=subjects_np,
                    tr_idx=np.asarray(jb["tr_idx"], dtype=np.int64),
                    va_idx=np.asarray(jb["va_idx"], dtype=np.int64),
                    te_idx=np.asarray(jb["te_idx"], dtype=np.int64),
                    n_ch=n_ch,
                    fold_id=int(jb["fold_id"]),
                    epochs=epochs,
                    patience=patience,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    dtu_ckpt_dir=ck_dir,
                    stream_obj=st,
                )
                te_idx = np.asarray(jb["te_idx"], dtype=np.int64)
                m_f = s80.compute_4way_and_2way_metrics(
                    res["real"], y_d[te_idx].cpu().numpy(), subjects_np[te_idx], trial_ids_np[te_idx]
                )
                out_p = job_out_dir / f"{jb['job_id']}.npz"
                np.savez(out_p, te_idx=te_idx, **res)
                _log(
                    f"  [{dev_str}] {jb['cond_name']:22s} {jb['regime']:4s} f={jb['fold_id']:02d} "
                    f"({time.perf_counter()-t_j0:.1f}s) | 4w_10s={m_f['acc_4way_10s']:.3f} "
                    f"4w_30s={m_f['acc_4way_30s']:.3f} 2w_10s={m_f['acc_2way_10s']:.3f} 2w_30s={m_f['acc_2way_30s']:.3f}"
                )

        if n_slots == 1:
            _run_slot(0)
        else:
            with ThreadPoolExecutor(max_workers=n_slots) as pool:
                futs = [pool.submit(_run_slot, s) for s in range(n_slots)]
                for f in futs:
                    f.result()

        del eeg_d
        if use_cuda:
            torch.cuda.empty_cache()


def _evaluate_2spk_multimodal(
    *,
    lg4: np.ndarray,
    zero_lg4: np.ndarray,
    shuf_lg4: np.ndarray,
    rel16_4: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    y2: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    folds_te_idx: list[np.ndarray],
) -> dict[str, float]:
    """Calibrated 2-speaker fusion (`tgt` vs `(tgt+2)%4`) using BFGS L2 logistic regression."""
    n = len(y2)
    idx_n = np.arange(n)
    y_slot0 = (y2 == 0).astype(np.float64)

    de_real = (lg4[idx_n, s0] - lg4[idx_n, s1])[:, None]
    de_zero = (zero_lg4[idx_n, s0] - zero_lg4[idx_n, s1])[:, None]
    de_shuf = (shuf_lg4[idx_n, s0] - shuf_lg4[idx_n, s1])[:, None]
    dg = rel16_4[idx_n, s0][:, _GAZE_REL_IDX] - rel16_4[idx_n, s1][:, _GAZE_REL_IDX]
    di = rel16_4[idx_n, s0][:, _IMU_REL_IDX] - rel16_4[idx_n, s1][:, _IMU_REL_IDX]

    feat_map = {
        "eeg_only": de_real,
        "gaze_only": dg,
        "imu_only": di,
        "eeg_gaze": np.hstack([de_real, dg]),
        "eeg_imu": np.hstack([de_real, di]),
        "eeg_gaze_imu": np.hstack([de_real, dg, di]),
        "zero_2spk_ctrl": de_zero,
        "shuf_2spk_ctrl": de_shuf,
    }

    pairs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        pairs.setdefault((int(subjects[i]), int(trial_ids[i])), []).append(i)
    trial_groups = [np.asarray(v, dtype=np.int64) for v in pairs.values()]

    all_mask = np.zeros(n, dtype=bool)
    for ti in folds_te_idx:
        all_mask[ti] = True

    out: dict[str, float] = {}
    for mode, x_all in feat_map.items():
        lam = 5.0 if x_all.shape[1] == 1 else 25.0
        p_oof = np.full(n, 0.5, dtype=np.float64)
        for te_idx in folds_te_idx:
            te_m = np.zeros(n, dtype=bool)
            te_m[te_idx] = True
            tr_m = all_mask & (~te_m)
            if not np.any(tr_m):
                tr_m = ~te_m
            if mode == "zero_2spk_ctrl":
                p_oof[te_m] = np.where(np.abs(x_all[te_m, 0]) <= 1e-6, 0.5, 1.0 / (1.0 + np.exp(-x_all[te_m, 0])))
            else:
                p_oof[te_m] = _fit_predict_l2_logreg(x_all[tr_m], y_slot0[tr_m], x_all[te_m], lam=lam)

        tie_w = np.abs(p_oof - 0.5) <= 1e-7
        pred_w = np.where(p_oof > 0.5, 1.0, 0.0)
        acc_10s = float(np.mean(np.where(tie_w[all_mask], 0.5, (pred_w[all_mask] == y_slot0[all_mask]).astype(np.float64))))

        ok_30s = []
        for idxs in trial_groups:
            if not np.all(all_mask[idxs]):
                continue
            pm = float(np.mean(p_oof[idxs]))
            yt = float(y_slot0[idxs[0]])
            if abs(pm - 0.5) <= 1e-7:
                ok_30s.append(0.5)
            else:
                ok_30s.append(1.0 if (pm > 0.5) == (yt > 0.5) else 0.0)
        acc_30s = float(np.mean(ok_30s)) if ok_30s else float("nan")

        if mode in ("zero_2spk_ctrl", "shuf_2spk_ctrl"):
            out[mode] = round(acc_10s, 4)
        else:
            out[f"{mode}_10s"] = round(acc_10s, 4)
            out[f"{mode}_30s"] = round(acc_30s, 4)
    return out


def _build_regime_splits(
    manifest_json: Path | None,
    subjects_np: np.ndarray,
    contents_np: np.ndarray,
) -> dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    """Build 5-fold LOTO (from manifest) + 4-fold Grouped LOSO (4x4 unseen subjects)."""
    regimes: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {}

    if manifest_json is not None and manifest_json.exists():
        mf = json.loads(manifest_json.read_text(encoding="utf-8"))
        loto_splits = []
        for f_obj in mf["folds"]:
            fid = int(f_obj["fold"])
            tr_i = np.asarray(f_obj["train_gidx"], dtype=np.int64)
            va_i = np.asarray(f_obj["inner_val_gidx"], dtype=np.int64)
            te_i = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
            loto_splits.append((fid, tr_i, va_i, te_i))
        regimes["LOTO"] = loto_splits

    uniq_subjs = sorted(int(s) for s in np.unique(subjects_np))
    groups = [uniq_subjs[i : i + 4] for i in range(0, len(uniq_subjs), 4)]
    loso_splits = []
    n_g = len(groups)
    for gi in range(n_g):
        te_s = set(groups[gi])
        va_s = set(groups[(gi + 1) % n_g]) if n_g >= 3 else set()
        te_i = np.where(np.isin(subjects_np, list(te_s)))[0]
        va_i = np.where(np.isin(subjects_np, list(va_s)))[0] if va_s else te_i
        tr_i = np.where(~np.isin(subjects_np, list(te_s | va_s)))[0]
        s80.verify_disjoint_indices(tr_i, va_i, te_i, subjects_np, contents_np, require_content_disjoint=False)
        loso_splits.append((gi, tr_i, va_i, te_i))
    regimes["LOSO"] = loso_splits
    return regimes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/maestro_mm_transfer"))
    ap.add_argument("--dtu-ckpt-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--streams-per-gpu", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--skip-fast-gate-assert", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate()
    if args.smoke_only:
        return 0

    inputs = _discover_inputs(args.search_root)
    if inputs["oof_npz"] is None or inputs["b2_npz"] is None:
        raise FileNotFoundError(
            f"Missing required caches (`b2_packed`, `oof_predictions`) under {args.search_root}; found={inputs}"
        )

    dtu_ckpt_dir = _discover_dtu_ckpt_dir(args.dtu_ckpt_dir, args.search_root)
    _log(f"Resolved DTU_6 checkpoint dir for Track 3 transfer: {dtu_ckpt_dir}")

    data = _load_verified_b2_and_mm_caches(inputs)
    eeg_10 = build_or_load_maestro_10ch_8000(
        oof_subjects=data["subjects"],
        oof_y4=data["y4"],
        cache_path=args.out_dir / "cache" / "maestro_eeg10_8000_causal_scalp30car.npz",
        hf_cache_dir=args.out_dir / "hf_maestro_eeg_only",
    )

    eeg10_vs_b2_corr: float | None = None
    if eeg_10 is not None:
        eeg10_vs_b2_corr = _verify_eeg10_vs_b2_ref(eeg_10, data["b2_eeg"], n_check=50)

    # Prepare memory-mapped `.npy` arrays so each GPU process mmaps without IPC pickling
    mmap_dir = args.out_dir / "cache" / "_mmap_bank"
    job_out_dir = args.out_dir / "cache" / "_job_out"
    mmap_dir.mkdir(parents=True, exist_ok=True)
    job_out_dir.mkdir(parents=True, exist_ok=True)

    np.save(mmap_dir / "aud_bkmt.npy", data["aud_bkmt"])
    np.save(mmap_dir / "y4.npy", data["y4"])
    np.save(mmap_dir / "subjects.npy", data["subjects"])
    np.save(mmap_dir / "trial_ids.npy", data["trial_ids"])
    np.save(mmap_dir / "eeg_b2_ref.npy", data["b2_eeg"])

    conditions: list[tuple[str, str, int, Path | None]] = [
        ("MAESTRO_6_B2_REF", "eeg_b2_ref", 6, None),
    ]
    if eeg_10 is not None:
        np.save(mmap_dir / "eeg_m6.npy", np.ascontiguousarray(eeg_10[:, :, MONTAGE_INDICES["MAESTRO_6"]]))
        np.save(mmap_dir / "eeg_m8.npy", np.ascontiguousarray(eeg_10[:, :, MONTAGE_INDICES["MAESTRO_8"]]))
        np.save(mmap_dir / "eeg_m10.npy", np.ascontiguousarray(eeg_10[:, :, MONTAGE_INDICES["MAESTRO_10"]]))
        conditions.append(("MAESTRO_6", "eeg_m6", 6, None))
        conditions.append(("MAESTRO_8", "eeg_m8", 8, None))
        conditions.append(("MAESTRO_10", "eeg_m10", 10, None))
    if dtu_ckpt_dir is not None:
        m6_key = "eeg_m6" if eeg_10 is not None else "eeg_b2_ref"
        conditions.append(("MAESTRO_6_DTU_TRANSFER", m6_key, 6, dtu_ckpt_dir))

    regimes = _build_regime_splits(inputs["manifest_json"], data["subjects"], data["contents"])
    devices = _available_devices()

    # Stage 1 Fast Gate: MAESTRO_6_B2_REF on LOTO Fold 0 (must clear >= 0.34 before full sweep)
    fg_regime = "LOTO" if "LOTO" in regimes else "LOSO"
    fg_fid, fg_tr, fg_va, fg_te = regimes[fg_regime][0]
    _log(f"Stage 1 Fast Gate: Running MAESTRO_6_B2_REF {fg_regime} fold {fg_fid:02d} on {devices[0]} ...")
    t_fg0 = time.perf_counter()
    dev0 = torch.device(devices[0])
    use_cuda0 = dev0.type == "cuda"
    dt0 = torch.float16 if use_cuda0 else torch.float32
    fg_res = _train_one_fold_l3_vram(
        eeg_d=torch.from_numpy(np.ascontiguousarray(data["b2_eeg"])).to(dev0, dtype=dt0),
        aud_d=torch.from_numpy(np.ascontiguousarray(data["aud_bkmt"])).to(dev0, dtype=dt0),
        y_d=torch.from_numpy(np.ascontiguousarray(data["y4"])).to(dev0, dtype=torch.long),
        subj_d=torch.from_numpy(np.ascontiguousarray(data["subjects"])).to(dev0, dtype=torch.long),
        trial_d=torch.from_numpy(np.ascontiguousarray(data["trial_ids"])).to(dev0, dtype=torch.long),
        subjects_np=data["subjects"],
        tr_idx=fg_tr,
        va_idx=fg_va,
        te_idx=fg_te,
        n_ch=6,
        fold_id=fg_fid,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        dtu_ckpt_dir=None,
    )
    fg_m = s80.compute_4way_and_2way_metrics(
        fg_res["real"], data["y4"][fg_te], data["subjects"][fg_te], data["trial_ids"][fg_te]
    )
    fg_zero_m = s80.compute_4way_and_2way_metrics(
        fg_res["zero"], data["y4"][fg_te], data["subjects"][fg_te], data["trial_ids"][fg_te]
    )
    fg_shuf_m = s80.compute_4way_and_2way_metrics(
        fg_res["shuf"], data["y4"][fg_te], data["subjects"][fg_te], data["trial_ids"][fg_te]
    )
    _log(
        f"Fast Gate DONE in {time.perf_counter()-t_fg0:.1f}s | "
        f"4w_10s={fg_m['acc_4way_10s']:.4f} 4w_30s={fg_m['acc_4way_30s']:.4f} "
        f"2w_10s={fg_m['acc_2way_10s']:.4f} 2w_30s={fg_m['acc_2way_30s']:.4f} | "
        f"zero_4w={fg_zero_m['acc_4way_10s']:.3f} shuf_4w={fg_shuf_m['acc_4way_10s']:.3f}"
    )
    if not args.skip_fast_gate_assert and fg_m["acc_4way_10s"] < 0.34:
        raise AssertionError(
            f"Stage 1 Fast Gate FAILED: MAESTRO_6_B2_REF {fg_regime} fold 0 got 4w_10s={fg_m['acc_4way_10s']:.4f} < 0.34!"
        )

    fg_job_id = f"MAESTRO_6_B2_REF__{fg_regime}__f{fg_fid:02d}"
    np.savez(job_out_dir / f"{fg_job_id}.npz", te_idx=fg_te, **fg_res)
    if use_cuda0:
        torch.cuda.empty_cache()

    # Build remaining job list and partition across GPU processes
    all_jobs: list[dict[str, Any]] = []
    for cond_name, eeg_key, n_ch, ck_dir in conditions:
        for reg_name, split_list in regimes.items():
            for fid, tr_i, va_i, te_i in split_list:
                jid = f"{cond_name}__{reg_name}__f{fid:02d}"
                if jid == fg_job_id:
                    continue
                all_jobs.append({
                    "job_id": jid,
                    "cond_name": cond_name,
                    "regime": reg_name,
                    "eeg_key": eeg_key,
                    "n_ch": n_ch,
                    "fold_id": fid,
                    "tr_idx": tr_i.tolist(),
                    "va_idx": va_i.tolist(),
                    "te_idx": te_i.tolist(),
                    "dtu_ckpt_dir": str(ck_dir) if ck_dir is not None else None,
                })

    _log(f"Stage 2: Dispatching {len(all_jobs)} jobs across {len(devices)} dedicated GPU processes ({devices}, streams/gpu={args.streams_per_gpu}) ...")
    t_s2 = time.perf_counter()
    if len(devices) == 1:
        _gpu_worker_process(
            devices[0], str(mmap_dir), str(job_out_dir), all_jobs,
            args.epochs, args.patience, args.batch_size, args.streams_per_gpu, args.lr, args.seed,
        )
    else:
        ctx = mp.get_context("spawn")
        procs = []
        for d_i, dev_str in enumerate(devices):
            dev_jobs = all_jobs[d_i::len(devices)]
            if not dev_jobs:
                continue
            p = ctx.Process(
                target=_gpu_worker_process,
                args=(
                    dev_str, str(mmap_dir), str(job_out_dir), dev_jobs,
                    args.epochs, args.patience, args.batch_size, args.streams_per_gpu, args.lr, args.seed,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU worker process {p.pid} exited with code {p.exitcode}")
    _log(f"Stage 2 complete in {time.perf_counter() - t_s2:.1f}s")

    # Assemble full OOF logits and evaluate both 4-way and calibrated 2-way multimodal fusion
    summary_rows: list[dict[str, Any]] = []
    n_win = len(data["y4"])
    for cond_name, _, n_ch, ck_dir in conditions:
        for reg_name, split_list in regimes.items():
            oof_lg = np.zeros((n_win, 4), dtype=np.float32)
            zero_lg = np.zeros((n_win, 4), dtype=np.float32)
            shuf_lg = np.zeros((n_win, 4), dtype=np.float32)
            mis_lg = np.zeros((n_win, 4), dtype=np.float32)
            folds_te_idx: list[np.ndarray] = []

            for fid, _, _, te_i in split_list:
                jid = f"{cond_name}__{reg_name}__f{fid:02d}"
                with np.load(job_out_dir / f"{jid}.npz", allow_pickle=False) as zj:
                    ti = zj["te_idx"]
                    oof_lg[ti] = zj["real"]
                    zero_lg[ti] = zj["zero"]
                    shuf_lg[ti] = zj["shuf"]
                    mis_lg[ti] = zj["mis"]
                    folds_te_idx.append(ti)

            m_real = s80.compute_4way_and_2way_metrics(oof_lg, data["y4"], data["subjects"], data["trial_ids"])
            m_zero = s80.compute_4way_and_2way_metrics(zero_lg, data["y4"], data["subjects"], data["trial_ids"])
            m_shuf = s80.compute_4way_and_2way_metrics(shuf_lg, data["y4"], data["subjects"], data["trial_ids"])
            m_mis = s80.compute_4way_and_2way_metrics(mis_lg, data["y4"], data["subjects"], data["trial_ids"])

            mm2 = _evaluate_2spk_multimodal(
                lg4=oof_lg,
                zero_lg4=zero_lg,
                shuf_lg4=shuf_lg,
                rel16_4=data["rel16_4"],
                s0=data["s0"],
                s1=data["s1"],
                y2=data["y2"],
                subjects=data["subjects"],
                trial_ids=data["trial_ids"],
                folds_te_idx=folds_te_idx,
            )
            row: dict[str, Any] = {
                "regime": reg_name,
                "condition": cond_name,
                "n_ch": n_ch,
                "n_folds": len(split_list),
                "transfer": ck_dir is not None,
                "4w_10s": round(m_real["acc_4way_10s"], 4),
                "4w_30s": round(m_real["acc_4way_30s"], 4),
                "2w_eeg_raw_10s": round(m_real["acc_2way_10s"], 4),
                "2w_eeg_raw_30s": round(m_real["acc_2way_30s"], 4),
                "ctrl_4w_zero": round(m_zero["acc_4way_10s"], 4),
                "ctrl_4w_shuf": round(m_shuf["acc_4way_10s"], 4),
                "ctrl_4w_mis": round(m_mis["acc_4way_10s"], 4),
            }
            row.update(mm2)
            summary_rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "smoke": smoke,
        "has_maestro_10ch": eeg_10 is not None,
        "eeg10_vs_b2_pearson_r": eeg10_vs_b2_corr,
        "dtu_ckpt_dir": str(dtu_ckpt_dir) if dtu_ckpt_dir else None,
        "summary": summary_rows,
    }
    (args.out_dir / "maestro_mm_transfer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "maestro_mm_transfer_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    shutil.rmtree(mmap_dir, ignore_errors=True)
    shutil.rmtree(job_out_dir, ignore_errors=True)

    _log("=== MAESTRO L3 4-WAY & CALIBRATED 2-SPEAKER MULTIMODAL SUMMARY ===")
    for r in summary_rows:
        _log(
            f"  [{r['regime']:4s}] {r['condition']:22s} | "
            f"4w_10s={r['4w_10s']:.4f} 4w_30s={r['4w_30s']:.4f} | "
            f"2w_eeg={r['eeg_only_10s']:.3f}/{r['eeg_only_30s']:.3f} "
            f"gaze={r['gaze_only_10s']:.3f}/{r['gaze_only_30s']:.3f} "
            f"imu={r['imu_only_10s']:.3f}/{r['imu_only_30s']:.3f} "
            f"e+g={r['eeg_gaze_10s']:.3f}/{r['eeg_gaze_30s']:.3f} "
            f"e+i={r['eeg_imu_10s']:.3f}/{r['eeg_imu_30s']:.3f} "
            f"all={r['eeg_gaze_imu_10s']:.3f}/{r['eeg_gaze_imu_30s']:.3f} | "
            f"z4={r['ctrl_4w_zero']:.3f} s4={r['ctrl_4w_shuf']:.3f} m4={r['ctrl_4w_mis']:.3f} "
            f"z2={r['zero_2spk_ctrl']:.3f} s2={r['shuf_2spk_ctrl']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
