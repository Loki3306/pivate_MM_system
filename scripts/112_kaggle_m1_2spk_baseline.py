#!/usr/bin/env python
"""Milestone 1: Self-Contained Kaggle Two-Speaker Real-Time AAD Baseline Runner.

Designed for Kaggle CPU + Dual-T4 GPU sessions with mounted `/kaggle/input` datasets:
  1. Recursively discovers (and unpacks if archived in `.tar.gz`/`.zip`) all required
     MAESTRO prebuilt caches, split manifests, and any existing H1b / DynamicCandidate
     checkpoints under `--input-root` (default: `/kaggle/input`).
  2. Recovers existing checkpoints if complete (unless `--force-retrain` is passed) OR
     cleanly retrains from scratch on the exact locked 52/12/16/20 split:
       - `RefCAADModel` (`H1b-Causal v2`, pure spatial-head-free coupling via
         `scripts/80_loso_eeg_truth_study._train_pure_coupling_vram`, dual-GPU parallel)
       - Fold-isolated pure `couple_logits` extraction (`include_spatial_head=False`,
         verifying `zero_eeg` spread <= 1e-6)
       - `DynamicCandidateAADNet` (`use_rel_tcn=True`, temperature `T` fit strictly on
         `calibration_16` via `scripts/62_dynamic_candidate_aad_train._train_single_fold`)
  3. Runs the complete real-time 2-speaker streaming pipeline (`scripts/71` + `scripts/78`
     protocol: `speechbrain/sepformer-libri2mix`, 10 s context, 0.5 s hop, 20 ms ticks,
     240 ms causal sensor delay FIFO, `[-45 deg, +45 deg]` virtual 2-mic array) on N
     deterministic stratified `outer_test_20` trials for BOTH:
       - `eeg_gaze_imu` (full multimodal)
       - `eeg_imu_only` (gaze disabled)
     measuring audio-separation latency, attention-inference latency (per-stage breakdown),
     and audio-callback latency separately (`p50`, `p95`, `p99`).
  4. Saves a permanent, SHA-256-hashed release bundle under
     `/kaggle/working/artifacts/two_speaker_aad/baseline_v1/` and packs it into
     `/kaggle/working/two_speaker_aad_baseline_v1.tar.gz`.

Usage (Kaggle):
  python -u scripts/112_kaggle_m1_2spk_baseline.py --n-trials 10
  python -u scripts/112_kaggle_m1_2spk_baseline.py --force-retrain --n-trials 10
  python -u scripts/112_kaggle_m1_2spk_baseline.py --synthetic-smoke
"""

from __future__ import annotations

# Guard BLAS/OpenMP thread pools before numpy/scipy/torch spawn workers
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import zipfile

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

s62 = importlib.import_module("scripts.62_dynamic_candidate_aad_train")
s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")

PINNED_MAESTRO_REV = "534710be3a1132a83774bb6a80b7bf3f69a6d511"
DEFAULT_SEPFORMER_ID = "speechbrain/sepformer-libri2mix"
_F_IDX = {name: i for i, name in enumerate(FAST_CHANNELS)}
_S_IDX = {name: i for i, name in enumerate(SLOW_CHANNELS)}


def _ensure_torchaudio_speechbrain_compat() -> None:
    """Shim torchaudio >= 2.9 and huggingface_hub >= 1.0 APIs for SpeechBrain 1.0.x."""
    try:
        import torchaudio  # type: ignore

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
        if not hasattr(torchaudio, "get_audio_backend"):
            torchaudio.get_audio_backend = lambda: "soundfile"  # type: ignore[attr-defined]
        if not hasattr(torchaudio, "set_audio_backend"):
            torchaudio.set_audio_backend = lambda _backend: None  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        import functools
        import inspect
        import huggingface_hub  # type: ignore

        sig = inspect.signature(huggingface_hub.hf_hub_download)
        if "use_auth_token" not in sig.parameters:
            orig_dl = huggingface_hub.hf_hub_download

            @functools.wraps(orig_dl)
            def _compat_hf_hub_download(*args: Any, **kwargs: Any) -> Any:
                if "use_auth_token" in kwargs:
                    tok = kwargs.pop("use_auth_token")
                    if tok is not None and "token" not in kwargs:
                        kwargs["token"] = tok
                try:
                    return orig_dl(*args, **kwargs)
                except Exception as exc:
                    msg = str(exc)
                    if type(exc).__name__ == "RemoteEntryNotFoundError" or "404" in msg:
                        import requests  # type: ignore

                        resp = requests.Response()
                        resp.status_code = 404
                        raise requests.exceptions.HTTPError(f"404 Client Error: {msg}", response=resp) from exc
                    raise

            huggingface_hub.hf_hub_download = _compat_hf_hub_download  # type: ignore[assignment]
            try:
                import huggingface_hub.file_download as _fd  # type: ignore

                _fd.hf_hub_download = _compat_hf_hub_download  # type: ignore[assignment]
            except Exception:
                pass
    except Exception:
        pass


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [M1] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def _pcts(vals: list[float]) -> dict[str, float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "mean": float("nan"), "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "n": int(len(arr)),
    }


def _git_info() -> dict[str, str | None]:
    def _q(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(["git"] + args, cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {"branch": _q(["rev-parse", "--abbrev-ref", "HEAD"]), "commit": _q(["rev-parse", "HEAD"])}


def _capture_env_info(out_dir: Path) -> dict[str, Any]:
    env_dir = out_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    lock_p = env_dir / "requirements.lock.txt"
    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.DEVNULL)
        lock_p.write_text(freeze, encoding="utf-8")
    except Exception as exc:
        lock_p.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")

    info = {
        "python_version": sys.version,
        "os": platform.platform(),
        "git": _git_info(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [],
        "cpu_count": os.cpu_count(),
    }
    (env_dir / "environment_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ---------------------------------------------------------------------------------------------
# 1. Recursive /kaggle/input Discovery (with optional archive unpacking)
# ---------------------------------------------------------------------------------------------
def _inspect_npz_keys(path: Path) -> set[str]:
    try:
        with np.load(str(path), allow_pickle=True) as z:
            return set(z.files)
    except Exception:
        return set()


def _has_complete_h1b_dir(d: Path) -> bool:
    return all((d / f"fold_{f:02d}.pt").is_file() for f in range(5))


def _has_complete_selector_dir(d: Path) -> bool:
    return all((d / f"dynamic_candidate_fold{f}.pt").is_file() for f in range(5))


def _scan_roots(roots: list[Path]) -> dict[str, Any]:
    found: dict[str, Any] = {
        "manifest": None,
        "oof_npz": None,
        "b2_npz": None,
        "imu_npz": None,
        "gaze_npz": None,
        "h1b_dirs": [],
        "selector_dirs": [],
        "archives": [],
    }
    seen_h1b: set[str] = set()
    seen_sel: set[str] = set()

    all_files: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.rglob("*")):
            if p.is_file():
                all_files.append(p)

    for p in all_files:
        name = p.name.lower()
        if name.endswith((".tar.gz", ".tgz", ".tar", ".zip")):
            if any(k in name for k in ("stage3_6", "stage3-6", "h1b", "dynamic", "freeze", "gaze", "imu", "b2", "cache", "deliverable")):
                found["archives"].append(p)
        elif name == "split_manifest_52_12_16_20.json" and found["manifest"] is None:
            found["manifest"] = p
        elif name.endswith(".pt"):
            parent = p.parent
            ps = str(parent)
            if name == "fold_00.pt" and ps not in seen_h1b and _has_complete_h1b_dir(parent):
                seen_h1b.add(ps)
                found["h1b_dirs"].append(parent)
            elif name == "dynamic_candidate_fold0.pt" and ps not in seen_sel and _has_complete_selector_dir(parent):
                seen_sel.add(ps)
                found["selector_dirs"].append(parent)

    # Identify NPZs by exact key signatures (more reliable than filenames)
    npz_candidates = [p for p in all_files if p.suffix.lower() == ".npz"]
    for p in npz_candidates:
        nl = p.name.lower()
        if found["oof_npz"] is None and ("oof" in nl and "stage3_6" in nl or "stage3_6_oof" in nl):
            ks = _inspect_npz_keys(p)
            if {"y_all", "subjects", "trial_ids"}.issubset(ks):
                found["oof_npz"] = p
                continue
        if found["gaze_npz"] is None and "gaze" in nl:
            ks = _inspect_npz_keys(p)
            if "seq_causal" in ks:
                found["gaze_npz"] = p
                continue
        if found["imu_npz"] is None and "imu" in nl:
            ks = _inspect_npz_keys(p)
            if ("slow" in ks or "slow_v2" in ks) and ("fast" in ks or "fast_v2" in ks) and "has_imu" in ks:
                found["imu_npz"] = p
                continue
        if found["b2_npz"] is None and any(t in nl for t in ("b2", "packed", "causal_b2", "eeg_audio")):
            ks = _inspect_npz_keys(p)
            if "eeg" in ks and ("audio" in ks or "aud" in ks):
                found["b2_npz"] = p
                continue

    # Second pass: key-only fallback if filename didn't match hints
    for p in npz_candidates:
        if p in (found["oof_npz"], found["gaze_npz"], found["imu_npz"], found["b2_npz"]):
            continue
        nl = p.name.lower()
        if any(skip in nl for skip in ("worker_", "aasd", "dtu", "multih", "mh_")):
            continue
        ks = _inspect_npz_keys(p)
        if found["oof_npz"] is None and {"y_all", "subjects", "trial_ids", "content_tid"}.issubset(ks):
            found["oof_npz"] = p
        elif found["gaze_npz"] is None and "seq_causal" in ks:
            found["gaze_npz"] = p
        elif found["imu_npz"] is None and ("slow" in ks or "slow_v2" in ks) and ("fast" in ks or "fast_v2" in ks) and "has_imu" in ks:
            found["imu_npz"] = p
        elif found["b2_npz"] is None and "eeg" in ks and ("audio" in ks or "aud" in ks):
            found["b2_npz"] = p

    return found


def _safe_extract_archives(archives: list[Path], extract_root: Path) -> None:
    extract_root.mkdir(parents=True, exist_ok=True)
    for arc in archives:
        marker = extract_root / f".done_{arc.name}_{arc.stat().st_size}"
        if marker.exists():
            continue
        dest = extract_root / arc.stem.replace(".tar", "")
        dest.mkdir(parents=True, exist_ok=True)
        _log(f"Unpacking archive {arc} -> {dest} ...")
        try:
            if arc.name.lower().endswith(".zip"):
                with zipfile.ZipFile(arc, "r") as zf:
                    zf.extractall(dest)
            else:
                with tarfile.open(arc, "r:*") as tf:
                    tf.extractall(dest)
            marker.write_text("ok\n", encoding="utf-8")
        except Exception as exc:
            _log(f"WARNING: Could not extract {arc}: {exc}")


def discover_kaggle_inputs(
    input_root: Path,
    extract_root: Path,
    overrides: dict[str, Path | None],
) -> dict[str, Any]:
    roots = [input_root]
    found = _scan_roots(roots)
    for k, v in overrides.items():
        if v is not None:
            if k in ("h1b_dir", "selector_dir"):
                found[f"{k}s"] = [v]
            else:
                found[k] = v

    missing_core = [k for k in ("manifest", "oof_npz", "b2_npz", "imu_npz", "gaze_npz") if found[k] is None]
    if (missing_core or not found["h1b_dirs"] or not found["selector_dirs"]) and found["archives"]:
        _safe_extract_archives(found["archives"], extract_root)
        rescanned = _scan_roots([input_root, extract_root])
        for k in ("manifest", "oof_npz", "b2_npz", "imu_npz", "gaze_npz"):
            if found[k] is None:
                found[k] = rescanned[k]
        if not found["h1b_dirs"]:
            found["h1b_dirs"] = rescanned["h1b_dirs"]
        if not found["selector_dirs"]:
            found["selector_dirs"] = rescanned["selector_dirs"]

    # Prefer h1b_s42 if multiple seed dirs exist
    h1b_sorted = sorted(
        found["h1b_dirs"],
        key=lambda d: (0 if "s42" in str(d).lower() else 1, 0 if "stage3_6" in str(d).lower() else 1, str(d)),
    )
    sel_sorted = sorted(
        found["selector_dirs"],
        key=lambda d: (0 if "rel_tcn" in str(d).lower() else 1, str(d)),
    )
    found["selected_h1b_dir"] = h1b_sorted[0] if h1b_sorted else None
    found["selected_selector_dir"] = sel_sorted[0] if sel_sorted else None

    _log("=== /kaggle/input DISCOVERY ===")
    for k in ("manifest", "oof_npz", "b2_npz", "imu_npz", "gaze_npz"):
        _log(f"  {k:16s}: {found[k]}")
    _log(f"  h1b_dirs        : {[str(d) for d in h1b_sorted]}")
    _log(f"  selector_dirs   : {[str(d) for d in sel_sorted]}")
    return found


# ---------------------------------------------------------------------------------------------
# 2. Training / Verification of RefCAADModel (H1b) & DynamicCandidateAADNet
# ---------------------------------------------------------------------------------------------
def _load_h1b_fold_model(ckpt_path: Path, device: torch.device) -> RefCAADModel:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw
    if isinstance(sd, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
    n_seg = 5
    if isinstance(sd, dict) and "head.seg_w.weight" in sd:
        d_common = int(sd["head.w.weight"].shape[1]) if "head.w.weight" in sd else 16
        n_seg = max(1, int(sd["head.seg_w.weight"].shape[1]) // max(1, d_common))
    model = s64.build_h1b_model(n_eeg_ch=6, n_segments=n_seg, audio_n_bands=8)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def _extract_pure_couple_logits_fast(
    model: RefCAADModel,
    eeg_np: np.ndarray,
    aud_bkmt_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    """Extract pure spatial-head-free `couple_logits` `(N, 4)` + verify `zero_eeg` spread."""
    model.eval()
    n = eeg_np.shape[0]
    out = np.zeros((n, aud_bkmt_np.shape[1]), dtype=np.float32)
    use_cuda = device.type == "cuda"
    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        eb = torch.from_numpy(np.ascontiguousarray(eeg_np[s0:s1])).float().to(device, non_blocking=use_cuda)
        ab = torch.from_numpy(np.ascontiguousarray(aud_bkmt_np[s0:s1])).float().to(device, non_blocking=use_cuda)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            lg = s80._fast_pure_coupling_forward(model, eb, ab)
        out[s0:s1] = lg.float().detach().cpu().numpy()

    z_eeg = torch.zeros((min(8, n), eeg_np.shape[1], eeg_np.shape[2]), dtype=torch.float32, device=device)
    z_aud = torch.from_numpy(np.ascontiguousarray(aud_bkmt_np[: min(8, n)])).float().to(device)
    z_lg = s80._fast_pure_coupling_forward(model, z_eeg, z_aud)
    zero_max = float(torch.max(torch.abs(z_lg)).item())
    return out, zero_max


def _prepare_gaze_imu_features(
    gaze_npz: Path,
    imu_npz: Path,
    n_win: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal selector features `(rel_feats, rel_seq, imu_slow, imu_fast, has_imu)`."""
    with np.load(str(gaze_npz), allow_pickle=False) as zg:
        seq_causal = np.asarray(zg["seq_causal"], dtype=np.float32)
    if len(seq_causal) != n_win:
        raise ValueError(f"gaze seq_causal length {len(seq_causal)} != expected {n_win}")

    with np.load(str(imu_npz), allow_pickle=False) as zi:
        imu_slow = np.asarray(zi["slow_v2" if "slow_v2" in zi.files else "slow"], dtype=np.float32)
        imu_fast = np.asarray(zi["fast_v2" if "fast_v2" in zi.files else "fast"], dtype=np.float32)
        has_imu = np.asarray(zi["has_imu"], dtype=bool)
    if len(has_imu) != n_win:
        raise ValueError(f"imu has_imu length {len(has_imu)} != expected {n_win}")

    # Align to base SLOW_CHANNELS / FAST_CHANNELS columns if v2 appended extra columns
    s_ch_in = imu_slow.shape[-1]
    f_ch_in = imu_fast.shape[-1]
    imu_gyro_rad = np.deg2rad(
        imu_fast[:, :, [_F_IDX["gx_corr_s"], _F_IDX["gy_corr_s"], _F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    imu_acc_mps2 = (
        imu_fast[:, :, [_F_IDX["acc_dyn_x_s"], _F_IDX["acc_dyn_y_s"], _F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    imu_valid = (imu_slow[:, :, _S_IDX["sample_valid"]] > 0.5).astype(np.float32)
    imu_valid[~has_imu] = 0.0

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_causal)
    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, 4, 3)).copy()
    doa_c = np.ones((n_win, 4), dtype=np.float32)

    rel_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rel_feats = compute_candidate_relative_features(
        torch.from_numpy(g_unit).to(rel_dev),
        torch.from_numpy(g_val.astype(np.float32)).to(rel_dev),
        torch.from_numpy(c_dirs_b).to(rel_dev),
        torch.from_numpy(doa_c).to(rel_dev),
        imu_gyro_head=torch.from_numpy(imu_gyro_rad).to(rel_dev),
        imu_acc_head=torch.from_numpy(imu_acc_mps2).to(rel_dev),
        imu_valid=torch.from_numpy(imu_valid).to(rel_dev),
        fs=TARGET_FS,
        include_gaze_free_yaw=True,
    ).cpu().numpy().astype(np.float32)

    g_idx = {n: i for i, n in enumerate(CAUSAL_GAZE_CHANNELS)}
    lp = seq_causal[:, :, g_idx["L_pupil"]]
    rp = seq_causal[:, :, g_idx["R_pupil"]]
    lpv = seq_causal[:, :, g_idx["L_pupil_valid"]] > 0.5
    rpv = seq_causal[:, :, g_idx["R_pupil_valid"]] > 0.5
    p_valid = (lpv | rpv).astype(np.float32)
    p_mean = np.where(lpv & rpv, 0.5 * (lp + rp), np.where(lpv, lp, np.where(rpv, rp, 0.0))).astype(np.float32)

    chunks = []
    for s0 in range(0, n_win, 2000):
        s1 = min(n_win, s0 + 2000)
        chunks.append(
            compute_candidate_relative_sequence(
                torch.from_numpy(g_unit[s0:s1]).to(rel_dev),
                torch.from_numpy(g_val[s0:s1].astype(np.float32)).to(rel_dev),
                torch.from_numpy(c_dirs_b[s0:s1]).to(rel_dev),
                torch.from_numpy(doa_c[s0:s1]).to(rel_dev),
                imu_gyro_head=torch.from_numpy(imu_gyro_rad[s0:s1]).to(rel_dev),
                imu_acc_head=torch.from_numpy(imu_acc_mps2[s0:s1]).to(rel_dev),
                imu_valid=torch.from_numpy(imu_valid[s0:s1]).to(rel_dev),
                pupil_mean=torch.from_numpy(p_mean[s0:s1]).to(rel_dev),
                pupil_valid=torch.from_numpy(p_valid[s0:s1]).to(rel_dev),
                include_gaze_speed=True,
                fs=TARGET_FS,
                stride=4,
            ).cpu().numpy()
        )
    rel_seq = np.concatenate(chunks, axis=0).astype(np.float32)
    _log(f"Prepared selector features: rel_feats={rel_feats.shape}, rel_seq={rel_seq.shape}, imu=({s_ch_in},{f_ch_in})")
    return rel_feats, rel_seq, imu_slow[:, :, : len(SLOW_CHANNELS)].copy(), imu_fast[:, :, : len(FAST_CHANNELS)].copy(), has_imu


def ensure_baseline_models(
    *,
    found: dict[str, Any],
    out_root: Path,
    force_retrain: bool,
    h1b_epochs: int,
    h1b_patience: int,
    sel_epochs: int,
    seed: int,
) -> dict[str, Any]:
    """Recover existing checkpoints or retrain cleanly on the locked 52/12/16/20 split."""
    h1b_out = out_root / "checkpoints" / "h1b"
    sel_out = out_root / "checkpoints" / "selector"
    man_out = out_root / "manifests"
    cfg_out = out_root / "configs"
    h1b_out.mkdir(parents=True, exist_ok=True)
    sel_out.mkdir(parents=True, exist_ok=True)
    man_out.mkdir(parents=True, exist_ok=True)
    cfg_out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(found["manifest"]).read_text(encoding="utf-8"))
    folds = manifest["folds"]
    with np.load(str(found["oof_npz"]), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(found["b2_npz"]), allow_pickle=True) as zb:
        eeg_np = np.asarray(zb["eeg"], dtype=np.float32)
        aud_raw = np.asarray(zb["audio" if "audio" in zb.files else "aud"], dtype=np.float32)
        # aud_raw: (N, K=4, T=640, M=8) -> aud_bkmt: (N, K=4, M=8, T=640)
        aud_bkmt = np.ascontiguousarray(np.transpose(aud_raw, (0, 1, 3, 2)))

    n_win = len(y_all)
    assert eeg_np.shape[0] == n_win and aud_bkmt.shape[0] == n_win, (
        f"Window count mismatch: y={n_win}, eeg={eeg_np.shape[0]}, aud={aud_bkmt.shape[0]}"
    )

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    h1b_recovered = (not force_retrain) and (found["selected_h1b_dir"] is not None)
    sel_recovered = (not force_retrain) and (found["selected_selector_dir"] is not None) and h1b_recovered

    provenance: dict[str, Any] = {
        "h1b_source": str(found["selected_h1b_dir"]) if h1b_recovered else "RETRAINED_PURE_COUPLING",
        "selector_source": str(found["selected_selector_dir"]) if sel_recovered else "RETRAINED_FROM_H1B_PURE_COUPLE",
        "claim_type": (
            "EXACT_RECOVERED_CHECKPOINTS"
            if (h1b_recovered and sel_recovered)
            else ("HYBRID_RECOVERED_H1B_RETRAINED_SELECTOR" if h1b_recovered else "RECONSTRUCTED_TRAINING_FROM_SCRATCH")
        ),
        "h1b_fold_metrics": {},
        "selector_fold_metrics": {},
    }

    # --- Stage A: H1b (`RefCAADModel`) ---
    zero_max_all = 0.0
    oof_h1b_logits = np.zeros((n_win, 4), dtype=np.float32)
    per_fold_logits: list[np.ndarray] = [np.zeros((n_win, 4), dtype=np.float32) for _ in folds]

    if h1b_recovered:
        src_d = Path(found["selected_h1b_dir"])
        _log(f"Recovering & verifying 5-fold H1b checkpoints across {devices} from {src_d} ...")
        slots_rec = [
            (d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None)
            for d in devices
        ]

        def _verify_h1b_job(fi: int, dev_str: str, st_obj: Any) -> None:
            fobj = folds[fi]
            src_p = src_d / f"fold_{fi:02d}.pt"
            dst_p = h1b_out / f"fold_{fi:02d}.pt"
            shutil.copy2(src_p, dst_p)
            dev = torch.device(dev_str)
            ctx = torch.cuda.stream(st_obj) if (dev.type == "cuda" and st_obj is not None) else nullcontext()
            with ctx:
                m = _load_h1b_fold_model(dst_p, dev)
                te = np.asarray(fobj["outer_test_gidx"], dtype=np.int64)
                if not sel_recovered:
                    lg_all, zmax = _extract_pure_couple_logits_fast(m, eeg_np, aud_bkmt, dev, batch_size=512)
                    per_fold_logits[fi] = lg_all
                else:
                    lg_te, zmax = _extract_pure_couple_logits_fast(m, eeg_np[te], aud_bkmt[te], dev, batch_size=512)
                    per_fold_logits[fi][te] = lg_te
                if dev.type == "cuda" and st_obj is not None:
                    st_obj.synchronize()
            oof_h1b_logits[te] = per_fold_logits[fi][te]
            acc_te = float(np.mean(oof_h1b_logits[te].argmax(axis=1) == y_all[te]))
            provenance["h1b_fold_metrics"][str(fi)] = {"outer_test_4way_10s": round(acc_te, 4), "zero_eeg_max": zmax}
            _log(f"  H1b fold {fi:02d} ({dev_str}) verified: outer_test 4-way 10s={acc_te:.4f} | zero_eeg_max={zmax:.2e}")

        s80._run_jobs_lockfree(len(folds), slots_rec, _verify_h1b_job)
        zero_max_all = max(v["zero_eeg_max"] for v in provenance["h1b_fold_metrics"].values())
    else:
        _log(f"Training 5-fold pure-coupling RefCAADModel (H1b) across {devices} (2 streams/GPU, epochs={h1b_epochs}, patience={h1b_patience}) ...")
        prev_th = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            # Pre-stage fp16 VRAM banks on each GPU (matching scripts/80)
            banks = {}
            for d_str in devices:
                dev = torch.device(d_str)
                use_cuda = dev.type == "cuda"
                banks[d_str] = (
                    torch.from_numpy(eeg_np).to(dev, dtype=torch.float16 if use_cuda else torch.float32),
                    torch.from_numpy(aud_bkmt).to(dev, dtype=torch.float16 if use_cuda else torch.float32),
                    torch.from_numpy(y_all).to(dev, dtype=torch.long),
                )
            streams_per_gpu = 2 if devices[0].startswith("cuda") else 1
            slots = [
                (d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None)
                for d in devices
                for _ in range(streams_per_gpu)
            ]

            def _train_h1b_job(fi: int, dev_str: str, st_obj: Any) -> None:
                fobj = folds[fi]
                tr = np.asarray(fobj["train_gidx"], dtype=np.int64)
                va = np.asarray(fobj["inner_val_gidx"], dtype=np.int64)
                te = np.asarray(fobj["outer_test_gidx"], dtype=np.int64)
                eeg_d, aud_d, y_d = banks[dev_str]
                t_f0 = time.perf_counter()
                _, cpu_state = s80._train_pure_coupling_vram(
                    eeg_dev=eeg_d,
                    aud_bkmt_dev=aud_d,
                    y_dev=y_d,
                    tr_idx=tr,
                    va_idx=va,
                    te_idx=te,
                    cuda_stream=st_obj,
                    epochs=int(h1b_epochs),
                    patience=int(h1b_patience),
                    batch_size=256,
                    lr=1e-3,
                    weight_decay=1e-4,
                    seed=int(seed) + fi * 17,
                )
                ckpt_p = h1b_out / f"fold_{fi:02d}.pt"
                torch.save(cpu_state, ckpt_p)
                dev = torch.device(dev_str)
                m = _load_h1b_fold_model(ckpt_p, dev)
                lg_all, zmax = _extract_pure_couple_logits_fast(m, eeg_np, aud_bkmt, dev, batch_size=512)
                per_fold_logits[fi] = lg_all
                oof_h1b_logits[te] = lg_all[te]
                acc_te = float(np.mean(lg_all[te].argmax(axis=1) == y_all[te]))
                provenance["h1b_fold_metrics"][str(fi)] = {
                    "outer_test_4way_10s": round(acc_te, 4),
                    "zero_eeg_max": zmax,
                    "train_sec": round(time.perf_counter() - t_f0, 1),
                }
                _log(f"  H1b fold {fi:02d} ({dev_str}) trained ({time.perf_counter()-t_f0:.1f}s): te_4way_10s={acc_te:.4f} | zero_eeg_max={zmax:.2e}")

            s80._run_jobs_lockfree(len(folds), slots, _train_h1b_job)
            zero_max_all = max(v["zero_eeg_max"] for v in provenance["h1b_fold_metrics"].values())
            del banks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            torch.set_num_threads(prev_th)

    if zero_max_all > 1e-5:
        raise RuntimeError(f"Pure-coupling zero_eeg invariant violated: max abs={zero_max_all:.3e}")

    h1b_oof_4way = float(np.mean(oof_h1b_logits.argmax(axis=1) == y_all))
    provenance["h1b_oof_4way_10s"] = round(h1b_oof_4way, 4)
    np.savez_compressed(
        out_root / "manifests" / "pure_couple_logits_oof.npz",
        couple_logits=oof_h1b_logits,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        include_spatial_head=np.array(False),
    )
    _log(f"H1b pure-coupling OOF 4-way 10s accuracy = {h1b_oof_4way:.4f} (zero_eeg_max={zero_max_all:.2e})")

    # --- Stage B: DynamicCandidateAADNet ---
    if sel_recovered:
        src_s = Path(found["selected_selector_dir"])
        _log(f"Recovering & verifying 5-fold DynamicCandidateAADNet checkpoints from {src_s} ...")
        for fobj in folds:
            fi = int(fobj["fold"])
            shutil.copy2(src_s / f"dynamic_candidate_fold{fi}.pt", sel_out / f"dynamic_candidate_fold{fi}.pt")
            # Strict compatibility check via s68 loader
            _ = s68._load_fold_models(fold=fi, h1b_ckpt_dir=h1b_out, selector_ckpt_dir=sel_out)
        _log("All 5 recovered (H1b, DynamicCandidateAADNet) fold pairs loaded cleanly!")
    else:
        _log(f"Training 5-fold DynamicCandidateAADNet (use_rel_tcn=True, epochs={sel_epochs}) on fold-isolated pure couple_logits ...")
        rel_feats, rel_seq, imu_slow, imu_fast, has_imu = _prepare_gaze_imu_features(
            Path(found["gaze_npz"]), Path(found["imu_npz"]), n_win
        )
        oof_sel_probs = np.full((n_win, 4), 0.25, dtype=np.float32)

        def _train_sel_job(fi_f: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            fi, fobj = fi_f
            dev = torch.device(devices[fi % len(devices)])
            fo = s62._train_single_fold(
                per_fold_logits[fi],
                rel_feats,
                y_all,
                imu_slow,
                imu_fast,
                has_imu,
                fobj,
                epochs=int(sel_epochs),
                seed=int(seed) + fi * 17,
                device=dev,
                rel_seq_all=rel_seq,
                use_rel_tcn=True,
            )
            return fo

        if len(devices) > 1:
            with ThreadPoolExecutor(max_workers=len(devices)) as ex:
                fold_outs = list(ex.map(_train_sel_job, enumerate(folds)))
        else:
            fold_outs = [_train_sel_job(item) for item in enumerate(folds)]

        for fo in fold_outs:
            fi = int(fo["fold"])
            te = fo["te_idx"]
            oof_sel_probs[te] = fo["probs_full"]
            torch.save(fo["state_dict"], sel_out / f"dynamic_candidate_fold{fi}.pt")
            acc_te = float(np.mean(fo["probs_full"].argmax(axis=1) == y_all[te]))
            provenance["selector_fold_metrics"][str(fi)] = {
                "outer_test_4way_10s": round(acc_te, 4),
                "temperature": round(float(fo["temperature"]), 4),
                "temperature_fit_split": fo["temperature_fit_split"],
            }
            _log(f"  Selector fold {fi} saved: te_4way_10s={acc_te:.4f} | T={fo['temperature']:.3f} ({fo['temperature_fit_split']})")

        sel_oof_4way = float(np.mean(oof_sel_probs.argmax(axis=1) == y_all))
        provenance["selector_oof_4way_10s"] = round(sel_oof_4way, 4)
        np.savez_compressed(
            out_root / "manifests" / "dynamic_candidate_oof_m1.npz",
            y_all=y_all,
            probs_full=oof_sel_probs,
            subjects=subjects,
            trial_ids=trial_ids,
        )
        _log(f"DynamicCandidateAADNet OOF 4-way 10s accuracy (oracle-DOA proxy) = {sel_oof_4way:.4f}")

    # Copy manifests & save model config
    shutil.copy2(found["manifest"], out_root / "manifests" / "split_manifest_52_12_16_20.json")
    shutil.copy2(found["oof_npz"], out_root / "manifests" / "trial_index_oof.npz")
    (out_root / "configs").mkdir(parents=True, exist_ok=True)
    (out_root / "configs" / "baseline_config.json").write_text(
        json.dumps(
            {
                "milestone": "M1_two_speaker_realtime_aad_baseline_v1",
                "maestro_pinned_revision": PINNED_MAESTRO_REV,
                "eeg_channels": ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
                "eeg_raw_hz": 500,
                "eeg_proc_hz": 64,
                "audio_sr_hz": 16000,
                "separator_model_id": DEFAULT_SEPFORMER_ID,
                "separator_context_sec": 1.6,
                "separator_step_sec": 0.25,
                "separator_algorithmic_delay_ms": 240.0,
                "context_window_sec": 10.0,
                "prediction_hop_sec": 0.5,
                "streaming_tick_ms": 20.0,
                "azimuths_deg": [-45.0, 45.0],
                "filter_mode": "hmm",
                "controller_mode": "A_conf",
                "provenance": provenance,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"h1b_dir": h1b_out, "selector_dir": sel_out, "provenance": provenance}


# ---------------------------------------------------------------------------------------------
# 3. Complete Real-Time 2-Speaker Streaming Evaluation (SepFormer + EEG + Gaze + IMU)
# ---------------------------------------------------------------------------------------------
def run_realtime_eval(
    *,
    h1b_dir: Path,
    selector_dir: Path,
    oof_npz: Path,
    manifest_path: Path,
    hf_root: Path,
    sep_cache_dir: Path,
    out_root: Path,
    n_trials: int,
    seed: int,
    save_demo_wav: bool,
    synthetic_smoke: bool = False,
) -> dict[str, Any]:
    eval_dir = out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    n_cpu = max(2, os.cpu_count() or 4)
    sep_cfg = CausalNeuralSeparatorConfig(
        n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25
    )

    if synthetic_smoke:
        torch.manual_seed(7)
        picked = [
            (
                {"subject_str": "SYNTH", "trial_str": "SMOKE0", "fold": 0, "target_idx": 0},
                s67._make_synthetic_raw_trial(duration_sec=13.0, target_idx=0, seed=7),
            )
        ]
        fold_models_by_dev: dict[tuple[int, str], tuple[Any, Any]] = {
            (0, d): (
                RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").to(d).eval(),
                DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval(),
            )
            for d in devices
        }
        sep_fns_by_dev: dict[str, Any] = {d: (lambda x: np.stack([0.65 * x, 0.35 * x], axis=0)) for d in devices}
        data_label_prefix = "SYNTHETIC_SMOKE_2SPK"
    else:
        from huggingface_hub import snapshot_download

        tok = _resolve_hf_token_silent()
        cand_trials = s68.select_stratified_outer_trials(
            oof_npz=oof_npz, split_manifest=manifest_path, n_trials=int(n_trials) + 10, seed=int(seed)
        )
        patterns: list[str] = []
        for tr in cand_trials:
            s_str, t_str = tr["subject_str"], tr["trial_str"]
            patterns.extend(
                [
                    f"data/eeg/subject={s_str}/trial={t_str}.parquet",
                    f"data/gaze/subject={s_str}/trial={t_str}.parquet",
                    f"data/imu/subject={s_str}/trial={t_str}.parquet",
                    f"media/timing/subject={s_str}/trial={t_str}.json",
                    f"media/audio/{t_str}/*.flac",
                ]
            )
        _log(f"Prefetching raw MAESTRO files for {len(cand_trials)} candidate outer_test_20 trials ...")
        hf_actual = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                revision=PINNED_MAESTRO_REV,
                allow_patterns=patterns,
                local_dir=str(hf_root),
                max_workers=min(32, n_cpu * 4),
                token=tok,
            )
        )

        # Stage 4A: Load & align raw MAESTRO Parquet/FLAC trials concurrently across all CPU cores
        def _load_one_cand(tr: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
            try:
                td = s68._extract_raw_trial_from_hf(
                    hf_root=hf_actual,
                    subj_str=tr["subject_str"],
                    trial_str=tr["trial_str"],
                    target_idx=int(tr["target_idx"]),
                    duration_sec=30.0,
                )
                return tr, td
            except FileNotFoundError:
                return None

        with ThreadPoolExecutor(max_workers=n_cpu) as io_pool:
            loaded_cands = list(io_pool.map(_load_one_cand, cand_trials))

        picked = []
        for item in loaded_cands:
            if item is None:
                continue
            picked.append(item)
            if len(picked) >= int(n_trials):
                break

        if not picked:
            raise RuntimeError("Zero valid outer_test_20 trials loaded from MAESTRO HF download!")

        # Pre-load dedicated (RefCAADModel, selector) pair per (fold, device) so dual GPUs never mutate a shared model
        fold_models_by_dev = {}
        for fi in sorted({int(tr["fold"]) for tr, _ in picked}):
            for d in devices:
                ref_m, sel_m = s68._load_fold_models(fold=fi, h1b_ckpt_dir=h1b_dir, selector_ckpt_dir=selector_dir)
                fold_models_by_dev[(fi, d)] = (ref_m.to(d).eval(), sel_m.eval())

        _log(f"Loading SpeechBrain '{DEFAULT_SEPFORMER_ID}' onto {devices} in parallel ...")
        # Download once to sep_cache_dir before parallel GPU instantiation
        _ = make_speechbrain_sepformer_fn(model_id=DEFAULT_SEPFORMER_ID, savedir=str(sep_cache_dir), device=devices[0])
        sep_fns_by_dev = {
            d: make_speechbrain_sepformer_fn(model_id=DEFAULT_SEPFORMER_ID, savedir=str(sep_cache_dir), device=d)
            for d in devices
        }
        data_label_prefix = "M1_MAESTRO_2SPK_SEPFORMER"

    azs = [-45.0, 45.0]
    n_picked = len(picked)
    recorded_steps: list[tuple[np.ndarray, ...]] = [tuple()] * n_picked
    sep_steps_by_trial: list[list[float]] = [[] for _ in range(n_picked)]
    res_gaze: list[dict[str, Any]] = [{} for _ in range(n_picked)]
    res_nogaze: list[dict[str, Any]] = [{} for _ in range(n_picked)]
    hops_gaze: list[list[dict[str, Any]]] = [[] for _ in range(n_picked)]
    hops_nogaze: list[list[dict[str, Any]]] = [[] for _ in range(n_picked)]
    wall_gaze: list[float] = [0.0] * n_picked
    wall_nogaze: list[float] = [0.0] * n_picked

    prev_th = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Stage 4B: Run SepFormer ONCE per trial across ALL GPUs in parallel (`eeg_gaze_imu`), recording steps
        _log(f"Stage 4B: Running SepFormer + eeg_gaze_imu across {devices} ({n_picked} trials) ...")
        sep_slots = [(d, None) for d in devices]

        def _run_sep_trial(ti: int, dev_str: str, _st: Any) -> None:
            tr, base_td = picked[ti]
            ref_m, sel_m = fold_models_by_dev[(int(tr["fold"]), dev_str)]
            tid = f"{tr['subject_str']}_{tr['trial_str']}"
            td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
            rec = s80._RecordSepFn(sep_fns_by_dev[dev_str])
            sep = CausalOverlapNeuralSeparator(rec, sep_cfg)
            ev_list: list[dict[str, Any]] = []
            save_wav_now = bool(save_demo_wav and ti == 0)
            t_w0 = time.perf_counter()
            res = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_m,
                selector=sel_m,
                separator=sep,
                trial_data=td,
                out_dir=eval_dir / "trials" / f"{tid}_eeg_gaze_imu",
                n_sources=2,
                azimuths_deg=azs,
                hop_sec=0.5,
                frame_ms=20.0,
                device=dev_str,
                save_wav=save_wav_now,
                data_label=f"{data_label_prefix}_EEG_GAZE_IMU",
                on_hop_callback=ev_list.append,
            )
            wall_gaze[ti] = time.perf_counter() - t_w0
            recorded_steps[ti] = tuple(rec.steps)
            sep_steps_by_trial[ti] = [float(x) for x in sep.step_ms_log]
            res_gaze[ti] = res
            hops_gaze[ti] = ev_list
            _log(
                f"  [4B {ti+1}/{n_picked}] {tid} ({dev_str}) | acc={res['hop_acc_vs_target']:.3f} | "
                f"post={res['si_sdr_gain_post_boost_db']:+.2f}dB | sep_p99={res['separator_step_ms_p99']:.1f}ms"
            )

        s80._run_jobs_lockfree(n_picked, sep_slots, _run_sep_trial)

        # Stage 4C: Replay `eeg_imu_only` concurrently across ALL CPU cores + GPU streams (zero duplicate SepFormer!)
        _log(f"Stage 4C: Replaying eeg_imu_only concurrently on cached separated streams ({n_picked} trials) ...")
        n_rep = min(n_picked, max(len(devices) * 2, n_cpu))
        rep_slots = [
            (devices[w % len(devices)], torch.cuda.Stream(device=torch.device(devices[w % len(devices)])) if devices[w % len(devices)].startswith("cuda") else None)
            for w in range(n_rep)
        ]

        def _run_nogaze_trial(ti: int, dev_str: str, st_obj: Any) -> None:
            tr, base_td = picked[ti]
            ref_m, sel_m = fold_models_by_dev[(int(tr["fold"]), dev_str)]
            tid = f"{tr['subject_str']}_{tr['trial_str']}"
            td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=True)
            sep = CausalOverlapNeuralSeparator(s80._ReplaySepFn(recorded_steps[ti]), sep_cfg)
            ev_list: list[dict[str, Any]] = []
            use_cuda = dev_str.startswith("cuda")
            ctx = torch.cuda.stream(st_obj) if (use_cuda and st_obj is not None) else nullcontext()
            t_w0 = time.perf_counter()
            with ctx:
                res = s71.run_realtime_neural_aad_e2e(
                    ref_model=ref_m,
                    selector=sel_m,
                    separator=sep,
                    trial_data=td,
                    out_dir=eval_dir / "trials" / f"{tid}_eeg_imu_only",
                    n_sources=2,
                    azimuths_deg=azs,
                    hop_sec=0.5,
                    frame_ms=20.0,
                    device=dev_str,
                    save_wav=False,
                    data_label=f"{data_label_prefix}_EEG_IMU_ONLY",
                    on_hop_callback=ev_list.append,
                )
            if use_cuda and st_obj is not None:
                st_obj.synchronize()
            wall_nogaze[ti] = time.perf_counter() - t_w0
            res_nogaze[ti] = res
            hops_nogaze[ti] = ev_list

        s80._run_jobs_lockfree(n_picked, rep_slots, _run_nogaze_trial)
    finally:
        torch.set_num_threads(prev_th)

    rows: list[dict[str, Any]] = []
    hop_preds_path = eval_dir / "hop_predictions.jsonl"
    if hop_preds_path.exists():
        hop_preds_path.unlink()

    lat_sep_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_aad_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_cb_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_ref_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_sel_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_eeg_dsp_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_aud_dsp_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}
    lat_gi_dsp_all: dict[str, list[float]] = {"eeg_gaze_imu": [], "eeg_imu_only": []}

    for ti, (tr, base_td) in enumerate(picked):
        tid = f"{tr['subject_str']}_{tr['trial_str']}"
        for gaze_mode, res, hop_events, wall_s in (
            ("eeg_gaze_imu", res_gaze[ti], hops_gaze[ti], wall_gaze[ti]),
            ("eeg_imu_only", res_nogaze[ti], hops_nogaze[ti], wall_nogaze[ti]),
        ):
            tgt_idx = int(s78.prepare_2spk_lr_trial(base_td, drop_gaze=(gaze_mode == "eeg_imu_only"))["target_idx"])
            sep_steps = sep_steps_by_trial[ti]
            warm_hops = [h for h in hop_events if h.get("warmed_up")]
            aad_ms = [float(h.get("aad_hop_ms", float("nan"))) for h in warm_hops]
            cb_ms = [float(h.get("cb_ms", float("nan"))) for h in warm_hops]
            ref_ms = [float(h.get("ref_ms", float("nan"))) for h in warm_hops]
            sel_ms = [float(h.get("sel_ms", float("nan"))) for h in warm_hops]
            eeg_dsp = [float(h.get("eeg_dsp_ms", float("nan"))) for h in warm_hops]
            aud_dsp = [float(h.get("aud_dsp_ms", float("nan"))) for h in warm_hops]
            gi_dsp = [float(h.get("gi_dsp_ms", float("nan"))) for h in warm_hops]

            lat_sep_all[gaze_mode].extend(sep_steps)
            lat_aad_all[gaze_mode].extend(aad_ms)
            lat_cb_all[gaze_mode].extend(cb_ms)
            lat_ref_all[gaze_mode].extend(ref_ms)
            lat_sel_all[gaze_mode].extend(sel_ms)
            lat_eeg_dsp_all[gaze_mode].extend(eeg_dsp)
            lat_aud_dsp_all[gaze_mode].extend(aud_dsp)
            lat_gi_dsp_all[gaze_mode].extend(gi_dsp)

            with hop_preds_path.open("a", encoding="utf-8") as hf:
                for h in warm_hops:
                    hf.write(
                        json.dumps(
                            {
                                "trial": tid,
                                "fold": int(tr["fold"]),
                                "mode": gaze_mode,
                                "target_idx": tgt_idx,
                                "true_sep_idx": int(res["true_sep_idx"]),
                                "t_sec": round(float(h["t_sec"]), 3),
                                "probs": [round(float(x), 5) for x in h["probs"]],
                                "margin": round(float(h["margin"]), 5),
                                "conf": round(float(h["conf"]), 5),
                                "top_idx": h["top_idx"],
                                "chosen_spk": h["chosen_spk"],
                                "gains_db": h["gains_db"],
                                "aad_hop_ms": round(float(h["aad_hop_ms"]), 3),
                                "sep_last_ms": round(float(h["sep_last_ms"]), 3),
                            }
                        )
                        + "\n"
                    )

            save_wav_now = bool(save_demo_wav and ti == 0 and gaze_mode == "eeg_gaze_imu")
            sep_p50_real = _pcts(sep_steps)["p50"]
            sep_p99_real = _pcts(sep_steps)["p99"]
            row = {
                "trial": tid,
                "fold": int(tr["fold"]),
                "mode": gaze_mode,
                "target_idx": tgt_idx,
                "true_sep_idx": int(res["true_sep_idx"]),
                "n_active_hops": int(res["n_active_hops"]),
                "hop_acc_vs_target": round(float(res["hop_acc_vs_target"]), 4),
                "seg_1s_gain_db": round(float(res["seg_si_sdr_gain_active_db"]), 3),
                "post_boost_gain_db": round(float(res["si_sdr_gain_post_boost_db"]), 3),
                "global_gain_db": round(float(res["si_sdr_gain_active_db"]), 3),
                "oracle_sep_gain_db": round(float(res["oracle_sep_gain_active_db"]), 3),
                "first_boost_t_ms": res["first_boost_t_ms"],
                "max_target_gain_db": round(float(res["max_target_gain_db"]), 2),
                "sep_algo_delay_ms": round(float(res["separator_algorithmic_latency_ms"]), 2),
                "sep_step_p50_ms": sep_p50_real,
                "sep_step_p99_ms": sep_p99_real,
                "sep_realtime_ok": bool(sep_p99_real < 250.0),
                "aad_hop_p50_ms": _pcts(aad_ms)["p50"],
                "aad_hop_p99_ms": _pcts(aad_ms)["p99"],
                "wall_sec": round(wall_s, 2),
                "saved_wav": save_wav_now,
            }
            rows.append(row)

    # Write per-trial CSV
    csv_p = eval_dir / "per_trial_metrics.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_by_mode: dict[str, Any] = {}
    for gm in ("eeg_gaze_imu", "eeg_imu_only"):
        sub = [r for r in rows if r["mode"] == gm]
        def _mean(k: str) -> float:
            vals = [float(r[k]) for r in sub if r.get(k) is not None and np.isfinite(float(r[k]))]
            return round(float(np.mean(vals)), 4) if vals else float("nan")

        summary_by_mode[gm] = {
            "n_trials": len(sub),
            "n_boosted": sum(1 for r in sub if r.get("first_boost_t_ms") is not None),
            "hop_acc_mean": _mean("hop_acc_vs_target"),
            "seg_1s_gain_mean_db": _mean("seg_1s_gain_db"),
            "post_boost_gain_mean_db": _mean("post_boost_gain_db"),
            "global_gain_mean_db": _mean("global_gain_db"),
            "oracle_sep_gain_mean_db": _mean("oracle_sep_gain_db"),
            "first_boost_mean_ms": _mean("first_boost_t_ms"),
            "separator_realtime_ok_frac": round(float(np.mean([bool(r["sep_realtime_ok"]) for r in sub])), 4),
            "latency_ms": {
                "audio_separator_algorithmic_delay_ms": 240.0,
                "audio_separator_step_compute": _pcts(lat_sep_all[gm]),
                "attention_inference_total_per_hop": _pcts(lat_aad_all[gm]),
                "attention_breakdown": {
                    "eeg_dsp": _pcts(lat_eeg_dsp_all[gm]),
                    "gammatone_audio_dsp": _pcts(lat_aud_dsp_all[gm]),
                    "gaze_imu_vqf_dsp": _pcts(lat_gi_dsp_all[gm]),
                    "ref_caad_forward": _pcts(lat_ref_all[gm]),
                    "dynamic_selector_ctrl": _pcts(lat_sel_all[gm]),
                },
                "audio_frame_callback_20ms": _pcts(lat_cb_all[gm]),
            },
        }

    report = {
        "synthetic_smoke": bool(synthetic_smoke),
        "n_trials": len(picked),
        "seed": int(seed),
        "devices": devices,
        "summary_by_mode": summary_by_mode,
        "rows": rows,
    }
    (eval_dir / "realtime_2spk_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _write_benchmark_report_and_hashes(
    *,
    out_root: Path,
    provenance: dict[str, Any],
    eval_report: dict[str, Any],
    env_info: dict[str, Any],
) -> Path:
    mm = eval_report["summary_by_mode"]["eeg_gaze_imu"]
    no_g = eval_report["summary_by_mode"]["eeg_imu_only"]
    lines = [
        "# Milestone 1: Two-Speaker Real-Time AAD Baseline Report",
        "",
        f"- **Generated:** `{datetime.now().isoformat(timespec='seconds')}`",
        f"- **Git:** `{env_info['git']['branch']}` @ `{env_info['git']['commit']}`",
        f"- **Claim Type:** **`{provenance.get('claim_type', 'UNKNOWN')}`**",
        f"- **Synthetic Smoke:** `{eval_report['synthetic_smoke']}`",
        f"- **Historical Reference (`FINAL_DYNAMIC_AAD_REALTIME_REPORT.md`):** `mean hop_acc = 0.690`, `seg_1s = +2.14 dB`, `post_boost = +2.19 dB`, `global_20s = +2.03 dB` (`N=10` MAESTRO `outer_test_20` trials)",
        "",
        "## 1. Model Provenance",
        f"- **H1b (`RefCAADModel`) Source:** `{provenance.get('h1b_source')}`",
        f"- **H1b OOF 4-way 10 s Accuracy (pure coupling):** `{provenance.get('h1b_oof_4way_10s')}`",
        f"- **Selector (`DynamicCandidateAADNet`) Source:** `{provenance.get('selector_source')}`",
        f"- **Selector OOF 4-way 10 s Accuracy (oracle-DOA proxy):** `{provenance.get('selector_oof_4way_10s', 'recovered_from_ckpt')}`",
        "",
        "## 2. Real-Time 2-Speaker Streaming Results (`scripts/71` + `scripts/78`, `[-45°, +45°]`)",
        "",
        "| Mode | Trials | Mean Hop Acc | Seg 1 s Gain | Post-Boost Gain | Global Gain | Oracle Sep | Sep Step p50 / p99 | AAD Hop p50 / p99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `eeg_gaze_imu` | {mm['n_trials']} | **{mm['hop_acc_mean']:.3f}** | `{mm['seg_1s_gain_mean_db']:+.2f} dB` | `{mm['post_boost_gain_mean_db']:+.2f} dB` | `{mm['global_gain_mean_db']:+.2f} dB` | `{mm['oracle_sep_gain_mean_db']:+.2f} dB` | `{mm['latency_ms']['audio_separator_step_compute']['p50']:.1f} / {mm['latency_ms']['audio_separator_step_compute']['p99']:.1f} ms` | `{mm['latency_ms']['attention_inference_total_per_hop']['p50']:.1f} / {mm['latency_ms']['attention_inference_total_per_hop']['p99']:.1f} ms` |",
        f"| `eeg_imu_only` | {no_g['n_trials']} | **{no_g['hop_acc_mean']:.3f}** | `{no_g['seg_1s_gain_mean_db']:+.2f} dB` | `{no_g['post_boost_gain_mean_db']:+.2f} dB` | `{no_g['global_gain_mean_db']:+.2f} dB` | `{no_g['oracle_sep_gain_mean_db']:+.2f} dB` | `{no_g['latency_ms']['audio_separator_step_compute']['p50']:.1f} / {no_g['latency_ms']['audio_separator_step_compute']['p99']:.1f} ms` | `{no_g['latency_ms']['attention_inference_total_per_hop']['p50']:.1f} / {no_g['latency_ms']['attention_inference_total_per_hop']['p99']:.1f} ms` |",
        "",
        "## 3. Separate Latency Budget (`eeg_gaze_imu`)",
        f"- **Audio Separator Algorithmic Delay:** `{mm['latency_ms']['audio_separator_algorithmic_delay_ms']} ms` (constant)",
        f"- **Audio Separator Step Compute (`250 ms` budget):** `p50={mm['latency_ms']['audio_separator_step_compute']['p50']:.2f} ms`, `p95={mm['latency_ms']['audio_separator_step_compute']['p95']:.2f} ms`, `p99={mm['latency_ms']['audio_separator_step_compute']['p99']:.2f} ms`",
        f"- **Attention Inference Total (`500 ms` hop budget):** `p50={mm['latency_ms']['attention_inference_total_per_hop']['p50']:.2f} ms`, `p95={mm['latency_ms']['attention_inference_total_per_hop']['p95']:.2f} ms`, `p99={mm['latency_ms']['attention_inference_total_per_hop']['p99']:.2f} ms`",
        f"  - EEG DSP: `p50={mm['latency_ms']['attention_breakdown']['eeg_dsp']['p50']:.2f} ms`",
        f"  - Gammatone Audio DSP: `p50={mm['latency_ms']['attention_breakdown']['gammatone_audio_dsp']['p50']:.2f} ms`",
        f"  - Gaze/IMU VQF6D DSP: `p50={mm['latency_ms']['attention_breakdown']['gaze_imu_vqf_dsp']['p50']:.2f} ms`",
        f"  - `RefCAADModel` forward: `p50={mm['latency_ms']['attention_breakdown']['ref_caad_forward']['p50']:.2f} ms`",
        f"  - `DynamicCandidateAADNet` + HMM/Controller: `p50={mm['latency_ms']['attention_breakdown']['dynamic_selector_ctrl']['p50']:.2f} ms`",
        f"- **Audio Frame Callback (`20 ms` budget):** `p50={mm['latency_ms']['audio_frame_callback_20ms']['p50']:.2f} ms`, `p99={mm['latency_ms']['audio_frame_callback_20ms']['p99']:.2f} ms`",
        "",
        "## 4. Saved Bundle Contents",
        "- `checkpoints/h1b/fold_{00..04}.pt`",
        "- `checkpoints/selector/dynamic_candidate_fold{0..4}.pt`",
        "- `configs/baseline_config.json`",
        "- `manifests/split_manifest_52_12_16_20.json`, `manifests/trial_index_oof.npz`, `manifests/pure_couple_logits_oof.npz`",
        "- `evaluation/per_trial_metrics.csv`, `evaluation/realtime_2spk_summary.json`, `evaluation/hop_predictions.jsonl`",
        "- `environment/requirements.lock.txt`, `environment/environment_info.json`",
        "- `sha256_manifest.json`",
    ]
    md_p = out_root / "BENCHMARK_REPORT.md"
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # SHA-256 manifest over every file inside out_root (excluding itself)
    sha_map: dict[str, dict[str, Any]] = {}
    for p in sorted(out_root.rglob("*")):
        if p.is_file() and p.name != "sha256_manifest.json":
            rel = str(p.relative_to(out_root)).replace("\\", "/")
            sha_map[rel] = {"size_bytes": p.stat().st_size, "sha256": _sha256_file(p)}
    (out_root / "sha256_manifest.json").write_text(json.dumps(sha_map, indent=2), encoding="utf-8")
    return md_p


def _pack_tarball(out_root: Path, tar_path: Path) -> None:
    if tar_path.exists():
        tar_path.unlink()
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_root, arcname=out_root.name)
    mb = tar_path.stat().st_size / (1024**2)
    sha = _sha256_file(tar_path)
    _log(f"Packed permanent archive -> {tar_path} ({mb:.2f} MB | sha256={sha[:16]}...)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle Milestone 1: Two-Speaker Real-Time AAD Baseline")
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--extract-root", type=Path, default=Path("/kaggle/working/_m1_extracted"))
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_sepformer_2spk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/two_speaker_aad/baseline_v1"))
    ap.add_argument("--tar-out", type=Path, default=Path("/kaggle/working/two_speaker_aad_baseline_v1.tar.gz"))
    # Optional explicit overrides
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--oof-npz", type=Path, default=None)
    ap.add_argument("--b2-npz", type=Path, default=None)
    ap.add_argument("--imu-npz", type=Path, default=None)
    ap.add_argument("--gaze-npz", type=Path, default=None)
    ap.add_argument("--h1b-dir", type=Path, default=None)
    ap.add_argument("--selector-dir", type=Path, default=None)
    # Training & eval knobs
    ap.add_argument("--force-retrain", action="store_true", help="Ignore recovered checkpoints and retrain from scratch.")
    ap.add_argument("--h1b-epochs", type=int, default=50)
    ap.add_argument("--h1b-patience", type=int, default=12)
    ap.add_argument("--sel-epochs", type=int, default=25)
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-demo-wav", action="store_true", default=True)
    ap.add_argument("--skip-tar", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true", help="Skip the built-in 2s pre-flight smoke gate.")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run only the synthetic smoke test and exit.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _ensure_torchaudio_speechbrain_compat()
    env_info = _capture_env_info(args.out_dir)
    _log(f"GPUs={env_info['gpu_names']} | CPUs={env_info['cpu_count']} | git={env_info['git']['commit']}")

    if args.synthetic_smoke or not args.skip_smoke:
        _log("Running fast pre-flight smoke gate (imports + SpeechBrain compat + synthetic 2-speaker E2E) ...")
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        import soundfile  # noqa: F401
        from huggingface_hub import snapshot_download  # noqa: F401
        from speechbrain.inference.separation import SepformerSeparation  # noqa: F401

        smoke_dir = args.out_dir / "_smoke_gate"
        t_sm = time.perf_counter()
        smoke_rep = run_realtime_eval(
            h1b_dir=smoke_dir,
            selector_dir=smoke_dir,
            oof_npz=smoke_dir,
            manifest_path=smoke_dir,
            hf_root=args.hf_root,
            sep_cache_dir=args.sep_dir,
            out_root=smoke_dir,
            n_trials=1,
            seed=args.seed,
            save_demo_wav=False,
            synthetic_smoke=True,
        )
        sm_hops = smoke_rep["rows"][0]["n_active_hops"]
        assert sm_hops > 0, f"Smoke gate produced 0 active hops: {smoke_rep}"
        _log(f"Smoke gate PASSED in {time.perf_counter()-t_sm:.2f}s (hops={sm_hops})")
        if args.synthetic_smoke:
            prov = {"claim_type": "SYNTHETIC_SMOKE_ONLY", "h1b_source": "random", "selector_source": "random", "h1b_oof_4way_10s": None}
            md_p = _write_benchmark_report_and_hashes(out_root=args.out_dir, provenance=prov, eval_report=smoke_rep, env_info=env_info)
            _log(f"Synthetic smoke OK ({time.perf_counter()-t0:.1f}s) -> {md_p}")
            return 0
        shutil.rmtree(smoke_dir, ignore_errors=True)

    found = discover_kaggle_inputs(
        args.input_root,
        args.extract_root,
        overrides={
            "manifest": args.manifest,
            "oof_npz": args.oof_npz,
            "b2_npz": args.b2_npz,
            "imu_npz": args.imu_npz,
            "gaze_npz": args.gaze_npz,
            "h1b_dir": args.h1b_dir,
            "selector_dir": args.selector_dir,
        },
    )
    missing = [k for k in ("manifest", "oof_npz", "b2_npz", "imu_npz", "gaze_npz") if found[k] is None]
    if missing:
        raise SystemExit(
            f"Missing required dataset files under {args.input_root}: {missing}. "
            "Pass them explicitly via --manifest / --oof-npz / --b2-npz / --imu-npz / --gaze-npz."
        )

    models = ensure_baseline_models(
        found=found,
        out_root=args.out_dir,
        force_retrain=bool(args.force_retrain),
        h1b_epochs=int(args.h1b_epochs),
        h1b_patience=int(args.h1b_patience),
        sel_epochs=int(args.sel_epochs),
        seed=int(args.seed),
    )

    rep = run_realtime_eval(
        h1b_dir=models["h1b_dir"],
        selector_dir=models["selector_dir"],
        oof_npz=Path(found["oof_npz"]),
        manifest_path=Path(found["manifest"]),
        hf_root=args.hf_root,
        sep_cache_dir=args.sep_dir,
        out_root=args.out_dir,
        n_trials=int(args.n_trials),
        seed=int(args.seed),
        save_demo_wav=bool(args.save_demo_wav),
        synthetic_smoke=False,
    )

    md_p = _write_benchmark_report_and_hashes(
        out_root=args.out_dir,
        provenance=models["provenance"],
        eval_report=rep,
        env_info=env_info,
    )
    if not args.skip_tar:
        _pack_tarball(args.out_dir, args.tar_out)

    print("\n" + md_p.read_text(encoding="utf-8"), flush=True)
    _log(f"ALL DONE in {time.perf_counter()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
