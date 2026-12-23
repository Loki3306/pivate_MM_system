"""Strictly causal loader & preprocessor for the raw DTU 2-speaker AAD dataset.

Uses the verified DTU raw BioSemi trigger parser (`select_competing_intervals_from_triggers`)
and verified trial-to-audio mapping (`src/data/dtu_audio_mapping.json`) from `Loki3306/eeg_testing`,
paired with our stateful causal DSP (`StatefulCausalEEGPreprocessor` & `StatefulCausalGammatonePreprocessor`).

Key guarantees:
1. Never uses TorchEEG / offline `filtfilt` / `sosfiltfilt` / zero-phase decimation.
2. Verifies all 64 BioSemi scalp channels and all requested `6 / 8 / 14 / 16` montage channels
   verbatim from raw `.mat` metadata; never fabricates, duplicates, or interpolates channels.
3. Applies montage-independent referencing (`fixed_full_scalp_car` across all 64 BioSemi scalp
   channels *before* channel selection, excluding `EXG1..EXG8` and `Status`).
4. Precomputes causal `16 kHz -> 64 Hz` 8-band Gammatone envelopes once per unique `.wav` file,
   and assigns balanced 50/50 candidate slots so `target_idx` in `{0, 1}` is completely unbiased.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import scipy.io as sio
import soundfile as sf
import torch
import torchaudio.functional as TAF

from src.deployment.causal_dsp import (
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
)

# Exact nested montages (Left hemisphere first, Right hemisphere second for bilateral models)
DTU_MONTAGES: dict[str, tuple[str, ...]] = {
    "DTU_6": ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
    "DTU_8": ("FC5", "T7", "CP5", "TP7", "FC6", "T8", "CP6", "TP8"),
    "DTU_14": (
        "FT7", "FC5", "T7", "TP7", "CP5", "P7", "C5",
        "FT8", "FC6", "T8", "TP8", "CP6", "P8", "C6",
    ),
    "DTU_16": (
        "FT7", "F7", "FC5", "C5", "T7", "TP7", "CP5", "P7",
        "FT8", "F8", "FC6", "C6", "T8", "TP8", "CP6", "P8",
    ),
}

# Authoritative 64-channel DTU BioSemi ActiveTwo scalp channels (verified against S1..S18.mat)
DTU_SCALP_64_NAMES: tuple[str, ...] = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5",
    "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7", "CP5",
    "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7",
    "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz",
    "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6",
    "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz", "C2",
    "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2",
    "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
)

# Single-talker / DSS noise baseline triggers in raw DTU BioSemi recordings
NON_COMPETING_TRIGGERS: frozenset[int] = frozenset({252, 254})
DEFAULT_AUDIO_MAPPING_PATH: Path = Path(__file__).resolve().parent / "dtu_audio_mapping.json"


def _unwrap(val: Any) -> Any:
    cur = val
    while isinstance(cur, np.ndarray) and cur.size == 1:
        cur = cur[0, 0] if cur.ndim == 2 else cur.flat[0]
    return cur


def select_competing_intervals_from_triggers(values_flat: Sequence[int]) -> list[int]:
    """Identify the 60 competing-talker trial intervals out of the 70 raw event pairs."""
    n_pairs = len(values_flat) // 2
    return [
        i
        for i in range(n_pairs)
        if values_flat[2 * i] not in NON_COMPETING_TRIGGERS and values_flat[2 * i] < 250
    ]


def load_dtu_audio_mapping(mapping_path: Path = DEFAULT_AUDIO_MAPPING_PATH) -> dict[str, Any]:
    if not mapping_path.exists():
        raise FileNotFoundError(f"Missing verified DTU audio mapping at {mapping_path}")
    return json.loads(mapping_path.read_text(encoding="utf-8"))


def discover_dtu_paths(search_root: Path = Path("/kaggle/input")) -> dict[str, Path | None]:
    """Locate `DTU_EEG_Raw` and `EEG_Audio` directories under `/kaggle/input`."""
    eeg_dir: Path | None = None
    aud_dir: Path | None = None
    if not search_root.exists():
        return {"eeg_dir": None, "audio_dir": None}

    for p in sorted(search_root.rglob("*")):
        if not p.is_dir():
            continue
        nl = p.name.lower()
        if eeg_dir is None and ("dtu" in nl and "eeg" in nl):
            eeg_dir = p
        elif aud_dir is None and (
            nl in ("eeg_audio", "eeg-audio", "dtu_audio", "dtu-audio")
            or ("dtu" in nl and "aud" in nl)
        ):
            aud_dir = p

    return {"eeg_dir": eeg_dir, "audio_dir": aud_dir}


def discover_dtu_subject_files(eeg_dir: Path) -> list[Path]:
    """Discover `S1.mat..S18.mat` sorted numerically by subject index."""
    candidates = [p for p in eeg_dir.rglob("*.mat") if "data_preproc" not in p.name.lower()]
    valid = [p for p in candidates if p.stem.upper().startswith("S") and p.stem[1:].isdigit()]
    by_stem = {p.stem.upper(): p for p in valid}
    return sorted(by_stem.values(), key=lambda p: int(p.stem[1:]))


def index_dtu_audio_files(audio_dir: Path | None) -> dict[str, Path]:
    if audio_dir is None or not audio_dir.exists():
        return {}
    out: dict[str, Path] = {}
    for ext in ("*.wav", "*.flac"):
        for fp in sorted(audio_dir.rglob(ext)):
            out[fp.name.lower()] = fp
            out[fp.stem.lower()] = fp
    return out


def resolve_dtu_reference(ch_names: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Return montage-independent 64-channel full-scalp CAR (excluding EXG1..8 and Status)."""
    upper_map = {str(c).strip().upper(): str(c).strip() for c in ch_names}
    missing_scalp = [c for c in DTU_SCALP_64_NAMES if c.upper() not in upper_map]
    if missing_scalp:
        raise ValueError(f"Missing BioSemi scalp channels for 64-ch fixed CAR: {missing_scalp}")
    resolved_64 = tuple(upper_map[c.upper()] for c in DTU_SCALP_64_NAMES)
    return "fixed_full_scalp_car", resolved_64


def verify_dtu_montages(ch_names: Sequence[str]) -> dict[str, list[str]]:
    """Verify every channel in DTU_6 / DTU_8 / DTU_14 / DTU_16 exists verbatim in `ch_names`."""
    upper_set = {str(c).strip().upper() for c in ch_names}
    return {
        cfg_name: [ch for ch in chs if ch.upper() not in upper_set]
        for cfg_name, chs in DTU_MONTAGES.items()
    }


def _extract_raw_subject_struct(mat_path: Path) -> tuple[Any, list[str], int, np.ndarray, list[tuple[int, int, int]]]:
    """Load `S{i}.mat` using `squeeze_me=False, struct_as_record=False` matching `eeg_testing`."""
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=False)
    if "data" not in mat:
        raise KeyError(f"Missing 'data' struct in {mat_path}; keys={list(mat.keys())}")
    data = mat["data"][0, 0]
    fs_eeg = int(round(float(_unwrap(data.fsample[0, 0].eeg)))) if hasattr(data, "fsample") else 512

    ch_names: list[str] = []
    if hasattr(data, "dim") and hasattr(data.dim[0, 0], "chan") and hasattr(data.dim[0, 0].chan[0, 0], "eeg"):
        for item in data.dim[0, 0].chan[0, 0].eeg[0, 0].ravel():
            ch_names.append(str(_unwrap(item)).strip())
    if not ch_names:
        raise ValueError(f"Could not extract channel labels from {mat_path}")

    eeg_obj = data.eeg
    if isinstance(eeg_obj, np.ndarray) and eeg_obj.dtype == object and eeg_obj.size == 1:
        raw_sig = np.asarray(eeg_obj[0, 0], dtype=np.float64)
    else:
        raw_sig = np.asarray(eeg_obj, dtype=np.float64)
    if raw_sig.ndim != 2:
        raise ValueError(f"Expected 2D continuous EEG in {mat_path}, got shape={raw_sig.shape}")
    if raw_sig.shape[0] == len(ch_names) and raw_sig.shape[1] != len(ch_names):
        raw_sig = raw_sig.T

    ev = data.event[0, 0].eeg[0, 0]
    samples = ev.sample.ravel()
    values = [int(_unwrap(v)) for v in ev.value.ravel()]
    comp_indices = select_competing_intervals_from_triggers(values)

    trial_spans: list[tuple[int, int, int]] = []
    for t_idx, r_idx in enumerate(comp_indices):
        s0 = max(0, int(_unwrap(samples[2 * r_idx])) - 1)
        s1 = min(int(raw_sig.shape[0]), int(_unwrap(samples[2 * r_idx + 1])))
        trial_spans.append((t_idx, s0, s1))
    return mat, ch_names, fs_eeg, raw_sig, trial_spans


def inspect_dtu_dataset(eeg_dir: Path, audio_dir: Path | None = None) -> dict[str, Any]:
    """Inspect raw DTU EEG & audio files, channel metadata, trigger counts, and audio pairing."""
    subj_files = discover_dtu_subject_files(eeg_dir)
    aud_idx = index_dtu_audio_files(audio_dir)
    mapping = load_dtu_audio_mapping()

    summary: dict[str, Any] = {
        "eeg_dir": str(eeg_dir),
        "audio_dir": str(audio_dir) if audio_dir is not None else None,
        "n_subject_files": len(subj_files),
        "n_audio_files": len(set(aud_idx.values())),
        "sample_file": None,
        "fs_eeg": None,
        "n_channels": 0,
        "eeg_shape": None,
        "n_competing_trials": 0,
        "matched_audio_trials_s1": 0,
        "ref_mode": None,
        "n_ref_channels": 0,
        "missing_by_cfg": {},
    }
    if not subj_files:
        return summary

    fp = subj_files[0]
    mat, ch_names, fs_eeg, raw_sig, trial_spans = _extract_raw_subject_struct(fp)
    ref_mode, ref_chs = resolve_dtu_reference(ch_names)
    missing = verify_dtu_montages(ch_names)

    sub_key = fp.stem.upper()
    matched = 0
    for t_idx, _, _ in trial_spans:
        t_info = mapping.get(sub_key, {}).get(f"trial_{t_idx}", {})
        fa = str(t_info.get("wavA", {}).get("filename", "")).lower()
        fb = str(t_info.get("wavB", {}).get("filename", "")).lower()
        if fa in aud_idx and fb in aud_idx:
            matched += 1

    summary.update({
        "sample_file": fp.name,
        "fs_eeg": fs_eeg,
        "n_channels": len(ch_names),
        "eeg_shape": list(raw_sig.shape),
        "n_competing_trials": len(trial_spans),
        "matched_audio_trials_s1": matched,
        "ref_mode": ref_mode,
        "n_ref_channels": len(ref_chs),
        "missing_by_cfg": missing,
    })
    del mat, raw_sig
    gc.collect()
    return summary


def extract_causal_gammatone_8band_64hz(wav_path: Path, chunk_sec: float = 0.5) -> np.ndarray:
    """Causally convert a single `.wav` file -> `(T_64, 8)` normalized 64 Hz Gammatone envelope."""
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        wav = TAF.resample(torch.from_numpy(wav).unsqueeze(0), int(sr), 16000).squeeze(0).numpy()
    wav64 = np.asarray(wav, dtype=np.float64)

    aud_prep = StatefulCausalGammatonePreprocessor(n_streams=2, norm_mode="expanding")
    step = max(1600, int(round(chunk_sec * 16000)))
    chunks_out: list[np.ndarray] = []
    for s0 in range(0, len(wav64), step):
        seg = wav64[s0 : s0 + step]
        if len(seg) < 64:
            continue
        out_64 = aud_prep.process_single_stream_chunk(0, seg, emit_64hz=True)
        if len(out_64) > 0:
            aud_prep.normalizers[0].update(out_64)
            chunks_out.append(aud_prep.normalizers[0].normalize_window(out_64))
    if not chunks_out:
        return np.zeros((0, 8), dtype=np.float32)
    return np.concatenate(chunks_out, axis=0).astype(np.float32)


def precompute_dtu_audio_bank(
    subject_files: Sequence[Path],
    audio_dir: Path,
    mapping: dict[str, Any] | None = None,
    max_workers: int = 4,
) -> dict[str, np.ndarray]:
    """Precompute causal 64 Hz 8-band Gammatone envelopes once for all unique DTU WAV files."""
    if mapping is None:
        mapping = load_dtu_audio_mapping()
    aud_idx = index_dtu_audio_files(audio_dir)

    needed: dict[str, Path] = {}
    for fp in subject_files:
        s_key = fp.stem.upper()
        s_map = mapping.get(s_key, {})
        for t_info in s_map.values():
            for k in ("wavA", "wavB"):
                fn = str(t_info.get(k, {}).get("filename", "")).lower()
                if fn and fn in aud_idx and fn not in needed:
                    needed[fn] = aud_idx[fn]

    if not needed:
        raise FileNotFoundError(f"No matching DTU .wav files found in {audio_dir}")

    keys = sorted(needed.keys())
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        arrs = list(ex.map(lambda fn: extract_causal_gammatone_8band_64hz(needed[fn]), keys))
    return dict(zip(keys, arrs))


def process_dtu_subject_causal_64hz(
    subject_file: Path,
    audio_bank: dict[str, np.ndarray],
    mapping: dict[str, Any] | None = None,
    *,
    channels_16: Sequence[str] = DTU_MONTAGES["DTU_16"],
    notch_hz: float = 50.0,
    chunk_sec: float = 0.5,
    max_trials: int | None = None,
) -> list[dict[str, Any]]:
    """Causally preprocess all competing trials of one DTU subject (`512 -> 64 Hz`, 64-ch fixed CAR)."""
    if mapping is None:
        mapping = load_dtu_audio_mapping()

    s_match = re.search(r"(\d+)", subject_file.stem)
    subj_num = int(s_match.group(1)) if s_match else 0
    subj_key = f"S{subj_num}"
    subj_id = f"S{subj_num:02d}"

    mat, ch_names, fs_eeg, raw_sig, trial_spans = _extract_raw_subject_struct(subject_file)
    ref_mode, ref_chs = resolve_dtu_reference(ch_names)

    eeg_prep = StatefulCausalEEGPreprocessor(
        ch_names,
        selected_channels=channels_16,
        fs_in=fs_eeg,
        fs_out=64,
        norm_mode="expanding",
        ref_mode=ref_mode,
        ref_channels=ref_chs,
        notch_hz=notch_hz,
    )

    step_eeg = max(64, int(round(chunk_sec * fs_eeg)))
    trials_out: list[dict[str, Any]] = []
    spans_iter = trial_spans[: int(max_trials)] if max_trials is not None else trial_spans

    for t_idx, s0, s1 in spans_iter:
        t_info = mapping.get(subj_key, {}).get(f"trial_{t_idx}", {})
        fa_att = str(t_info.get("wavA", {}).get("filename", "")).lower()
        fb_unatt = str(t_info.get("wavB", {}).get("filename", "")).lower()
        if fa_att not in audio_bank or fb_unatt not in audio_bank:
            continue
        if (s1 - s0) < fs_eeg * 12:
            continue

        eeg_prep.reset()
        seg_raw = np.nan_to_num(raw_sig[s0:s1], nan=0.0, posinf=0.0, neginf=0.0)
        e_chunks: list[np.ndarray] = []
        for p0 in range(0, len(seg_raw), step_eeg):
            chunk = seg_raw[p0 : p0 + step_eeg]
            if len(chunk) == 0:
                continue
            e64 = eeg_prep.process_chunk(chunk, emit_64hz=True)
            if len(e64) > 0:
                e64_ref, _, _ = eeg_prep.apply_causal_car(e64)
                eeg_prep.normalizer.update(e64_ref)
                e_chunks.append(eeg_prep.normalizer.normalize_window(e64_ref))
        if not e_chunks:
            continue

        eeg_64 = np.concatenate(e_chunks, axis=0).astype(np.float32)
        env_att = audio_bank[fa_att]
        env_unatt = audio_bank[fb_unatt]
        n_min = min(len(eeg_64), len(env_att), len(env_unatt))
        if n_min < 640:
            continue

        # Balanced 50/50 deterministic slot assignment so target_idx in {0, 1} has zero class bias
        flip = ((subj_num + t_idx) % 2) == 1
        if flip:
            slot0_key, slot1_key, target_idx = fb_unatt, fa_att, 1
        else:
            slot0_key, slot1_key, target_idx = fa_att, fb_unatt, 0

        trials_out.append({
            "subject_id": subj_id,
            "trial_id": f"{subj_id}_T{t_idx:02d}",
            "eeg_64": eeg_64[:n_min],
            "slot0_key": slot0_key,
            "slot1_key": slot1_key,
            "n_samples_64": int(n_min),
            "target_idx": int(target_idx),
            "ref_mode": ref_mode,
        })

    del mat, raw_sig
    gc.collect()
    return trials_out
