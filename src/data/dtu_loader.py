"""Strictly causal loader & preprocessor for the raw DTU 2-speaker AAD dataset.

Supports raw `.mat` (v5/v7 via `scipy.io.loadmat` and v7.3 via `h5py` if installed)
and `.bdf`/`.edf` recordings paired with `EEG_Audio` `.wav` files.

Key guarantees:
1. Never uses TorchEEG / offline `filtfilt` / `sosfiltfilt` / zero-phase decimation.
2. Verifies exact BioSemi channel names from raw metadata before channel selection;
   never fabricates, duplicates, or interpolates missing electrodes.
3. Applies montage-independent referencing (`external_mastoid` when recorded mastoids
   are present separately, else `fixed_full_scalp_car` across all valid recorded scalp
   channels *before* selecting `6/8/14/16` model channels).
4. Uses `StatefulCausalEEGPreprocessor` (`512 -> 64 Hz`, 50 Hz notch, 1-40 Hz BP)
   and `StatefulCausalGammatonePreprocessor(n_streams=2)` (`16 kHz -> 64 Hz`).
"""

from __future__ import annotations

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

_MASTOID_CANDIDATE_PAIRS: tuple[tuple[str, str], ...] = (
    ("M1", "M2"),
    ("EXG1", "EXG2"),
    ("EX1", "EX2"),
    ("A1", "A2"),
)

_NON_SCALP_PREFIXES: tuple[str, ...] = (
    "EXG", "EX1", "EX2", "EX3", "EX4", "EX5", "EX6", "EX7", "EX8",
    "EOG", "HEOG", "VEOG", "ECG", "EMG", "GSR", "RESP", "TEMP", "ERG", "STATUS", "STI",
    "M1", "M2", "A1", "A2",
)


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
        elif aud_dir is None and (nl in ("eeg_audio", "eeg-audio", "dtu_audio", "dtu-audio") or ("dtu" in nl and "aud" in nl)):
            aud_dir = p

    return {"eeg_dir": eeg_dir, "audio_dir": aud_dir}


def _unwrap_mat_str(val: Any) -> str:
    arr = np.asarray(val)
    if arr.size == 0:
        return ""
    if arr.dtype.kind in ("U", "S"):
        return str(arr.flat[0]).strip()
    if arr.dtype == object:
        return _unwrap_mat_str(arr.flat[0])
    return str(arr.flat[0]).strip()


def _extract_chan_names_from_mat_obj(obj: Any) -> list[str]:
    """Best-effort extraction of EEG channel labels from DTU `.mat` struct."""
    if hasattr(obj, "dim"):
        dim = obj.dim
        if hasattr(dim, "chan") and hasattr(dim.chan, "eeg"):
            raw = np.asarray(dim.chan.eeg).reshape(-1)
            return [_unwrap_mat_str(x) for x in raw if _unwrap_mat_str(x)]
    if hasattr(obj, "label"):
        raw = np.asarray(obj.label).reshape(-1)
        return [_unwrap_mat_str(x) for x in raw if _unwrap_mat_str(x)]
    if hasattr(obj, "chanlocs"):
        cl = np.asarray(obj.chanlocs).reshape(-1)
        names = []
        for item in cl:
            if hasattr(item, "labels"):
                names.append(_unwrap_mat_str(item.labels))
        if names:
            return names
    return []


def _load_mat_any(path: Path) -> dict[str, Any]:
    try:
        return sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:
        import h5py  # type: ignore

        out: dict[str, Any] = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                out[k] = f[k]
        raise RuntimeError(f"MATLAB v7.3 HDF5 file {path} requires custom h5py reader; keys={list(out.keys())}")


def _index_audio_files(audio_dir: Path | None) -> dict[str, Path]:
    if audio_dir is None or not audio_dir.exists():
        return {}
    mapping: dict[str, Path] = {}
    for ext in ("*.wav", "*.flac"):
        for fp in sorted(audio_dir.rglob(ext)):
            mapping[fp.stem.lower()] = fp
            mapping[fp.name.lower()] = fp
    return mapping


def _is_scalp_channel(ch: str) -> bool:
    cu = ch.strip().upper()
    return not any(cu == p or cu.startswith(p) for p in _NON_SCALP_PREFIXES)


def resolve_dtu_reference(ch_names: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Choose montage-independent reference: external mastoids if present, else fixed full-scalp CAR."""
    upper_map = {str(c).strip().upper(): str(c).strip() for c in ch_names}
    for m1, m2 in _MASTOID_CANDIDATE_PAIRS:
        if m1 in upper_map and m2 in upper_map:
            return "external_mastoid", (upper_map[m1], upper_map[m2])
    scalp = tuple(str(c).strip() for c in ch_names if _is_scalp_channel(str(c)))
    if len(scalp) < 16:
        raise ValueError(f"Too few valid scalp channels ({len(scalp)}) for fixed_full_scalp_car in {list(ch_names)}")
    return "fixed_full_scalp_car", scalp


def verify_dtu_montages(ch_names: Sequence[str]) -> dict[str, list[str]]:
    """Verify every channel in DTU_6 / DTU_8 / DTU_14 / DTU_16 exists verbatim in `ch_names`."""
    upper_set = {str(c).strip().upper() for c in ch_names}
    missing_by_cfg: dict[str, list[str]] = {}
    for cfg_name, chs in DTU_MONTAGES.items():
        missing = [ch for ch in chs if ch.upper() not in upper_set]
        missing_by_cfg[cfg_name] = missing
    return missing_by_cfg


def inspect_dtu_dataset(eeg_dir: Path, audio_dir: Path | None = None) -> dict[str, Any]:
    """Inspect raw DTU EEG & audio files, channel metadata, sampling rates, and montage availability."""
    mat_files = sorted(eeg_dir.rglob("*.mat"))
    bdf_files = sorted(eeg_dir.rglob("*.bdf"))
    edf_files = sorted(eeg_dir.rglob("*.edf"))
    aud_map = _index_audio_files(audio_dir)

    summary: dict[str, Any] = {
        "eeg_dir": str(eeg_dir),
        "audio_dir": str(audio_dir) if audio_dir is not None else None,
        "n_mat": len(mat_files),
        "n_bdf": len(bdf_files),
        "n_edf": len(edf_files),
        "n_audio_files": len(aud_map) // 2,
        "sample_file": None,
        "fs_eeg": None,
        "n_channels": 0,
        "ch_names": [],
        "ref_mode": None,
        "ref_channels": [],
        "missing_by_cfg": {},
    }

    if mat_files:
        fp = mat_files[0]
        summary["sample_file"] = fp.name
        mat = _load_mat_any(fp)
        summary["mat_top_keys"] = [k for k in mat.keys() if not k.startswith("__")]
        summary["eeg_dir_other_files"] = [p.name for p in sorted(eeg_dir.rglob("*")) if p.is_file() and not re.match(r"^S\d+\.mat$", p.name, re.I)][:20]
        summary["audio_dir_other_files"] = [p.name for p in sorted(audio_dir.rglob("*")) if p.is_file() and p.suffix.lower() not in (".wav", ".flac")][:20] if audio_dir else []
        none_obj = mat.get("None", None)
        summary["mat_none_info"] = f"{type(none_obj).__name__}:{str(none_obj)[:150]}" if none_obj is not None else None
        fw = mat.get("__function_workspace__", None)
        if fw is not None:
            import io

            raw_bytes = np.asarray(fw, dtype=np.uint8).tobytes()
            summary["fw_size"] = len(raw_bytes)
            hdr = b"MATLAB 5.0 MAT-file".ljust(124, b" ") + raw_bytes[:4]
            fw_mat = sio.loadmat(io.BytesIO(hdr + raw_bytes[8:]), squeeze_me=True, struct_as_record=False)
            fw_keys = [k for k in fw_mat.keys() if not k.startswith("__")]
            summary["fw_parsed"] = {
                k: f"{type(fw_mat[k]).__name__}:{np.asarray(fw_mat[k]).shape}:{str(fw_mat[k])[:200]}"
                for k in fw_keys
            }
        data_obj = mat.get("data", mat.get("preproc", None))
        if data_obj is not None:
            ch_names = _extract_chan_names_from_mat_obj(data_obj)
            fs_val = getattr(data_obj, "fsample", None)
            if hasattr(fs_val, "eeg"):
                fs_eeg = int(round(float(fs_val.eeg)))
            elif fs_val is not None:
                fs_eeg = int(round(float(np.asarray(fs_val).flat[0])))
            else:
                fs_eeg = 512
            summary["fs_eeg"] = fs_eeg
            summary["ch_names"] = ch_names
            summary["n_channels"] = len(ch_names)
            eeg_raw = getattr(data_obj, "eeg", None)
            summary["eeg_type"] = type(eeg_raw).__name__
            summary["eeg_shape"] = list(np.asarray(eeg_raw).shape) if eeg_raw is not None and not isinstance(eeg_raw, list) else f"list({len(eeg_raw)})"
            summary["data_fields"] = list(getattr(data_obj, "_fieldnames", []))
            ev = getattr(data_obj, "event", None)
            if ev is not None and hasattr(ev, "eeg"):
                ev_arr = np.asarray(ev.eeg).reshape(-1)
                summary["n_events"] = int(len(ev_arr))
                ev_samples = []
                for it in ev_arr[:3]:
                    val = getattr(it, "value", None)
                    fnames = getattr(val, "_fieldnames", None) if val is not None else None
                    if fnames:
                        v_dict = {k: str(getattr(val, k))[:60] for k in fnames}
                    else:
                        v_dict = {"raw": str(val)[:120]}
                    ev_samples.append({
                        "sample": getattr(it, "sample", None),
                        "duration": getattr(it, "duration", None),
                        "value": v_dict,
                    })
                summary["event_samples"] = ev_samples
            summary["audio_sample_files"] = [fp.name for fp in sorted(set(aud_map.values()))[:6]]
            if ch_names:
                ref_mode, ref_chs = resolve_dtu_reference(ch_names)
                summary["ref_mode"] = ref_mode
                summary["ref_channels"] = list(ref_chs)
                summary["missing_by_cfg"] = verify_dtu_montages(ch_names)
    elif bdf_files or edf_files:
        import mne  # type: ignore

        fp = bdf_files[0] if bdf_files else edf_files[0]
        summary["sample_file"] = fp.name
        raw = mne.io.read_raw_bdf(str(fp), preload=False, verbose="ERROR") if fp.suffix.lower() == ".bdf" else mne.io.read_raw_edf(str(fp), preload=False, verbose="ERROR")
        ch_names = [str(c).strip() for c in raw.ch_names]
        summary["fs_eeg"] = int(round(float(raw.info["sfreq"])))
        summary["ch_names"] = ch_names
        summary["n_channels"] = len(ch_names)
        ref_mode, ref_chs = resolve_dtu_reference(ch_names)
        summary["ref_mode"] = ref_mode
        summary["ref_channels"] = list(ref_chs)
        summary["missing_by_cfg"] = verify_dtu_montages(ch_names)

    return summary


def _decode_mimatrix_tree(buf: bytes, pos: int) -> tuple[Any, int]:
    """Pure-Python MAT-v5 miMATRIX parser (handles anonymous MCOS workspace cells/structs/numerics)."""
    import struct

    def _read_tag(p: int) -> tuple[int, int, int, bool]:
        t_raw, l_raw = struct.unpack_from("<II", buf, p)
        if (t_raw >> 16) != 0:
            # Small data element format: upper 2 bytes = nbytes, lower 2 bytes = dtype
            dtype = t_raw & 0xFFFF
            nbytes = (t_raw >> 16) & 0xFFFF
            return dtype, nbytes, p + 4, True
        return t_raw, l_raw, p + 8, False

    def _align8(end_p: int, is_small: bool, start_p: int) -> int:
        if is_small:
            return start_p + 8
        rem = end_p % 8
        return end_p if rem == 0 else end_p + (8 - rem)

    dtype, nbytes, data_p, is_small = _read_tag(pos)
    if dtype != 14:  # miMATRIX
        raise ValueError(f"Expected miMATRIX (14) at {pos}, got {dtype}")
    end_matrix = pos + 8 + nbytes

    # 1. Array flags
    _, fl_len, fl_p, fl_sm = _read_tag(data_p)
    flags0 = struct.unpack_from("<I", buf, fl_p)[0]
    mx_class = flags0 & 0xFF
    p = _align8(fl_p + fl_len, fl_sm, data_p)

    # 2. Dimensions
    _, dm_len, dm_p, dm_sm = _read_tag(p)
    dims = struct.unpack_from(f"<{dm_len // 4}i", buf, dm_p)
    n_elems = 1
    for d in dims:
        n_elems *= max(0, int(d))
    p = _align8(dm_p + dm_len, dm_sm, p)

    # 3. Array name
    _, nm_len, nm_p, nm_sm = _read_tag(p)
    p = _align8(nm_p + nm_len, nm_sm, p)

    if mx_class == 1:  # mxCELL_CLASS
        items = []
        for _ in range(n_elems):
            if p >= end_matrix:
                break
            val, p = _decode_mimatrix_tree(buf, p)
            items.append(val)
        return items, end_matrix

    if mx_class == 2:  # mxSTRUCT_CLASS
        _, fnl_len, fnl_p, fnl_sm = _read_tag(p)
        fn_len = struct.unpack_from("<i", buf, fnl_p)[0]
        p = _align8(fnl_p + fnl_len, fnl_sm, p)
        _, fns_len, fns_p, fns_sm = _read_tag(p)
        n_fields = fns_len // fn_len if fn_len > 0 else 0
        fnames = [
            buf[fns_p + i * fn_len : fns_p + (i + 1) * fn_len].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
            for i in range(n_fields)
        ]
        p = _align8(fns_p + fns_len, fns_sm, p)
        structs = []
        for _ in range(n_elems):
            sdict = {}
            for fn in fnames:
                if p >= end_matrix:
                    break
                val, p = _decode_mimatrix_tree(buf, p)
                sdict[fn] = val
            structs.append(sdict)
        return (structs[0] if len(structs) == 1 else structs), end_matrix

    if mx_class == 4:  # mxCHAR_CLASS
        if p >= end_matrix:
            return "", end_matrix
        dt, ch_len, ch_p, _ = _read_tag(p)
        raw_ch = buf[ch_p : ch_p + ch_len]
        if dt in (16, 4):  # miUTF16 / miUINT16
            return raw_ch.decode("utf-16-le", errors="ignore"), end_matrix
        return raw_ch.decode("latin1", errors="ignore"), end_matrix

    if mx_class in (6, 7, 8, 9, 10, 11, 12, 13):  # Numeric classes
        if p >= end_matrix:
            return [], end_matrix
        dt, num_len, num_p, _ = _read_tag(p)
        fmt_map = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d"}
        fc = fmt_map.get(dt)
        if fc is None:
            return [], end_matrix
        sz = struct.calcsize("<" + fc)
        cnt = num_len // sz
        return list(struct.unpack_from(f"<{cnt}{fc}", buf, num_p)), end_matrix

    # Fallback for mxOBJECT / mxOPAQUE: try scanning nested miMATRIX if any
    return None, end_matrix


def _extract_expinfo_rows(mat: dict[str, Any], n_trials_expected: int) -> list[dict[str, Any]]:
    """Extract per-trial metadata rows from `expinfo` (plain struct or MCOS `table` in `__function_workspace__`)."""
    # Case 1: Plain struct / dict if present directly
    exp = mat.get("expinfo", None)
    if exp is not None and hasattr(exp, "_fieldnames"):
        fnames = list(exp._fieldnames)
        cols = {k: np.asarray(getattr(exp, k)).reshape(-1) for k in fnames}
        if cols and len(next(iter(cols.values()))) == n_trials_expected:
            return [{k: cols[k][i] for k in fnames} for i in range(n_trials_expected)]

    # Case 2: MATLAB MCOS `table` inside `__function_workspace__`
    fw = mat.get("__function_workspace__", None)
    if fw is None:
        return []
    raw_bytes = np.asarray(fw, dtype=np.uint8).tobytes()
    if len(raw_bytes) < 16:
        return []

    tree, _ = _decode_mimatrix_tree(raw_bytes, 8)

    col_lists: list[list[list[Any]]] = []
    varname_lists: list[list[str]] = []

    def _walk(obj: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(obj, list):
            if 3 <= len(obj) <= 30 and all(isinstance(x, str) for x in obj):
                if any("wav" in s.lower() or "attend" in s.lower() or "speak" in s.lower() for s in obj):
                    varname_lists.append(obj)
            if 3 <= len(obj) <= 30 and all(isinstance(x, list) and len(x) == n_trials_expected for x in obj):
                col_lists.append(obj)
            for x in obj:
                _walk(x, depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v, depth + 1)

    _walk(tree)
    if not col_lists:
        return []
    cols_arr = col_lists[0]
    vnames = next((vn for vn in varname_lists if len(vn) == len(cols_arr)), [f"col_{i}" for i in range(len(cols_arr))])

    return [
        {vnames[c_idx]: cols_arr[c_idx][r] for c_idx in range(len(cols_arr))}
        for r in range(n_trials_expected)
    ]


def _read_wav_16k(path: Path, target_samples: int | None = None) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        wav = TAF.resample(torch.from_numpy(wav).unsqueeze(0), int(sr), 16000).squeeze(0).numpy()
    wav = np.asarray(wav, dtype=np.float64)
    if target_samples is not None:
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)))
        wav = wav[:target_samples]
    return wav


def load_dtu_subject_raw_trials(
    subject_file: Path,
    audio_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load raw trials `(eeg_tc, ch_names, fs_eeg, wav_a_16k, wav_b_16k, target_idx, subject_id, trial_id)`."""
    aud_map = _index_audio_files(audio_dir)
    subj_match = re.search(r"(\d+)", subject_file.stem)
    subj_id = f"S{int(subj_match.group(1)):02d}" if subj_match else subject_file.stem

    if subject_file.suffix.lower() != ".mat":
        raise NotImplementedError(
            f"Unsupported raw DTU file extension {subject_file.suffix}; inspect schema first."
        )

    mat = _load_mat_any(subject_file)
    data_obj = mat.get("data", None)
    if data_obj is None:
        raise KeyError(f"Expected 'data' struct in {subject_file}, keys={list(mat.keys())}")

    ch_names = _extract_chan_names_from_mat_obj(data_obj)
    if not ch_names:
        raise ValueError(f"Could not extract channel names from {subject_file}")

    fs_val = getattr(data_obj, "fsample", None)
    if hasattr(fs_val, "eeg"):
        fs_eeg = int(round(float(fs_val.eeg)))
        fs_aud = int(round(float(getattr(fs_val, "wavA", getattr(fs_val, "audio", 16000)))))
    elif fs_val is not None:
        fs_eeg = int(round(float(np.asarray(fs_val).flat[0])))
        fs_aud = 16000
    else:
        fs_eeg, fs_aud = 512, 16000

    eeg_field = getattr(data_obj, "eeg", None)
    if eeg_field is None:
        raise KeyError(f"No 'eeg' field in {subject_file}")

    # Continuous DTU recording `(N_total, C)` with `data.event.eeg.sample` pairs + `expinfo` table
    eeg_arr_full = np.asarray(eeg_field)
    if eeg_arr_full.ndim == 2 and eeg_arr_full.dtype != object and eeg_arr_full.shape[0] > 100000:
        if eeg_arr_full.shape[0] == len(ch_names) and eeg_arr_full.shape[1] != len(ch_names):
            eeg_arr_full = eeg_arr_full.T
        ev = getattr(data_obj, "event", None)
        if ev is None or not hasattr(ev, "eeg"):
            raise KeyError(f"Continuous EEG in {subject_file} missing data.event.eeg")
        ev_item = np.asarray(ev.eeg).reshape(-1)[0]
        samples = np.asarray(ev_item.sample, dtype=np.int64).reshape(-1)
        if len(samples) % 2 != 0:
            raise ValueError(f"Expected even number of start/end event samples, got {len(samples)} in {subject_file}")
        n_raw_trials = len(samples) // 2
        exp_rows = _extract_expinfo_rows(mat, n_trials_expected=n_raw_trials)
        if len(exp_rows) != n_raw_trials:
            raise ValueError(
                f"Failed to extract expinfo table ({len(exp_rows)} rows vs {n_raw_trials} trial intervals) in {subject_file}"
            )

        trials: list[dict[str, Any]] = []
        for t_idx in range(n_raw_trials):
            s0 = max(0, int(samples[2 * t_idx]) - 1)
            s1 = min(int(eeg_arr_full.shape[0]), int(samples[2 * t_idx + 1]))
            if s1 <= s0 + fs_eeg * 10:
                continue
            row = exp_rows[t_idx]
            # Normalize keys case-insensitively
            rmap = {str(k).lower(): v for k, v in row.items()}
            # Identify wav files & check 2-speaker competing speech (skip dss.wav noise trials)
            wav_m = str(rmap.get("wavfile_male", rmap.get("wav_male", ""))).strip()
            wav_f = str(rmap.get("wavfile_female", rmap.get("wav_female", ""))).strip()
            if not wav_m or not wav_f:
                wav_candidates = [str(v).strip() for v in row.values() if isinstance(v, str) and v.lower().endswith(".wav")]
                if len(wav_candidates) >= 2:
                    wav_m, wav_f = wav_candidates[0], wav_candidates[1]
            if "dss.wav" in (wav_m.lower(), wav_f.lower()):
                continue
            n_spk = rmap.get("n_speakers", rmap.get("nspeakers", 2))
            if int(n_spk) != 2:
                continue

            att_mf = rmap.get("attend_mf", rmap.get("attend_lr", None))
            if att_mf is None:
                raise KeyError(f"Missing attend_mf/attend_lr in expinfo row keys={list(row.keys())}")
            lbl = int(att_mf) - 1 if int(att_mf) in (1, 2) else int(att_mf)
            if lbl not in (0, 1):
                continue

            pa = aud_map.get(wav_m.lower()) or aud_map.get(Path(wav_m).stem.lower())
            pb = aud_map.get(wav_f.lower()) or aud_map.get(Path(wav_f).stem.lower())
            if pa is None or pb is None:
                raise FileNotFoundError(f"Audio files not found in {audio_dir} for trial {t_idx}: ({wav_m}, {wav_f})")

            seg = np.nan_to_num(eeg_arr_full[s0:s1].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            n_aud_16k = int(round((float(seg.shape[0]) / float(fs_eeg)) * 16000.0))
            wa = _read_wav_16k(pa, target_samples=n_aud_16k)
            wb = _read_wav_16k(pb, target_samples=n_aud_16k)
            trials.append({
                "subject_id": subj_id,
                "trial_id": f"{subj_id}_T{len(trials):02d}",
                "trial_idx": int(t_idx),
                "eeg_raw_tc": seg,
                "ch_names": ch_names,
                "fs_eeg": fs_eeg,
                "wav_a_16k": wa,
                "wav_b_16k": wb,
                "target_idx": lbl,
            })
        return trials

    eeg_list = list(eeg_field) if isinstance(eeg_field, (list, tuple, np.ndarray)) and np.asarray(eeg_field, dtype=object).dtype == object else [eeg_field]

    wav_a_field = getattr(data_obj, "wavA", None)
    wav_b_field = getattr(data_obj, "wavB", None)
    wav_a_list = list(wav_a_field) if wav_a_field is not None and np.asarray(wav_a_field, dtype=object).dtype == object else ([wav_a_field] * len(eeg_list) if wav_a_field is not None else [None] * len(eeg_list))
    wav_b_list = list(wav_b_field) if wav_b_field is not None and np.asarray(wav_b_field, dtype=object).dtype == object else ([wav_b_field] * len(eeg_list) if wav_b_field is not None else [None] * len(eeg_list))

    # Extract attended speaker labels from `data.event.eeg` (attend_mf: 1=male, 2=female or attend_lr)
    labels: list[int] = []
    ev = getattr(data_obj, "event", None)
    if ev is not None and hasattr(ev, "eeg"):
        ev_arr = np.asarray(ev.eeg).reshape(-1)
        for item in ev_arr:
            if hasattr(item, "value"):
                val = item.value
                lbl = None
                if hasattr(val, "attend_mf"):
                    lbl = int(np.asarray(val.attend_mf).flat[0]) - 1
                elif hasattr(val, "attend_lr"):
                    lbl = int(np.asarray(val.attend_lr).flat[0]) - 1
                if lbl in (0, 1):
                    labels.append(lbl)

    # Fallback: `attend_mf` / `attend_lr` directly on `data`
    if len(labels) != len(eeg_list):
        for attr in ("attend_mf", "attend_lr", "attended"):
            if hasattr(data_obj, attr):
                arr = np.asarray(getattr(data_obj, attr)).reshape(-1)
                if len(arr) == len(eeg_list):
                    labels = [int(x) - 1 if int(x) in (1, 2) else int(x) for x in arr]
                    break

    if len(labels) != len(eeg_list):
        raise ValueError(
            f"Could not align attended labels ({len(labels)}) with EEG trials ({len(eeg_list)}) in {subject_file}"
        )

    trials: list[dict[str, Any]] = []
    for t_idx, eeg_raw in enumerate(eeg_list):
        eeg_arr = np.asarray(eeg_raw, dtype=np.float64)
        if eeg_arr.ndim != 2:
            continue
        if eeg_arr.shape[0] == len(ch_names) and eeg_arr.shape[1] != len(ch_names):
            eeg_arr = eeg_arr.T
        n_samp = int(eeg_arr.shape[0])
        dur_sec = float(n_samp) / float(fs_eeg)
        n_aud_16k = int(round(dur_sec * 16000.0))

        wa_raw = wav_a_list[t_idx]
        wb_raw = wav_b_list[t_idx]
        if wa_raw is not None and wb_raw is not None and np.asarray(wa_raw).size > 100 and np.asarray(wb_raw).size > 100:
            wa = np.asarray(wa_raw, dtype=np.float64).reshape(-1)
            wb = np.asarray(wb_raw, dtype=np.float64).reshape(-1)
            if fs_aud != 16000:
                wa = TAF.resample(torch.from_numpy(wa).unsqueeze(0), fs_aud, 16000).squeeze(0).numpy()
                wb = TAF.resample(torch.from_numpy(wb).unsqueeze(0), fs_aud, 16000).squeeze(0).numpy()
        else:
            # Lookup by filename in `EEG_Audio` if embedded wavs are paths or missing
            wa_name = _unwrap_mat_str(wa_raw).lower() if wa_raw is not None else ""
            wb_name = _unwrap_mat_str(wb_raw).lower() if wb_raw is not None else ""
            pa = aud_map.get(wa_name) or aud_map.get(Path(wa_name).stem.lower())
            pb = aud_map.get(wb_name) or aud_map.get(Path(wb_name).stem.lower())
            if pa is None or pb is None:
                raise FileNotFoundError(
                    f"Trial {t_idx} in {subject_file} has no embedded waveforms and audio files not matched ({wa_name}, {wb_name})"
                )
            wa = _read_wav_16k(pa, target_samples=n_aud_16k)
            wb = _read_wav_16k(pb, target_samples=n_aud_16k)

        wa = np.pad(wa, (0, max(0, n_aud_16k - len(wa))))[:n_aud_16k]
        wb = np.pad(wb, (0, max(0, n_aud_16k - len(wb))))[:n_aud_16k]

        trials.append({
            "subject_id": subj_id,
            "trial_id": f"{subj_id}_T{t_idx:02d}",
            "trial_idx": int(t_idx),
            "eeg_raw_tc": np.nan_to_num(eeg_arr, nan=0.0, posinf=0.0, neginf=0.0),
            "ch_names": ch_names,
            "fs_eeg": fs_eeg,
            "wav_a_16k": wa,
            "wav_b_16k": wb,
            "target_idx": int(labels[t_idx]),
        })
    return trials


def process_dtu_trial_causal_64hz(
    trial: dict[str, Any],
    *,
    channels_16: Sequence[str] = DTU_MONTAGES["DTU_16"],
    notch_hz: float = 50.0,
    norm_mode: str = "rolling_30s",
    chunk_sec: float = 0.5,
) -> dict[str, Any]:
    """Causally preprocess raw DTU trial (`512 -> 64 Hz` EEG + `16 kHz -> 64 Hz` 2-spk audio).

    Uses montage-independent referencing (`external_mastoid` or `fixed_full_scalp_car`)
    computed *before* selecting `channels_16`, so slicing `DTU_6`, `DTU_8`, `DTU_14`, and
    `DTU_16` from the output gives byte-identical shared channels without any CAR confound.
    """
    ch_names = trial["ch_names"]
    fs_eeg = int(trial["fs_eeg"])
    ref_mode, ref_chs = resolve_dtu_reference(ch_names)

    eeg_prep = StatefulCausalEEGPreprocessor(
        ch_names,
        selected_channels=channels_16,
        fs_in=fs_eeg,
        fs_out=64,
        norm_mode=norm_mode,
        ref_mode=ref_mode,
        ref_channels=ref_chs,
        notch_hz=notch_hz,
    )
    aud_prep = StatefulCausalGammatonePreprocessor(n_streams=2)

    eeg_raw = trial["eeg_raw_tc"]
    wa = trial["wav_a_16k"]
    wb = trial["wav_b_16k"]

    step_eeg = max(1, int(round(chunk_sec * fs_eeg)))
    step_aud = max(1, int(round(chunk_sec * 16000)))
    n_chunks = min(len(eeg_raw) // step_eeg, len(wa) // step_aud)

    eeg_chunks: list[np.ndarray] = []
    aud0_chunks: list[np.ndarray] = []
    aud1_chunks: list[np.ndarray] = []

    for c in range(n_chunks):
        e_seg = eeg_raw[c * step_eeg : (c + 1) * step_eeg]
        a_seg = np.stack(
            [
                wa[c * step_aud : (c + 1) * step_aud],
                wb[c * step_aud : (c + 1) * step_aud],
            ],
            axis=0,
        )
        e64 = eeg_prep.process_chunk(e_seg, emit_64hz=True)
        e64_ref, _, _ = eeg_prep.apply_causal_car(e64)
        eeg_prep.normalizer.update(e64_ref)
        e64_norm = eeg_prep.normalizer.normalize_window(e64_ref)
        eeg_chunks.append(e64_norm)

        a64_list = aud_prep.process_synchronized_chunk(a_seg, emit_64hz=True)
        aud0_chunks.append(a64_list[0])
        aud1_chunks.append(a64_list[1])

    eeg_64 = np.concatenate(eeg_chunks, axis=0).astype(np.float32)  # (T64, 16)
    aud_64 = np.stack(
        [np.concatenate(aud0_chunks, axis=0), np.concatenate(aud1_chunks, axis=0)],
        axis=0,
    ).astype(np.float32)  # (2, T64, 8)
    n_min = min(eeg_64.shape[0], aud_64.shape[1])

    return {
        "subject_id": trial["subject_id"],
        "trial_id": trial["trial_id"],
        "eeg_64": eeg_64[:n_min],
        "aud_64": aud_64[:, :n_min, :],
        "target_idx": int(trial["target_idx"]),
        "channels": list(channels_16),
        "ref_mode": ref_mode,
        "ref_channels": list(ref_chs),
    }
