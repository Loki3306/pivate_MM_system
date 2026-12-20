"""AASD (Auditory Attention Switching Dataset, Zenodo 17413336) Downloader & Real-Switch Benchmark.

Stage 1 (`--inspect-only`): Downloads `Processed EEG.zip` (1.79 GB) & `Stimuli Audio.zip` (185 MB)
in parallel from Zenodo 17413336, extracts them, and prints the exact `.mat` keys, shapes,
channel names, and `.wav` layout so we never guess schemas.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import urllib.request
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ZENODO_FILES: dict[str, str] = {
    "Processed_EEG.zip": "https://zenodo.org/records/17413336/files/Processed%20EEG.zip?download=1",
    "Stimuli_Audio.zip": "https://zenodo.org/records/17413336/files/Stimuli%20Audio.zip?download=1",
}


def _download_file(name: str, url: str, out_dir: Path) -> Path:
    dst = out_dir / name
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"[AASD] Cached: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    t0 = time.perf_counter()
    print(f"[AASD] Downloading {name} from {url} ...")
    tmp = out_dir / f"{name}.part"
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dst)
    print(f"[AASD] Downloaded {name} ({dst.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s)")
    return dst


def _unzip_if_needed(zip_path: Path, target_dir: Path) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[AASD] Already extracted: {target_dir}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(target_dir))
    print(f"[AASD] Extracted {zip_path.name} -> {target_dir} ({time.perf_counter() - t0:.1f}s)")


def inspect_aasd_schema(eeg_dir: Path, audio_dir: Path) -> None:
    """Print exact `.mat` and `.wav` structure from extracted AASD directories."""
    mats = sorted(eeg_dir.rglob("*.mat"))
    wavs = sorted(audio_dir.rglob("*.wav"))
    print(f"\n=== AASD SCHEMA SUMMARY ===")
    print(f"Total .mat files: {len(mats)} | sample: {[str(p.relative_to(eeg_dir)) for p in mats[:5]]}")
    print(f"Total .wav files: {len(wavs)} | sample: {[str(p.relative_to(audio_dir)) for p in wavs[:5]]}")

    if mats:
        sample_mat = mats[0]
        print(f"\nInspecting {sample_mat.name}:")
        try:
            import scipy.io as sio
            d = sio.loadmat(str(sample_mat), squeeze_me=True, struct_as_record=False)
            for k, v in d.items():
                if k.startswith("__"):
                    continue
                if isinstance(v, np.ndarray):
                    print(f"  {k}: ndarray shape={v.shape} dtype={v.dtype}")
                else:
                    attrs = [a for a in dir(v) if not a.startswith("_")]
                    print(f"  {k}: {type(v).__name__} attrs={attrs[:15]}")
        except NotImplementedError:
            import h5py
            with h5py.File(str(sample_mat), "r") as f:
                def _walk(name: str, obj: object) -> None:
                    shape = getattr(obj, "shape", "")
                    dtype = getattr(obj, "dtype", "")
                    print(f"  /{name}: {type(obj).__name__} {shape} {dtype}")
                f.visititems(_walk)

    if wavs:
        import wave
        with wave.open(str(wavs[0]), "rb") as wf:
            print(f"\nSample WAV {wavs[0].name}: ch={wf.getnchannels()} sr={wf.getframerate()} dur={wf.getnframes()/wf.getframerate():.2f}s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AASD Zenodo 17413336 Downloader & Inspector")
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/aasd_data"))
    p.add_argument("--eeg-dir", type=Path, default=None, help="Existing Processed EEG dir (skips download)")
    p.add_argument("--audio-dir", type=Path, default=None, help="Existing Stimuli Audio dir (skips download)")
    p.add_argument("--inspect-only", action="store_true")
    args = p.parse_args(argv)

    if args.eeg_dir is not None and args.audio_dir is not None:
        inspect_aasd_schema(args.eeg_dir, args.audio_dir)
        return 0

    args.data_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_download_file, name, url, args.data_dir) for name, url in ZENODO_FILES.items()]
        paths = {name: fut.result() for name, fut in zip(ZENODO_FILES.keys(), futs)}

    eeg_dir = args.data_dir / "processed_eeg"
    audio_dir = args.data_dir / "stimuli_audio"
    _unzip_if_needed(paths["Processed_EEG.zip"], eeg_dir)
    _unzip_if_needed(paths["Stimuli_Audio.zip"], audio_dir)
    inspect_aasd_schema(eeg_dir, audio_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
