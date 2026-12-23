"""Track 1: Comparative EEG Channel-Count Experiment on Raw DTU (6 / 8 / 14 / 16 ch).

Strictly causal, subject-independent (Grouped LOSO) comparison of four nested
EEG montages on raw DTU 2-speaker AAD (`512 -> 64 Hz` causal DSP, montage-independent
referencing, zero TorchEEG zero-phase filtering, zero fabricated channels).

Usage:
  python -u scripts/114_kaggle_dtu_channel_count_study.py --smoke-only
  python -u scripts/114_kaggle_dtu_channel_count_study.py --n-folds 6 --epochs 18
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dtu_loader import (
    DTU_MONTAGES,
    discover_dtu_paths,
    inspect_dtu_dataset,
    load_dtu_subject_raw_trials,
    process_dtu_trial_causal_64hz,
)
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor
from src.models.ref_c_aad import RefCAADModel

DTU_16_INDEX: dict[str, int] = {ch: i for i, ch in enumerate(DTU_MONTAGES["DTU_16"])}
MONTAGE_INDICES: dict[str, list[int]] = {
    name: [DTU_16_INDEX[ch] for ch in chs] for name, chs in DTU_MONTAGES.items()
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [DTU-CH] {msg}", flush=True)


def _available_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _bootstrap_ci_paired(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        means[b] = float(np.mean(arr[idx]))
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_smoke_gate(search_root: Path) -> dict[str, Any]:
    """Fast pre-flight gate: referencing parity, FP32 repeatability, causal invariance, tie abstention, & schema."""
    t0 = time.perf_counter()
    _log("Running Stage 0 pre-flight smoke gate ...")

    # 1. Montage-independent referencing parity (6-ch direct == 6-ch sliced from 16-ch)
    rng = np.random.default_rng(123)
    raw_ch = list(DTU_MONTAGES["DTU_16"]) + ["M1", "M2", "Cz", "Pz"]
    raw_eeg = (20.0 * rng.standard_normal((1536, len(raw_ch)))).astype(np.float64)

    p6 = StatefulCausalEEGPreprocessor(
        raw_ch, selected_channels=DTU_MONTAGES["DTU_6"], fs_in=512, notch_hz=50.0,
        ref_mode="external_mastoid", ref_channels=("M1", "M2"),
    )
    p16 = StatefulCausalEEGPreprocessor(
        raw_ch, selected_channels=DTU_MONTAGES["DTU_16"], fs_in=512, notch_hz=50.0,
        ref_mode="external_mastoid", ref_channels=("M1", "M2"),
    )
    y6 = p6.process_chunk(raw_eeg)
    y16 = p16.process_chunk(raw_eeg)
    max_ref_diff = float(np.max(np.abs(y6 - y16[:, MONTAGE_INDICES["DTU_6"]])))
    assert max_ref_diff < 1e-6, f"Referencing parity failed: max_diff={max_ref_diff}"

    # 2. Causal future-sample mutation + FP32 repeatability on RefCAADModel
    for name, chs in DTU_MONTAGES.items():
        m = RefCAADModel(
            n_eeg_ch=len(chs), D_eeg=16, D_common=16, layers=5,
            direction="past", norm_mode="step_layer", adversary=False,
            n_classes=2, use_onset_audio=False, use_multilag=True, use_bilateral=True,
            audio_n_bands=8,
        ).eval()
        e1 = torch.randn(1, 640, len(chs), dtype=torch.float32)
        a0 = torch.randn(1, 640, 8, dtype=torch.float32)
        a1 = torch.randn(1, 640, 8, dtype=torch.float32)
        with torch.no_grad():
            o1 = m.forward_candidate_coupling(e1, [a0, a1])
            o2 = m.forward_candidate_coupling(e1.clone(), [a0.clone(), a1.clone()])
            rep_diff = float((o1 - o2).abs().max().item())
            assert rep_diff == 0.0, f"{name} FP32 repeatability failed: {rep_diff}"

            # Zero-EEG tie check
            ez = torch.zeros_like(e1)
            oz = m.forward_candidate_coupling(ez, [a0, a0.clone()])
            pz = torch.softmax(oz[0], dim=-1)
            assert abs(float(pz[0] - pz[1])) < 1e-5, f"{name} symmetric tie check failed: {pz}"

            # Causal prefix invariance: mutating t >= 320 must not affect t < 320 representation
            e_mut = e1.clone()
            e_mut[:, 320:, :] += 50.0
            a0_mut = a0.clone()
            a0_mut[:, 320:, :] += 50.0
            enc1 = m.encode_uncropped({"eeg": e1})
            enc2 = m.encode_uncropped({"eeg": e_mut})
            aenc1 = m.audio_encoder.forward_uncropped(a0[:, :, :1])
            aenc2 = m.audio_encoder.forward_uncropped(a0_mut[:, :, :1])
            prefix_diff_eeg = float((enc1["eeg"][:, :320] - enc2["eeg"][:, :320]).abs().max().item())
            prefix_diff_aud = float((aenc1[:, :320] - aenc2[:, :320]).abs().max().item())
            assert prefix_diff_eeg < 1e-5, f"{name} EEG causal prefix leaked: {prefix_diff_eeg}"
            assert prefix_diff_aud < 1e-5, f"{name} Audio causal prefix leaked: {prefix_diff_aud}"

    # 3. Inspect DTU dataset on Kaggle if mounted
    dtu_paths = discover_dtu_paths(search_root)
    schema = None
    if dtu_paths["eeg_dir"] is not None:
        schema = inspect_dtu_dataset(dtu_paths["eeg_dir"], dtu_paths["audio_dir"])
        _log(
            f"DTU schema: file={schema['sample_file']} fs={schema['fs_eeg']}Hz "
            f"n_ch={schema['n_channels']} eeg_shape={schema.get('eeg_shape')} "
            f"ref={schema['ref_mode']}({schema['ref_channels']}) "
            f"missing={schema['missing_by_cfg']}"
        )
        _log(f"DTU mat_top_keys={schema.get('mat_top_keys')} fw_hex64={schema.get('fw_hex64')} fw_parsed={schema.get('fw_parsed')}")
        _log(f"DTU eeg_other={schema.get('eeg_dir_other_files')} aud_other={schema.get('audio_dir_other_files')}")
        _log(f"DTU data_fields={schema.get('data_fields')} audio_dir={schema.get('audio_dir')} audio_samples={schema.get('audio_sample_files')}")
        for cfg_name, miss in schema["missing_by_cfg"].items():
            if miss:
                raise RuntimeError(f"DTU missing required channels for {cfg_name}: {miss}")
    else:
        _log(f"No DTU dataset found under {search_root}; synthetic smoke checks passed.")

    elapsed = time.perf_counter() - t0
    _log(f"Stage 0 smoke gate PASSED in {elapsed:.2f}s (max_ref_diff={max_ref_diff:.2e})")
    return {"passed": True, "elapsed_sec": round(elapsed, 3), "max_ref_diff": max_ref_diff, "schema": schema}


def build_or_load_dtu_cache(
    eeg_dir: Path,
    audio_dir: Path | None,
    cache_path: Path,
    max_subjects: int | None = None,
) -> dict[str, Any]:
    """Process raw DTU EEG + audio through strictly causal DSP once and cache 64 Hz arrays."""
    if cache_path.exists():
        _log(f"Loading existing causal DTU 64 Hz cache: {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    mat_files = sorted(eeg_dir.rglob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat subject files found in {eeg_dir}")
    if max_subjects is not None:
        mat_files = mat_files[: int(max_subjects)]

    _log(f"Building strictly causal 64 Hz DTU cache from {len(mat_files)} subject files (memory-safe sequential) ...")
    t0 = time.perf_counter()
    all_trials: list[dict[str, Any]] = []

    for s_idx, fp in enumerate(mat_files, start=1):
        ts_sub = time.perf_counter()
        raw_trials = load_dtu_subject_raw_trials(fp, audio_dir=audio_dir)
        n_tr = len(raw_trials)
        sid = raw_trials[0]["subject_id"] if raw_trials else fp.stem
        ref_m = None
        for tr in raw_trials:
            proc = process_dtu_trial_causal_64hz(tr)
            ref_m = proc["ref_mode"]
            all_trials.append({
                "subject_id": proc["subject_id"],
                "trial_id": proc["trial_id"],
                "eeg_64": proc["eeg_64"],
                "aud_64": proc["aud_64"],
                "target_idx": proc["target_idx"],
            })
            tr.clear()
        del raw_trials
        gc.collect()
        _log(f"  [{s_idx}/{len(mat_files)}] Processed {sid}: {n_tr} trials (ref={ref_m}) in {time.perf_counter() - ts_sub:.1f}s")

    all_trials.sort(key=lambda x: x["trial_id"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        subject_id=np.array([t["subject_id"] for t in all_trials], dtype=object),
        trial_id=np.array([t["trial_id"] for t in all_trials], dtype=object),
        eeg_64=np.array([t["eeg_64"] for t in all_trials], dtype=object),
        aud_64=np.array([t["aud_64"] for t in all_trials], dtype=object),
        target_idx=np.array([t["target_idx"] for t in all_trials], dtype=np.int64),
        channels=np.array(DTU_MONTAGES["DTU_16"], dtype=object),
    )
    _log(f"Saved causal DTU cache ({len(all_trials)} trials) in {time.perf_counter() - t0:.1f}s -> {cache_path}")
    d = np.load(cache_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _slice_windows(
    cache: dict[str, Any],
    trial_indices: Sequence[int],
    ch_indices: Sequence[int],
    win_samples: int = 640,
    hop_samples: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice trailing causal `(N, W, C)` EEG, `(N, 2, W, 8)` Audio, `(N,)` labels & trial_idx."""
    e_list, a_list, y_list, tidx_list = [], [], [], []
    for ti in trial_indices:
        e = np.asarray(cache["eeg_64"][ti], dtype=np.float32)[:, ch_indices]
        a = np.asarray(cache["aud_64"][ti], dtype=np.float32)
        y = int(cache["target_idx"][ti])
        t_len = min(e.shape[0], a.shape[1])
        for end in range(win_samples, t_len + 1, hop_samples):
            st = end - win_samples
            e_list.append(e[st:end])
            a_list.append(a[:, st:end, :])
            y_list.append(y)
            tidx_list.append(ti)
    return (
        np.stack(e_list, axis=0),
        np.stack(a_list, axis=0),
        np.array(y_list, dtype=np.int64),
        np.array(tidx_list, dtype=np.int64),
    )


def _train_eval_fold(
    *,
    montage_name: str,
    fold_id: int,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    cache: dict[str, Any],
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    ckpt_dir: Path,
    win_samples: int = 640,
    hop_samples: int = 32,
    tie_eps: float = 1e-4,
) -> dict[str, Any]:
    torch.manual_seed(seed + fold_id)
    np.random.seed(seed + fold_id)
    dev = torch.device(device)
    ch_idx = MONTAGE_INDICES[montage_name]

    e_tr, a_tr, y_tr, _ = _slice_windows(cache, train_idx, ch_idx, win_samples, hop_samples)
    e_va, a_va, y_va, _ = _slice_windows(cache, val_idx, ch_idx, win_samples, hop_samples)
    e_te, a_te, y_te, te_trial_ids = _slice_windows(cache, test_idx, ch_idx, win_samples, hop_samples)

    model = RefCAADModel(
        n_eeg_ch=len(ch_idx),
        D_eeg=16,
        D_common=16,
        layers=5,
        direction="past",
        dropout=0.1,
        adversary=False,
        n_classes=2,
        norm_mode="step_layer",
        use_onset_audio=False,
        use_multilag=True,
        use_bilateral=True,
        audio_n_bands=8,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(e_tr), torch.from_numpy(a_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for ep in range(epochs):
        model.train()
        for eb, ab, yb in tr_loader:
            eb, ab, yb = eb.to(dev), ab.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_logits = []
            for s in range(0, len(e_va), batch_size * 2):
                eb = torch.from_numpy(e_va[s : s + batch_size * 2]).to(dev)
                ab = torch.from_numpy(a_va[s : s + batch_size * 2]).to(dev)
                lg = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
                va_logits.append(lg.cpu())
            va_lg = torch.cat(va_logits, dim=0)
            va_loss = float(F.cross_entropy(va_lg, torch.from_numpy(y_va)).item())
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_path = ckpt_dir / montage_name / f"fold_{fold_id:02d}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "montage": montage_name, "channels": DTU_MONTAGES[montage_name]}, ckpt_path)

    def _predict(e_np: np.ndarray, a_np: np.ndarray) -> tuple[np.ndarray, float]:
        probs_list = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(e_np), batch_size * 2):
                eb = torch.from_numpy(e_np[s : s + batch_size * 2]).to(dev)
                ab = torch.from_numpy(a_np[s : s + batch_size * 2]).to(dev)
                lg = model.forward_candidate_coupling(eb, [ab[:, 0], ab[:, 1]])
                probs_list.append(torch.softmax(lg, dim=-1).cpu().numpy())
        ms_per_hop = ((time.perf_counter() - t0) * 1000.0) / max(1, len(e_np))
        return np.concatenate(probs_list, axis=0), ms_per_hop

    probs, ms_hop_gpu = _predict(e_te, a_te)
    margins = np.abs(probs[:, 0] - probs[:, 1])
    abstain = margins <= tie_eps
    preds = np.where(abstain, -1, np.argmax(probs, axis=1))
    hop_acc = float(np.mean(preds == y_te))

    # Trial-level majority accuracy & per-subject accuracy
    trial_accs = []
    subj_map: dict[str, list[float]] = {}
    for ti in test_idx:
        m = te_trial_ids == ti
        p_t = probs[m]
        mean_p = np.mean(p_t, axis=0)
        pred_t = -1 if abs(float(mean_p[0] - mean_p[1])) <= tie_eps else int(np.argmax(mean_p))
        ok = float(pred_t == int(cache["target_idx"][ti]))
        trial_accs.append(ok)
        sid = str(cache["subject_id"][ti])
        subj_map.setdefault(sid, []).append(float(np.mean(preds[m] == y_te[m])))

    # Negative controls on held-out test set
    p_zero, _ = _predict(np.zeros_like(e_te), a_te)
    acc_zero = float(np.mean(np.where(np.abs(p_zero[:, 0] - p_zero[:, 1]) <= tie_eps, -1, np.argmax(p_zero, axis=1)) == y_te))

    rng_ctrl = np.random.default_rng(seed + fold_id + 999)
    e_shuf = e_te[:, rng_ctrl.permutation(e_te.shape[1]), :]
    p_shuf, _ = _predict(e_shuf, a_te)
    acc_shuf = float(np.mean(np.argmax(p_shuf, axis=1) == y_te))

    perm_t = rng_ctrl.permutation(len(e_te))
    p_mis, _ = _predict(e_te[perm_t], a_te)
    acc_mis = float(np.mean(np.argmax(p_mis, axis=1) == y_te))

    return {
        "montage": montage_name,
        "n_ch": len(ch_idx),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "fold": fold_id,
        "hop_acc": hop_acc,
        "abstain_rate": float(np.mean(abstain)),
        "trial_acc": float(np.mean(trial_accs)),
        "subj_hop_accs": {k: float(np.mean(v)) for k, v in subj_map.items()},
        "ms_per_hop_gpu": float(ms_hop_gpu),
        "ctrl_zero_eeg": acc_zero,
        "ctrl_time_shuffle": acc_shuf,
        "ctrl_audio_mismatch": acc_mis,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/dtu_channel_study"))
    ap.add_argument("--n-folds", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate(args.search_root)
    if args.smoke_only:
        return 0

    paths = discover_dtu_paths(args.search_root)
    if paths["eeg_dir"] is None:
        raise FileNotFoundError(f"Could not find DTU_EEG_Raw under {args.search_root}")

    cache = build_or_load_dtu_cache(
        paths["eeg_dir"], paths["audio_dir"],
        args.out_dir / "cache" / "dtu_causal_64hz_16ch.npz",
        max_subjects=args.max_subjects,
    )

    subjects = sorted({str(s) for s in cache["subject_id"]})
    n_folds = min(int(args.n_folds), len(subjects))
    subj_groups = [subjects[i::n_folds] for i in range(n_folds)]
    devices = _available_devices()
    _log(f"Running {n_folds}-fold Grouped LOSO across {len(subjects)} DTU subjects on {devices} ...")

    jobs = []
    for f_idx in range(n_folds):
        test_subjs = set(subj_groups[f_idx])
        val_subjs = set(subj_groups[(f_idx + 1) % n_folds])
        train_subjs = set(subjects) - test_subjs - val_subjs
        tr_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in train_subjs]
        va_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in val_subjs]
        te_i = [i for i, s in enumerate(cache["subject_id"]) if str(s) in test_subjs]
        for m_name in ("DTU_6", "DTU_8", "DTU_14", "DTU_16"):
            jobs.append((m_name, f_idx, tr_i, va_i, te_i))

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {}
        for j_idx, (m_name, f_idx, tr_i, va_i, te_i) in enumerate(jobs):
            dev = devices[j_idx % len(devices)]
            fut = ex.submit(
                _train_eval_fold,
                montage_name=m_name,
                fold_id=f_idx,
                train_idx=tr_i,
                val_idx=va_i,
                test_idx=te_i,
                cache=cache,
                device=dev,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                ckpt_dir=args.out_dir / "checkpoints",
            )
            futs[fut] = (m_name, f_idx)
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            _log(
                f"  {res['montage']} fold {res['fold']:02d}: hop={res['hop_acc']:.3f} "
                f"trial={res['trial_acc']:.3f} zero={res['ctrl_zero_eeg']:.3f} "
                f"shuf={res['ctrl_time_shuffle']:.3f} mis={res['ctrl_audio_mismatch']:.3f}"
            )

    summary_rows: list[dict[str, Any]] = []
    subj_scores_by_m: dict[str, dict[str, float]] = {}
    for m_name in ("DTU_6", "DTU_8", "DTU_14", "DTU_16"):
        sub = [r for r in results if r["montage"] == m_name]
        s_map: dict[str, float] = {}
        for r in sub:
            s_map.update(r["subj_hop_accs"])
        subj_scores_by_m[m_name] = s_map
        vals = np.array([s_map[s] for s in sorted(s_map)], dtype=np.float64)
        mean_h, lo_h, hi_h = _bootstrap_ci_paired(vals)
        base_vals = np.array([subj_scores_by_m["DTU_6"][s] for s in sorted(s_map)], dtype=np.float64)
        d_mean, d_lo, d_hi = _bootstrap_ci_paired(vals - base_vals)
        row = {
            "montage": m_name,
            "n_ch": sub[0]["n_ch"],
            "n_params": sub[0]["n_params"],
            "hop_acc_mean": round(mean_h, 4),
            "hop_acc_ci95": [round(lo_h, 4), round(hi_h, 4)],
            "delta_vs_6ch": round(d_mean, 4),
            "delta_ci95": [round(d_lo, 4), round(d_hi, 4)],
            "trial_acc_mean": round(float(np.mean([r["trial_acc"] for r in sub])), 4),
            "abstain_rate": round(float(np.mean([r["abstain_rate"] for r in sub])), 4),
            "ms_per_hop_gpu": round(float(np.mean([r["ms_per_hop_gpu"] for r in sub])), 4),
            "ctrl_zero_eeg": round(float(np.mean([r["ctrl_zero_eeg"] for r in sub])), 4),
            "ctrl_time_shuffle": round(float(np.mean([r["ctrl_time_shuffle"] for r in sub])), 4),
            "ctrl_audio_mismatch": round(float(np.mean([r["ctrl_audio_mismatch"] for r in sub])), 4),
        }
        summary_rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"smoke": smoke, "summary": summary_rows, "folds": results}
    (args.out_dir / "dtu_channel_study_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    with (args.out_dir / "dtu_channel_study_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    _log("=== DTU CHANNEL-COUNT SUMMARY (Grouped LOSO, 10s causal) ===")
    for row in summary_rows:
        _log(
            f"  {row['montage']:6s} ({row['n_ch']:2d}ch, {row['n_params']:5d}p) | "
            f"hop={row['hop_acc_mean']:.3f} {row['hop_acc_ci95']} | "
            f"delta={row['delta_vs_6ch']:+.3f} {row['delta_ci95']} | "
            f"trial={row['trial_acc_mean']:.3f} | zero={row['ctrl_zero_eeg']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
