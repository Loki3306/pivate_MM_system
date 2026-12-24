"""Batch multi-trial raw-to-output real-time evaluation (Step 1A-Full).

Runs `scripts/67_dynamic_aad_raw_realtime_e2e.py:run_raw_realtime_e2e` across
N stratified `outer_test_20` trials using strictly fold-matched checkpoints,
parallel HF prefetching, and unpaced (`speedup=0.0`) execution to verify
multi-trial raw-to-output accuracy and real-audio `si_sdr_gain_db`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.imu_preprocessing import clean_imu_dataframe


def _load_fold_models(
    *,
    fold: int,
    h1b_ckpt_dir: Path,
    selector_ckpt_dir: Path,
) -> tuple[torch.nn.Module, DynamicCandidateAADNet]:
    h1b_ckpt = h1b_ckpt_dir / f"fold_{fold:02d}.pt"
    if not h1b_ckpt.exists():
        h1b_ckpt = h1b_ckpt_dir / f"fold_{fold}.pt"
    sel_ckpt = selector_ckpt_dir / f"dynamic_candidate_fold{fold}.pt"
    if not h1b_ckpt.exists():
        raise FileNotFoundError(f"Missing H1b checkpoint for fold {fold} in {h1b_ckpt_dir}")
    if not sel_ckpt.exists():
        raise FileNotFoundError(f"Missing selector checkpoint for fold {fold}: {sel_ckpt}")

    h1b_raw = torch.load(str(h1b_ckpt), map_location="cpu", weights_only=False)
    h1b_sd = h1b_raw
    if isinstance(h1b_sd, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in h1b_sd and isinstance(h1b_sd[key], dict):
                h1b_sd = h1b_sd[key]
                break
    n_seg = 1
    if isinstance(h1b_sd, dict) and "head.seg_w.weight" in h1b_sd:
        d_common = int(h1b_sd["head.w.weight"].shape[1]) if "head.w.weight" in h1b_sd else 16
        n_seg = max(1, int(h1b_sd["head.seg_w.weight"].shape[1]) // max(1, d_common))
    ref = s64.build_h1b_model(n_eeg_ch=6, n_segments=n_seg, audio_n_bands=8)
    ref.load_state_dict(h1b_sd)
    ref.eval()

    sd = torch.load(str(sel_ckpt), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    imu_w = sd.get("imu_scorer.0.weight") if isinstance(sd, dict) else None
    in_imu = int(imu_w.shape[1]) if imu_w is not None else 7
    has_rel_tcn = isinstance(sd, dict) and "rel_tcn.stem.weight" in sd
    rel_seq_ch = int(sd["rel_tcn.stem.weight"].shape[1]) if has_rel_tcn else 8
    has_imu_tcn = isinstance(sd, dict) and "imu_rel_tcn.stem.weight" in sd
    imu_seq_ch = int(sd["imu_rel_tcn.stem.weight"].shape[1]) if has_imu_tcn else 6
    sel = DynamicCandidateAADNet(
        rel_dim=(16 if in_imu in (9, 25) else 14),
        use_imu_encoder=bool(in_imu in (23, 25)),
        use_rel_tcn=has_rel_tcn,
        rel_seq_ch=rel_seq_ch,
        use_imu_rel_tcn=has_imu_tcn,
        imu_rel_seq_ch=imu_seq_ch,
    )
    sel.load_state_dict(sd, strict=True)
    sel.eval()
    return ref, sel


def select_stratified_outer_trials(
    *,
    oof_npz: Path,
    split_manifest: Path,
    n_trials: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select `n_trials` unique trials stratified across the 5 outer_test_20 folds."""
    z = np.load(str(oof_npz), allow_pickle=True)
    subjects = np.asarray(z["subjects"]).astype(int)
    trial_ids = np.asarray(z["trial_ids"]).astype(int)
    y_all = np.asarray(z["y_all"]).astype(int)

    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)

    per_fold_k = max(1, (n_trials + len(manifest["folds"]) - 1) // len(manifest["folds"]))
    picked: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for f_idx, f_obj in enumerate(manifest["folds"]):
        te_gidx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
        # Group global indices into unique (subject, trial_id)
        trials_in_fold: list[tuple[int, int, int]] = []
        seen_local: set[tuple[int, int]] = set()
        for g in te_gidx:
            key = (int(subjects[g]), int(trial_ids[g]))
            if key in seen_local or key in seen_pairs:
                continue
            seen_local.add(key)
            trials_in_fold.append((key[0], key[1], int(y_all[g])))
        rng.shuffle(trials_in_fold)
        for s_num, t_num, tgt in trials_in_fold[: per_fold_k + 2]:
            seen_pairs.add((s_num, t_num))
            picked.append(
                {
                    "fold": int(f_idx),
                    "subject_num": s_num,
                    "trial_num": t_num,
                    "subject_str": f"S{s_num:02d}",
                    "trial_str": f"eval_{(t_num % 100) + 1:03d}",
                    "target_idx": tgt,
                }
            )
    return picked


def _extract_raw_trial_from_hf(
    *,
    hf_root: Path,
    subj_str: str,
    trial_str: str,
    target_idx: int,
    duration_sec: float,
    eeg_channels: tuple[str, ...] = ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
) -> dict[str, Any]:
    eeg_pq = hf_root / "data" / "eeg" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    gaze_pq = hf_root / "data" / "gaze" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    imu_pq = hf_root / "data" / "imu" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    timing_json = hf_root / "media" / "timing" / f"subject={subj_str}" / f"trial={trial_str}.json"
    flac_dir = hf_root / "media" / "audio" / trial_str

    df_eeg = pd.read_parquet(eeg_pq)
    df_gaze = pd.read_parquet(gaze_pq)
    df_imu_raw = pd.read_parquet(imu_pq)
    timing = json.loads(timing_json.read_text(encoding="utf-8"))

    col_map = {c.upper(): c for c in df_eeg.columns}
    eeg_cols = []
    for ch in eeg_channels:
        if ch.upper() in col_map:
            eeg_cols.append(col_map[ch.upper()])
        elif f"CH_{ch.upper()}" in col_map:
            eeg_cols.append(col_map[f"CH_{ch.upper()}"])
        else:
            raise KeyError(f"Missing EEG channel {ch} in {eeg_pq}: {list(df_eeg.columns)}")
    eeg_sel = np.nan_to_num(df_eeg[eeg_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Clean Gaze (finite t, mergesort monotonic, dedup) matching src/data/gaze_loader.py
    gt_raw = df_gaze["t"].to_numpy(dtype=np.float64)
    g_fin = np.isfinite(gt_raw)
    df_gaze_clean = df_gaze.loc[g_fin].copy()
    if len(df_gaze_clean) > 1:
        df_gaze_clean = df_gaze_clean.sort_values("t", kind="mergesort").drop_duplicates(subset=["t"], keep="last")
    gaze_t = df_gaze_clean["t"].to_numpy(dtype=np.float64)
    gaze_xyz = df_gaze_clean[["gaze3d_x", "gaze3d_y", "gaze3d_z"]].to_numpy(dtype=np.float32)
    gaze_valid = (
        np.isfinite(gaze_xyz).all(axis=1)
        & np.isfinite(df_gaze_clean["gaze2d_x"].to_numpy(dtype=np.float32))
    )

    # Clean IMU (drop interleaved ~7% all-NaN rows, mergesort monotonic, dedup)
    # `clean_imu_dataframe` returns a dict of 1D numpy arrays
    imu_clean = clean_imu_dataframe(df_imu_raw)
    imu_t = np.asarray(imu_clean["t"], dtype=np.float64)
    imu_acc = np.column_stack([imu_clean["ax"], imu_clean["ay"], imu_clean["az"]]).astype(np.float32)
    imu_gyro = np.column_stack([imu_clean["gx"], imu_clean["gy"], imu_clean["gz"]]).astype(np.float32)

    raw_trial = {
        "eeg_500hz": eeg_sel,
        "eeg_channels": list(eeg_channels),
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "target_idx": int(target_idx),
    }
    aligned = s67.align_raw_trial_with_timing_json(raw_trial, timing)
    aligned["aud_16khz"] = s67._load_flac_4ch(flac_dir, sample_rate_hz=16000, duration_sec=duration_sec)
    return aligned


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Batch multi-trial raw-to-output real-time evaluation.")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--h1b-ckpt-dir", type=Path, required=True)
    p.add_argument("--selector-ckpt-dir", type=Path, required=True)
    p.add_argument("--hf-cache-dir", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--hop-sec", type=float, default=0.5)
    p.add_argument("--duration-sec", type=float, default=30.0)
    p.add_argument("--filter-mode", choices=("ema", "hmm"), default="hmm")
    p.add_argument("--controller-mode", choices=("A_conf", "B_heintz", "C_hybrid"), default="A_conf")
    p.add_argument("--controller-profile", choices=("default", "risk_aware"), default="default")
    p.add_argument("--hf-workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "stage6_batch_raw_realtime")
    args = p.parse_args(argv)

    trials = select_stratified_outer_trials(
        oof_npz=args.oof_npz,
        split_manifest=args.split_manifest,
        n_trials=args.n_trials,
        seed=args.seed,
    )
    print(f"Selected {len(trials)} outer_test_20 trials across 5 folds.")

    from huggingface_hub import snapshot_download

    patterns: list[str] = []
    for tr in trials:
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

    t0 = time.perf_counter()
    hf_root = Path(
        snapshot_download(
            repo_id="aspire-osu/maestro-eeg-dataset",
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(args.hf_cache_dir),
            max_workers=int(args.hf_workers),
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
    print(f"HF parallel prefetch ({args.hf_workers} workers) finished in {time.perf_counter() - t0:.1f}s -> {hf_root}")

    fold_models: dict[int, tuple[torch.nn.Module, DynamicCandidateAADNet]] = {}
    for f in sorted({tr["fold"] for tr in trials}):
        fold_models[f] = _load_fold_models(
            fold=f,
            h1b_ckpt_dir=args.h1b_ckpt_dir,
            selector_ckpt_dir=args.selector_ckpt_dir,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_trial: list[dict[str, Any]] = []
    print("trial        | f | tgt | hops | ctrl_acc | argmax_acc | maj | fin | gain_30s | gain_act | miss | cb_p99")
    for idx, tr in enumerate(trials):
        if len(per_trial) >= args.n_trials:
            break
        ref_m, sel_m = fold_models[tr["fold"]]
        try:
            trial_data = _extract_raw_trial_from_hf(
                hf_root=hf_root,
                subj_str=tr["subject_str"],
                trial_str=tr["trial_str"],
                target_idx=tr["target_idx"],
                duration_sec=args.duration_sec,
            )
        except FileNotFoundError as exc:
            print(f"[SKIP] {tr['subject_str']}/{tr['trial_str']}: {exc}")
            continue
        t_out = args.out_dir / f"{tr['subject_str']}_{tr['trial_str']}"
        summary = s67.run_raw_realtime_e2e(
            ref_model=ref_m,
            selector=sel_m,
            trial_data=trial_data,
            out_dir=t_out,
            filter_mode=args.filter_mode,
            controller_mode=args.controller_mode,
            controller_profile=args.controller_profile,
            hop_sec=args.hop_sec,
            speedup=0.0,
            data_label="REAL_DATA_BATCH_OUTER_TEST_20",
            device=args.device,
            quiet=True,
        )
        tl = summary["timeline"]
        tgt = int(tr["target_idx"])
        tgt_spk = f"src_{tgt}"
        ctrl_hits = sum(1 for r in tl if r.get("chosen_speaker") == tgt_spk)
        argmax_preds = [int(np.argmax(r["probs"])) for r in tl]
        argmax_hits = sum(1 for p in argmax_preds if p == tgt)
        n_hops = max(1, len(tl))
        maj_pred = Counter(argmax_preds).most_common(1)[0][0] if argmax_preds else -1
        fin_pred = argmax_preds[-1] if argmax_preds else -1

        am = summary.get("real_audio_metrics") or {}
        gain_db = float(am.get("si_sdr_gain_db", float("nan")))
        gain_act_db = float(am.get("si_sdr_gain_active_db", float("nan")))
        cb_p99 = float(summary["audio_callback_stats"]["p99_ms"])
        miss = int(summary["deadline_missed"])

        row = {
            **tr,
            "n_active_hops": len(tl),
            "hop_ctrl_acc": ctrl_hits / n_hops,
            "hop_argmax_acc": argmax_hits / n_hops,
            "trial_majority_correct": bool(maj_pred == tgt),
            "trial_final_correct": bool(fin_pred == tgt),
            "si_sdr_raw_db": am.get("si_sdr_raw_db"),
            "si_sdr_enhanced_db": am.get("si_sdr_enhanced_db"),
            "si_sdr_gain_db": gain_db,
            "si_sdr_gain_active_db": gain_act_db,
            "deadline_missed": miss,
            "hop_compute_p99_ms": float(summary["hop_compute_p99_ms"]),
            "cb_p99_ms": cb_p99,
        }
        per_trial.append(row)
        print(
            f"{tr['subject_str']}/{tr['trial_str']} | {tr['fold']} |  {tgt}  | {len(tl):4d} | "
            f"{row['hop_ctrl_acc']:8.3f} | {row['hop_argmax_acc']:10.3f} | "
            f" {int(row['trial_majority_correct'])}  |  {int(row['trial_final_correct'])}  | "
            f"{gain_db:+8.3f} | {gain_act_db:+8.3f} | {miss:4d} | {cb_p99:6.3f}"
        )

    agg = {
        "data_label": "REAL_DATA_BATCH_OUTER_TEST_20",
        "doa_source": "ORACLE_DOA_PROXY: MAESTRO_SPEAKER_AZIMUTH_DEG",
        "filter_mode": args.filter_mode,
        "controller_mode": args.controller_mode,
        "controller_profile": args.controller_profile,
        "n_trials": len(per_trial),
        "hop_sec": float(args.hop_sec),
        "mean_hop_ctrl_acc": float(np.mean([r["hop_ctrl_acc"] for r in per_trial])),
        "mean_hop_argmax_acc": float(np.mean([r["hop_argmax_acc"] for r in per_trial])),
        "trial_majority_acc": float(np.mean([r["trial_majority_correct"] for r in per_trial])),
        "trial_final_acc": float(np.mean([r["trial_final_correct"] for r in per_trial])),
        "mean_si_sdr_gain_db": float(np.nanmean([r["si_sdr_gain_db"] for r in per_trial])),
        "median_si_sdr_gain_db": float(np.nanmedian([r["si_sdr_gain_db"] for r in per_trial])),
        "mean_si_sdr_gain_active_db": float(np.nanmean([r["si_sdr_gain_active_db"] for r in per_trial])),
        "median_si_sdr_gain_active_db": float(np.nanmedian([r["si_sdr_gain_active_db"] for r in per_trial])),
        "total_deadline_missed": int(sum(r["deadline_missed"] for r in per_trial)),
        "max_cb_p99_ms": float(max(r["cb_p99_ms"] for r in per_trial)),
        "per_trial": per_trial,
    }
    (args.out_dir / "batch_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\n=== Batch Raw Real-Time Summary ===")
    print(json.dumps({k: v for k, v in agg.items() if k != "per_trial"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
