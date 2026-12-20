"""EXP-07 (V3.5): Factorized Model Upgrade Ablation (Causal Norm + Modality Gate + 5-Scale Distilled EEG).

Tests 4 strictly controlled 1-factor-at-a-time model arms for improving steady & unseen-subject
(LOSO) 4-way and 2-way accuracy, with `--fast-gate` (Fold 0, ~3-4 min) before any full sweep:
  - `arm0_v3_baseline`    : Standard 26-dim V3RichLatentUnifiedNet
  - `arm1_causal_norm`    : + causal_standardize_v3_trajectories (running causal EMA normalization)
  - `arm2_mod_gate`       : + Modality-Reliability Gate (use_modality_gate=True)
  - `arm3_distill_5scale` : + 5-scale distilled prefix-causal EEG (0.5s..10s, 31 dims)

Usage:
  python -u scripts/106_v3_5_model_ablation.py \
      --b2-npz ... --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ... \
      --regime loso --fast-gate --out-dir /kaggle/working/v3_5_gate
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import contextlib
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.transition_evidence_net import stitch_continuous_30s_trials
from src.models.v3_unified_multimodal import (
    V3RichLatentUnifiedNet,
    build_v3_hop_features_from_cache,
    causal_standardize_v3_trajectories,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s99 = importlib.import_module("scripts.99_v3_unified_multimodal_train")
s103 = importlib.import_module("scripts.103_exp04c_controlled_ablation")
s104 = importlib.import_module("scripts.104_exp05_transition_suite")
s105 = importlib.import_module("scripts.105_exp06_switching_ablation")


def _train_v3_arm_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    *,
    use_modality_gate: bool,
    device: torch.device,
    stream_obj: Any = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Train one V3/V3.5 steady-state arm and return `(te_logits_calibrated, zero_spread)`."""
    ctx = torch.cuda.stream(stream_obj) if (device.type == "cuda" and stream_obj is not None) else contextlib.nullcontext()
    with ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device).manual_seed(int(seed))
        model = V3RichLatentUnifiedNet(in_dim=int(x_tr.shape[-1]), use_modality_gate=bool(use_modality_gate)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4, min_lr=1e-5)

        xtr = torch.from_numpy(x_tr).to(device=device, dtype=torch.float32)
        ytr = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
        xva = torch.from_numpy(x_va).to(device=device, dtype=torch.float32)
        yva = torch.from_numpy(y_va).to(device=device, dtype=torch.long)
        xte = torch.from_numpy(x_te).to(device=device, dtype=torch.float32)

        k_cand = int(x_tr.shape[2])
        best_loss = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        bad = 0

        for _ in range(int(epochs)):
            model.train()
            perm = torch.randperm(xtr.shape[0], generator=gen, device=device)
            for s0 in range(0, xtr.shape[0], int(batch_size)):
                b = perm[s0 : s0 + int(batch_size)]
                bsz = int(b.numel())
                slot_perm = torch.argsort(torch.rand((bsz, k_cand), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                xb = torch.gather(xtr[b], 2, slot_perm[:, None, :, None].expand(-1, xtr.shape[1], -1, xtr.shape[3]))
                yb = inv_perm[torch.arange(bsz, device=device), ytr[b]]

                opt.zero_grad(set_to_none=True)
                out = model.forward_sequence(xb)
                lg = out["logits"][:, 4:, :]  # skip initial 2s anchor
                yt = yb.unsqueeze(1).expand(-1, lg.shape[1])
                loss = F.cross_entropy(lg.reshape(-1, k_cand), yt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                va_lg = model.forward_sequence(xva)["logits"][:, 4:, :]
                yv = yva.unsqueeze(1).expand(-1, va_lg.shape[1])
                vl = float(F.cross_entropy(va_lg.reshape(-1, k_cand), yv.reshape(-1)).item())
                sch.step(vl)
                if vl < best_loss:
                    best_loss = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 8:
                        break

        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        with torch.no_grad():
            z_out = model.forward_sequence(torch.zeros((2, x_te.shape[1], k_cand, x_te.shape[-1]), device=device))
            z_spread = float((z_out["probs"] - (1.0 / k_cand)).abs().max().item())
            te_lg = model.forward_sequence(xte)["logits"].float().cpu().numpy()
        if device.type == "cuda" and stream_obj is not None:
            stream_obj.synchronize()
    return te_lg, z_spread


def _eval_4w_2w_metrics(lg_btk: np.ndarray, y_true: np.ndarray, s_true: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Compute exact Hop & 30s 4-way and 2-way accuracy + subject-clustered 95% CI."""
    n_b, t_h, k_c = lg_btk.shape
    hop_preds = lg_btk.argmax(axis=-1)
    hop_4w = float(np.mean(hop_preds == y_true[:, None]))

    # 30s trial-level mean logit vote
    trial_lg = lg_btk[:, 4:, :].mean(axis=1)
    trial_preds = trial_lg.argmax(axis=-1)
    acc_30s_4w = float(np.mean(trial_preds == y_true))
    ci_lo, ci_hi = s103._subject_bootstrap_ci(hop_preds, y_true, s_true, n_boot=500, seed=seed)

    # Standard 2-way (true vs each distractor)
    pairs_hop, pairs_30s = [], []
    for k in range(k_c):
        m = y_true != k
        if not np.any(m):
            continue
        pairs_hop.append(lg_btk[m, :, y_true[m]].T > lg_btk[m, :, k].T)
        pairs_30s.append(trial_lg[m, y_true[m]] > trial_lg[m, k])
    hop_2w = float(np.mean(np.concatenate([p.ravel() for p in pairs_hop]))) if pairs_hop else 0.0
    acc_30s_2w = float(np.mean(np.concatenate(pairs_30s))) if pairs_30s else 0.0
    return {
        "hop_4w": hop_4w,
        "hop_2w": hop_2w,
        "acc_30s_4w": acc_30s_4w,
        "acc_30s_2w": acc_30s_2w,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def run_v3_5_regime(
    *,
    regime_name: str,
    splits: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]],
    eeg_win: np.ndarray,
    aud_win: np.ndarray,
    ea640_win: np.ndarray,
    win_feats_v3: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    seeds: list[int],
    devices: list[str] | None = None,
    streams_per_gpu: int = 2,
    v3_epochs: int = 35,
    eeg_epochs: int = 8,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Run controlled 4-arm V3.5 model ablation across all available GPUs."""
    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d_str in devices:
        if d_str.startswith("cuda"):
            for _ in range(max(1, int(streams_per_gpu))):
                slots.append((d_str, torch.cuda.Stream(device=torch.device(d_str))))
        else:
            slots.append((d_str, None))

    run_count = len(splits) if max_folds is None else min(len(splits), max(1, int(max_folds)))
    arm_names = ("arm0_v3_baseline", "arm1_causal_norm", "arm2_mod_gate", "arm3_distill_5scale")

    # 1) Prepare per-fold trajectories & distilled 5-scale EEG in parallel across GPUs
    fold_data: list[dict[str, Any]] = [{} for _ in range(run_count)]

    def _prep_eeg_fold(fi: int, d_str: str, st_obj: Any) -> None:
        fold_id, _fn, tr_idx, va_idx, te_idx = splits[fi]
        dev = torch.device(d_str)
        t0 = time.perf_counter()
        x_tr, y_tr, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, s_te, _ = s99.build_trial_trajectories_v3(win_feats_v3, y_all, subjects, trial_ids, te_idx)

        aud_tr_w = np.ascontiguousarray(np.transpose(aud_win[tr_idx], (0, 2, 3, 1)))
        aud_va_w = np.ascontiguousarray(np.transpose(aud_win[va_idx], (0, 2, 3, 1)))
        e30_tr, e10_tr = s105._whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, tr_idx)
        e30_va, e10_va = s105._whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, va_idx)
        e30_te, _ = s105._whiten_30s_and_slice_windows(eeg_win, subjects, trial_ids, te_idx)

        a30_tr_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, tr_idx)
        a30_va_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, va_idx)
        a30_te_tkm, _, _ = stitch_continuous_30s_trials(aud_win, subjects, trial_ids, te_idx)
        a30_tr = np.ascontiguousarray(np.transpose(a30_tr_tkm, (0, 2, 3, 1)))
        a30_va = np.ascontiguousarray(np.transpose(a30_va_tkm, (0, 2, 3, 1)))
        a30_te = np.ascontiguousarray(np.transpose(a30_te_tkm, (0, 2, 3, 1)))

        ctx = torch.cuda.stream(st_obj) if (dev.type == "cuda" and st_obj is not None) else contextlib.nullcontext()
        with ctx:
            ms_dist = s105._train_distilled_multiscale_eeg(
                e10_tr, aud_tr_w, y_all[tr_idx], ea640_win[tr_idx],
                e10_va, aud_va_w, y_all[va_idx],
                device=dev, epochs=eeg_epochs, batch_size=(128 if dev.type == "cuda" else 8), seed=seeds[0] + fold_id,
            )
            ms_tr = s104._infer_multiscale_eeg(ms_dist, e30_tr, a30_tr, dev)
            ms_va = s104._infer_multiscale_eeg(ms_dist, e30_va, a30_va, dev)
            ms_te = s104._infer_multiscale_eeg(ms_dist, e30_te, a30_te, dev)
            if dev.type == "cuda" and st_obj is not None:
                st_obj.synchronize()

        x_tr_n = causal_standardize_v3_trajectories(x_tr)
        x_va_n = causal_standardize_v3_trajectories(x_va)
        x_te_n = causal_standardize_v3_trajectories(x_te)

        x_tr_31 = causal_standardize_v3_trajectories(np.concatenate([x_tr, ms_tr], axis=-1))
        x_va_31 = causal_standardize_v3_trajectories(np.concatenate([x_va, ms_va], axis=-1))
        x_te_31 = causal_standardize_v3_trajectories(np.concatenate([x_te, ms_te], axis=-1))

        fold_data[fi] = {
            "fold_id": fold_id, "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "s_te": s_te,
            "arm0_v3_baseline": (x_tr, x_va, x_te, False),
            "arm1_causal_norm": (x_tr_n, x_va_n, x_te_n, False),
            "arm2_mod_gate": (x_tr_n, x_va_n, x_te_n, True),
            "arm3_distill_5scale": (x_tr_31, x_va_31, x_te_31, True),
        }
        s80._log(f"[{regime_name.upper()}] Prep+Distill Fold {fi + 1}/{run_count} ({d_str}) done ({time.perf_counter() - t0:.1f}s)")

    s88._run_jobs_dynamic(run_count, slots, _prep_eeg_fold)

    # 2) Train all (arm x seed x fold) V3/V3.5 jobs in parallel across all GPUs
    jobs = [(aname, si, fi) for fi in range(run_count) for si in range(len(seeds)) for aname in arm_names]
    te_lg_map: dict[tuple[str, int, int], np.ndarray] = {}
    zsp_map: dict[tuple[str, int, int], float] = {}

    def _v3_job(j_idx: int, d_str: str, st_obj: Any) -> None:
        aname, si, fi = jobs[j_idx]
        fd = fold_data[fi]
        x_tr_a, x_va_a, x_te_a, use_gate = fd[aname]
        lg, zsp = _train_v3_arm_fold(
            x_tr_a, fd["y_tr"], x_va_a, fd["y_va"], x_te_a,
            use_modality_gate=use_gate, device=torch.device(d_str), stream_obj=st_obj,
            epochs=v3_epochs, seed=seeds[si] + fd["fold_id"] * 13,
        )
        te_lg_map[(aname, si, fi)] = lg
        zsp_map[(aname, si, fi)] = zsp

    s80._log(f"[{regime_name.upper()}] Training {len(jobs)} V3/V3.5 jobs across {len(slots)} slots on {devices}...")
    s88._run_jobs_dynamic(len(jobs), slots, _v3_job)

    y_te_cat = np.concatenate([fold_data[fi]["y_te"] for fi in range(run_count)])
    s_te_cat = np.concatenate([fold_data[fi]["s_te"] for fi in range(run_count)])
    zero_spread = max(zsp_map.values()) if zsp_map else 0.0
    out: dict[str, Any] = {"zero_all_max_spread": zero_spread, "arms": {}}
    for aname in arm_names:
        fold_lgs = [
            np.mean([te_lg_map[(aname, si, fi)] for si in range(len(seeds))], axis=0)
            for fi in range(run_count)
        ]
        lg_cat = np.concatenate(fold_lgs, axis=0)
        out["arms"][aname] = _eval_4w_2w_metrics(lg_cat, y_te_cat, s_te_cat, seed=seeds[0])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EXP-07 (V3.5) Controlled Model Upgrade Ablation")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--mh-oof", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--regime", type=str, choices=["loto", "loso", "both"], default="loso")
    p.add_argument("--loso-group-size", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--v3-epochs", type=int, default=35)
    p.add_argument("--eeg-epochs", type=int, default=8)
    p.add_argument("--fast-gate", action="store_true", help="Run Fold 0 only with 1 seed (~3-4 min)")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_5_ablation")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    with np.load(str(args.b2_npz), allow_pickle=True) as zb:
        eeg_win = np.asarray(zb["eeg"], dtype=np.float32)
        aud_raw = np.asarray(zb["audio" if "audio" in zb.files else "aud"], dtype=np.float32)
        aud_win = np.ascontiguousarray(np.transpose(aud_raw, (0, 2, 1, 3)))
    with np.load(str(args.mh_oof)) as zm:
        ea_np = {128: zm["ea_128"].astype(np.float32), 320: zm["ea_320"].astype(np.float32), 640: zm["ea_640"].astype(np.float32)}
    with np.load(str(args.oof_npz), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(args.imu_npz)) as zi:
        imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
        imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
    with np.load(str(args.gaze_npz)) as zg:
        seq_c = zg["seq_causal"].astype(np.float32)

    win_feats_v3 = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, hop_samples=32, validate_linear_acc=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.fast_gate:
        seeds = seeds[:1]

    regimes = ["loto", "loso"] if args.regime == "both" else [args.regime]
    report: dict[str, Any] = {"seeds": seeds, "fast_gate": bool(args.fast_gate), "regimes": {}}
    for rname in regimes:
        splits = s99._build_loto_splits(manifest) if rname == "loto" else s99._build_loso_splits(subjects, args.loso_group_size)
        if args.fast_gate:
            s80._log(f"[{rname.upper()}] --fast-gate active: running Fold 0/{len(splits)} (1 seed)...")
        res = run_v3_5_regime(
            regime_name=rname, splits=splits, eeg_win=eeg_win, aud_win=aud_win, ea640_win=ea_np[640],
            win_feats_v3=win_feats_v3, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            seeds=seeds, devices=devices, streams_per_gpu=2,
            v3_epochs=(20 if args.fast_gate else args.v3_epochs),
            eeg_epochs=(5 if args.fast_gate else args.eeg_epochs),
            max_folds=(1 if args.fast_gate else None),
        )
        report["regimes"][rname] = res
        print(f"\n=== EXP-07 (V3.5) MODEL ABLATION [{rname.upper()}] (zero_all={res['zero_all_max_spread']:.2e}) ===")
        for aname, av in res["arms"].items():
            print(
                f"  {aname:20s} | Hop 4w={av['hop_4w']:.4f} 2w={av['hop_2w']:.4f} "
                f"| 30s 4w={av['acc_30s_4w']:.4f}[{av['ci95_lo']:.2f},{av['ci95_hi']:.2f}] 2w={av['acc_30s_2w']:.4f}"
            )
        (args.out_dir / "v3_5_ablation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    s80._log(f"Saved V3.5 report to {args.out_dir / 'v3_5_ablation_summary.json'} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
