"""Track 1: Comparative EEG Channel-Count Experiment on Raw DTU (6 / 8 / 14 / 16 ch).

Strictly causal, subject-independent (6-fold Grouped LOSO across all 18 DTU subjects)
comparison of four nested EEG montages on raw DTU 2-speaker AAD (`512 -> 64 Hz` causal DSP,
64-channel fixed full-scalp CAR before channel selection, zero TorchEEG zero-phase filtering,
zero fabricated channels, Dual-T4 VRAM-resident fast training + negative controls).

Usage:
  python -u scripts/114_kaggle_dtu_channel_count_study.py --smoke-only
  python -u scripts/114_kaggle_dtu_channel_count_study.py --n-folds 6 --epochs 20
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dtu_loader import (
    DTU_MONTAGES,
    DTU_SCALP_64_NAMES,
    discover_dtu_paths,
    discover_dtu_subject_files,
    extract_causal_gammatone_8band_64hz,
    index_dtu_audio_files,
    inspect_dtu_dataset,
    load_dtu_audio_mapping,
    precompute_dtu_audio_bank,
    process_dtu_subject_causal_64hz,
)
from src.deployment.causal_dsp import StatefulCausalEEGPreprocessor
from src.models.ref_c_aad import RefCAADModel, SegmentedCouplingHead

DTU_16_INDEX: dict[str, int] = {ch: i for i, ch in enumerate(DTU_MONTAGES["DTU_16"])}
MONTAGE_INDICES: dict[str, list[int]] = {
    name: [DTU_16_INDEX[ch] for ch in chs] for name, chs in DTU_MONTAGES.items()
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [DTU-CH] {msg}", flush=True)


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


def build_causal_refc_model(n_eeg_ch: int) -> RefCAADModel:
    """Strictly prefix-causal (`direction='past'`, `step_layer`) H1b-equivalent RefCAADModel."""
    return RefCAADModel(
        n_eeg_ch=int(n_eeg_ch),
        D_eeg=16,
        D_common=16,
        layers=5,
        direction="past",
        dropout=0.1,
        adversary=False,
        n_classes=2,
        norm_mode="step_layer",
        eeg_backbone="ref_c",
        n_segments=5,
        use_onset_audio=False,
        use_multilag=False,
        use_bilateral=True,
        audio_n_bands=8,
    )


def _fast_pure_coupling_forward(model: RefCAADModel, eeg_btc: torch.Tensor, aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Vectorized VRAM fast-path matching `model.forward_candidate_coupling` on `(B, K, M, T)` audio."""
    brain_enc = model.encode({"eeg": eeg_btc})["eeg"]  # (B, T_crop, D)
    bsz, n_cand, n_m, n_t = aud_bkmt.shape
    z = model.audio_encoder(aud_bkmt.reshape(bsz * n_cand * n_m, n_t, 1))
    a_stack = z.view(bsz, n_cand, n_m, z.shape[1], z.shape[2])

    assert model.band_logits is not None
    band_w = F.softmax(model.band_logits, dim=0)
    assert isinstance(model.head, SegmentedCouplingHead)
    b_segs = torch.tensor_split(brain_enc, model.head.n_segments, dim=1)
    a_segs = torch.tensor_split(a_stack, model.head.n_segments, dim=3)
    corrs = [model.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
    c_all = torch.cat(corrs, dim=-1)
    band_s = model.head.seg_w(c_all).squeeze(-1) * model.head.log_tau.exp()
    s_stack = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
    return s_stack - s_stack.mean(dim=1, keepdim=True)


def run_smoke_gate(search_root: Path) -> dict[str, Any]:
    """Fast pre-flight gate: referencing parity, FP32 repeatability, causal invariance, tie abstention, & real S1 trial."""
    t0 = time.perf_counter()
    _log("Running Stage 0 pre-flight smoke gate ...")

    # 1. Montage-independent 64-ch fixed CAR parity (DTU_6 direct == DTU_6 sliced from DTU_16)
    rng = np.random.default_rng(123)
    raw_ch = list(DTU_SCALP_64_NAMES) + ["EXG1", "EXG2", "Status"]
    raw_eeg = (20.0 * rng.standard_normal((1536, len(raw_ch)))).astype(np.float64)

    p6 = StatefulCausalEEGPreprocessor(
        raw_ch, selected_channels=DTU_MONTAGES["DTU_6"], fs_in=512, notch_hz=50.0,
        ref_mode="fixed_full_scalp_car", ref_channels=DTU_SCALP_64_NAMES,
    )
    p16 = StatefulCausalEEGPreprocessor(
        raw_ch, selected_channels=DTU_MONTAGES["DTU_16"], fs_in=512, notch_hz=50.0,
        ref_mode="fixed_full_scalp_car", ref_channels=DTU_SCALP_64_NAMES,
    )
    y6 = p6.process_chunk(raw_eeg)
    y16 = p16.process_chunk(raw_eeg)
    max_ref_diff = float(np.max(np.abs(y6 - y16[:, MONTAGE_INDICES["DTU_6"]])))
    assert max_ref_diff < 1e-6, f"Referencing parity failed: max_diff={max_ref_diff}"

    # 2. Fast forward parity + FP32 repeatability + tie abstention + causal prefix invariance across all 4 montages
    for name, chs in DTU_MONTAGES.items():
        m = build_causal_refc_model(len(chs)).eval()
        e1 = torch.randn(2, 640, len(chs), dtype=torch.float32)
        a0 = torch.randn(2, 640, 8, dtype=torch.float32)
        a1 = torch.randn(2, 640, 8, dtype=torch.float32)
        aud_bkmt = torch.stack([a0, a1], dim=1).permute(0, 1, 3, 2).contiguous()
        with torch.no_grad():
            o_ref = m.forward_candidate_coupling(e1, [a0, a1])
            o_fast = _fast_pure_coupling_forward(m, e1, aud_bkmt)
            assert float((o_ref - o_fast).abs().max().item()) < 1e-5, f"{name} fast forward mismatch"

            o_rep = _fast_pure_coupling_forward(m, e1.clone(), aud_bkmt.clone())
            assert float((o_fast - o_rep).abs().max().item()) == 0.0, f"{name} FP32 repeatability failed"

            ez = torch.zeros_like(e1)
            aud_sym = torch.stack([a0, a0.clone()], dim=1).permute(0, 1, 3, 2).contiguous()
            oz_sym = _fast_pure_coupling_forward(m, ez, aud_sym)
            pz_sym = torch.softmax(oz_sym, dim=-1)
            assert float((pz_sym[:, 0] - pz_sym[:, 1]).abs().max().item()) < 1e-6, f"{name} symmetric tie failed: {pz_sym}"

            oz = _fast_pure_coupling_forward(m, ez, aud_bkmt)
            pz = torch.softmax(oz, dim=-1)
            assert float((pz[:, 0] - pz[:, 1]).abs().max().item()) < 0.15, f"{name} zero-EEG near-chance check failed: {pz}"

            e_mut = e1.clone()
            e_mut[:, 320:, :] += 50.0
            a0_mut = a0.clone()
            a0_mut[:, 320:, :] += 50.0
            enc1 = m.encode_uncropped({"eeg": e1})
            enc2 = m.encode_uncropped({"eeg": e_mut})
            aenc1 = m.audio_encoder.forward_uncropped(a0[:, :, :1])
            aenc2 = m.audio_encoder.forward_uncropped(a0_mut[:, :, :1])
            assert float((enc1["eeg"][:, :320] - enc2["eeg"][:, :320]).abs().max().item()) < 1e-5
            assert float((aenc1[:, :320] - aenc2[:, :320]).abs().max().item()) < 1e-5

    # 3. Real DTU S1.mat inspection + 1-trial end-to-end extraction & training smoke test
    dtu_paths = discover_dtu_paths(search_root)
    schema = None
    if dtu_paths["eeg_dir"] is not None and dtu_paths["audio_dir"] is not None:
        schema = inspect_dtu_dataset(dtu_paths["eeg_dir"], dtu_paths["audio_dir"])
        _log(
            f"DTU schema: subjects={schema['n_subject_files']} wavs={schema['n_audio_files']} "
            f"sample={schema['sample_file']} fs={schema['fs_eeg']}Hz n_ch={schema['n_channels']} "
            f"competing_trials={schema['n_competing_trials']} matched_s1={schema['matched_audio_trials_s1']} "
            f"ref={schema['ref_mode']}({schema['n_ref_channels']}ch) missing={schema['missing_by_cfg']}"
        )
        for cfg_name, miss in schema["missing_by_cfg"].items():
            if miss:
                raise RuntimeError(f"DTU missing required channels for {cfg_name}: {miss}")
        if schema["n_competing_trials"] < 50 or schema["matched_audio_trials_s1"] < 50:
            raise RuntimeError(f"Unexpectedly few matched competing trials in S1: {schema}")

        # Verify actual Trial 0 extraction on S1.mat
        s1_file = discover_dtu_subject_files(dtu_paths["eeg_dir"])[0]
        mapping = load_dtu_audio_mapping()
        aud_idx = index_dtu_audio_files(dtu_paths["audio_dir"])
        t0_info = mapping["S1"]["trial_0"]
        fa0 = str(t0_info["wavA"]["filename"]).lower()
        fb0 = str(t0_info["wavB"]["filename"]).lower()
        mini_bank = {
            fa0: extract_causal_gammatone_8band_64hz(aud_idx[fa0]),
            fb0: extract_causal_gammatone_8band_64hz(aud_idx[fb0]),
        }
        s1_tr = process_dtu_subject_causal_64hz(s1_file, mini_bank, mapping, max_trials=1)
        assert len(s1_tr) == 1 and s1_tr[0]["eeg_64"].shape[1] == 16 and s1_tr[0]["n_samples_64"] >= 2500
        _log(f"Real S1 Trial 0 extracted cleanly: eeg_64={s1_tr[0]['eeg_64'].shape} target={s1_tr[0]['target_idx']}")
    else:
        _log(f"No DTU dataset under {search_root}; synthetic smoke checks passed.")

    elapsed = time.perf_counter() - t0
    _log(f"Stage 0 smoke gate PASSED in {elapsed:.2f}s (max_ref_diff={max_ref_diff:.2e})")
    return {"passed": True, "elapsed_sec": round(elapsed, 3), "max_ref_diff": max_ref_diff, "schema": schema}


def build_or_load_dtu_compact_cache(
    eeg_dir: Path | None,
    audio_dir: Path | None,
    cache_dir: Path,
    search_root: Path = Path("/kaggle/input"),
    max_subjects: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Build or load compact causal 64 Hz DTU cache (checks both cache_dir and /kaggle/input)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    aud_npz = cache_dir / "dtu_audio_bank_64hz_8band.npz"
    eeg_npz = cache_dir / "dtu_trials_64hz_16ch.npz"

    if not aud_npz.exists() and search_root.exists():
        found_a = next(search_root.rglob("dtu_audio_bank_64hz_8band.npz"), None)
        if found_a is not None:
            aud_npz = found_a
    if not eeg_npz.exists() and search_root.exists():
        found_e = next(search_root.rglob("dtu_trials_64hz_16ch.npz"), None)
        if found_e is not None:
            eeg_npz = found_e

    subj_files = discover_dtu_subject_files(eeg_dir) if (eeg_dir is not None and not (aud_npz.exists() and eeg_npz.exists())) else []
    if max_subjects is not None and subj_files:
        subj_files = subj_files[: int(max_subjects)]
    mapping = load_dtu_audio_mapping()

    if aud_npz.exists():
        _log(f"Loading cached causal DTU audio bank: {aud_npz}")
        z_a = np.load(aud_npz, allow_pickle=False)
        audio_bank = {k: z_a[k] for k in z_a.files}
    else:
        if eeg_dir is None or audio_dir is None:
            raise FileNotFoundError("Need raw DTU EEG/Audio directories when cache is missing.")
        t_a = time.perf_counter()
        _log(f"Precomputing causal 64 Hz 8-band Gammatone audio bank across unique WAVs ...")
        audio_bank = precompute_dtu_audio_bank(subj_files, audio_dir, mapping, max_workers=4)
        np.savez_compressed(aud_npz, **audio_bank)
        _log(f"Saved causal audio bank ({len(audio_bank)} unique WAVs) in {time.perf_counter() - t_a:.1f}s")

    if eeg_npz.exists():
        _log(f"Loading cached causal DTU 16-ch EEG trials: {eeg_npz}")
        z_e = np.load(eeg_npz, allow_pickle=True)
        meta = json.loads(str(z_e["meta_json"]))
        if max_subjects is not None:
            subjs_keep = sorted({m["subject_id"] for m in meta})[: int(max_subjects)]
            meta = [m for m in meta if m["subject_id"] in set(subjs_keep)]
        trials = []
        for m in meta:
            trials.append({
                "subject_id": m["subject_id"],
                "trial_id": m["trial_id"],
                "eeg_64": z_e[m["trial_id"]],
                "slot0_key": m["slot0_key"],
                "slot1_key": m["slot1_key"],
                "n_samples_64": int(m["n_samples_64"]),
                "target_idx": int(m["target_idx"]),
            })
        return trials, audio_bank

    t0 = time.perf_counter()
    _log(f"Building causal 64 Hz 16-ch EEG cache across {len(subj_files)} DTU subjects ...")
    trials_all: list[dict[str, Any]] = []
    for idx_s, fp in enumerate(subj_files, start=1):
        ts = time.perf_counter()
        sub_trials = process_dtu_subject_causal_64hz(fp, audio_bank, mapping)
        trials_all.extend(sub_trials)
        _log(
            f"  [{idx_s:02d}/{len(subj_files):02d}] {fp.stem.upper()}: "
            f"{len(sub_trials)} trials in {time.perf_counter() - ts:.1f}s"
        )

    save_arrays = {t["trial_id"]: t["eeg_64"] for t in trials_all}
    meta_list = [
        {
            "subject_id": t["subject_id"],
            "trial_id": t["trial_id"],
            "slot0_key": t["slot0_key"],
            "slot1_key": t["slot1_key"],
            "n_samples_64": t["n_samples_64"],
            "target_idx": t["target_idx"],
        }
        for t in trials_all
    ]
    np.savez_compressed(eeg_npz, meta_json=np.array(json.dumps(meta_list)), **save_arrays)
    _log(f"Saved {len(trials_all)} causal DTU trials in {time.perf_counter() - t0:.1f}s -> {eeg_npz}")
    return trials_all, audio_bank


def build_window_dataset(
    trials: Sequence[dict[str, Any]],
    audio_bank: dict[str, np.ndarray],
    win_samples: int = 640,
    hop_samples: int = 64,
) -> dict[str, np.ndarray]:
    """Slice trailing causal `(N, W, 16)` EEG and `(N, 2, 8, W)` Audio across all trials."""
    e_list, a_list, y_list, tid_list, sid_list = [], [], [], [], []
    for t_i, tr in enumerate(trials):
        e = tr["eeg_64"]
        a0 = audio_bank[tr["slot0_key"]]
        a1 = audio_bank[tr["slot1_key"]]
        n_len = int(tr["n_samples_64"])
        y = int(tr["target_idx"])
        sid = str(tr["subject_id"])
        for end in range(win_samples, n_len + 1, hop_samples):
            st = end - win_samples
            e_list.append(e[st:end])
            # Pre-transpose audio to (2, 8, W) for _fast_pure_coupling_forward
            a_pair = np.stack([a0[st:end].T, a1[st:end].T], axis=0)
            a_list.append(a_pair)
            y_list.append(y)
            tid_list.append(t_i)
            sid_list.append(sid)
    return {
        "eeg_16": np.stack(e_list, axis=0).astype(np.float32),
        "aud_bkmt": np.stack(a_list, axis=0).astype(np.float32),
        "y": np.array(y_list, dtype=np.int64),
        "trial_idx": np.array(tid_list, dtype=np.int64),
        "subject_id": np.array(sid_list, dtype=object),
    }


def _train_eval_fold_gpu(
    *,
    montage_name: str,
    fold_id: int,
    tr_widx: np.ndarray,
    va_widx: np.ndarray,
    te_widx: np.ndarray,
    win_data_10s: dict[str, np.ndarray],
    trials: Sequence[dict[str, Any]],
    audio_bank: dict[str, np.ndarray],
    test_trial_indices: list[int],
    device: str,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    seed: int,
    ckpt_dir: Path,
    tie_eps: float = 1e-4,
) -> dict[str, Any]:
    res_json = ckpt_dir / montage_name / f"fold_{fold_id:02d}_result.json"
    if res_json.exists():
        return json.loads(res_json.read_text(encoding="utf-8"))

    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    ch_idx = MONTAGE_INDICES[montage_name]
    fold_seed = int(seed + fold_id * 17 + len(ch_idx))

    if use_cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    stream = torch.cuda.Stream(device=dev) if use_cuda else None
    dev_ctx = torch.cuda.device(dev) if use_cuda else nullcontext()
    s_ctx = torch.cuda.stream(stream) if (use_cuda and stream is not None) else nullcontext()

    with dev_ctx, s_ctx:
        torch.manual_seed(fold_seed)
        gen = torch.Generator(device=dev)
        gen.manual_seed(fold_seed)

        model = build_causal_refc_model(len(ch_idx)).to(dev)
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=use_cuda)
        except Exception:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        e_tr = torch.from_numpy(win_data_10s["eeg_16"][tr_widx][:, :, ch_idx]).to(dev)
        a_tr = torch.from_numpy(win_data_10s["aud_bkmt"][tr_widx]).to(dev)
        y_tr = torch.from_numpy(win_data_10s["y"][tr_widx]).to(dev)

        e_va = torch.from_numpy(win_data_10s["eeg_16"][va_widx][:, :, ch_idx]).to(dev)
        a_va = torch.from_numpy(win_data_10s["aud_bkmt"][va_widx]).to(dev)
        y_va = torch.from_numpy(win_data_10s["y"][va_widx]).to(dev)

        e_te = torch.from_numpy(win_data_10s["eeg_16"][te_widx][:, :, ch_idx]).to(dev)
        a_te = torch.from_numpy(win_data_10s["aud_bkmt"][te_widx]).to(dev)
        y_te_np = win_data_10s["y"][te_widx]
        te_tids = win_data_10s["trial_idx"][te_widx]
        te_sids = win_data_10s["subject_id"][te_widx]

        best_va_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        n_tr = e_tr.shape[0]
        stale_epochs = 0

        for _ in range(int(epochs)):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=dev)
            for s0 in range(0, n_tr, batch_size):
                b = perm[s0 : s0 + batch_size]
                bsz = b.numel()
                eb = e_tr[b]
                ab = a_tr[b]
                yb = y_tr[b]

                # Random 2-slot permutation per window so slots 0 and 1 are 100% symmetric
                flip_mask = torch.randint(0, 2, (bsz,), generator=gen, device=dev, dtype=torch.bool)
                if flip_mask.any():
                    ab = ab.clone()
                    ab[flip_mask] = ab[flip_mask][:, [1, 0]]
                    yb = torch.where(flip_mask, 1 - yb, yb)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    lg = _fast_pure_coupling_forward(model, eb, ab)
                    loss = F.cross_entropy(lg.float(), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                va_lgs = [
                    _fast_pure_coupling_forward(model, e_va[s : s + 512], a_va[s : s + 512]).float()
                    for s in range(0, len(e_va), 512)
                ]
                vloss = float(F.cross_entropy(torch.cat(va_lgs, dim=0), y_va).item())
                if vloss < best_va_loss - 1e-4:
                    best_va_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if patience > 0 and stale_epochs >= int(patience):
                        break

        model.load_state_dict(best_state)
        model.eval()

        ckpt_path = ckpt_dir / montage_name / f"fold_{fold_id:02d}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": best_state, "montage": montage_name, "channels": DTU_MONTAGES[montage_name]},
            ckpt_path,
        )

        def _pred_probs(eb_all: torch.Tensor, ab_all: torch.Tensor) -> tuple[np.ndarray, float]:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t_p0 = time.perf_counter()
            outs = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for s in range(0, len(eb_all), 512):
                    lg = _fast_pure_coupling_forward(model, eb_all[s : s + 512], ab_all[s : s + 512]).float()
                    outs.append(torch.softmax(lg, dim=-1).cpu().numpy())
            if use_cuda:
                torch.cuda.synchronize(dev)
            ms_hop = ((time.perf_counter() - t_p0) * 1000.0) / max(1, len(eb_all))
            return np.concatenate(outs, axis=0), ms_hop

        probs_10s, ms_hop_gpu = _pred_probs(e_te, a_te)
        margins = np.abs(probs_10s[:, 0] - probs_10s[:, 1])
        abstain = margins <= tie_eps
        preds = np.where(abstain, -1, np.argmax(probs_10s, axis=1))
        hop_acc_10s = float(np.mean(preds == y_te_np))
        acc_c0 = float(np.mean(preds[y_te_np == 0] == 0)) if np.any(y_te_np == 0) else 0.0
        acc_c1 = float(np.mean(preds[y_te_np == 1] == 1)) if np.any(y_te_np == 1) else 0.0
        bal_acc_10s = 0.5 * (acc_c0 + acc_c1)

        # Trial-level accuracy & per-subject hop accuracy
        trial_accs = []
        for ti in test_trial_indices:
            m = te_tids == ti
            if not np.any(m):
                continue
            mp = np.mean(probs_10s[m], axis=0)
            pt = -1 if abs(float(mp[0] - mp[1])) <= tie_eps else int(np.argmax(mp))
            trial_accs.append(float(pt == int(trials[ti]["target_idx"])))

        subj_accs: dict[str, float] = {}
        for sid in sorted(set(te_sids.tolist())):
            ms = te_sids == sid
            subj_accs[str(sid)] = float(np.mean(preds[ms] == y_te_np[ms]))

        # Secondary 7s (448) and 5s (320) causal window evaluation on held-out test trials
        win_accs_short: dict[str, float] = {}
        for w_sec, w_samp in (("7s", 448), ("5s", 320)):
            sub_trials = [trials[ti] for ti in test_trial_indices]
            wd_s = build_window_dataset(sub_trials, audio_bank, win_samples=w_samp, hop_samples=32)
            es = torch.from_numpy(wd_s["eeg_16"][:, :, ch_idx]).to(dev)
            as_ = torch.from_numpy(wd_s["aud_bkmt"]).to(dev)
            ps, _ = _pred_probs(es, as_)
            prs = np.where(np.abs(ps[:, 0] - ps[:, 1]) <= tie_eps, -1, np.argmax(ps, axis=1))
            win_accs_short[w_sec] = float(np.mean(prs == wd_s["y"]))
            del es, as_, wd_s

        # Negative controls & slot-swap equivariance
        p_zero, _ = _pred_probs(torch.zeros_like(e_te), a_te)
        pr_zero = np.where(np.abs(p_zero[:, 0] - p_zero[:, 1]) <= tie_eps, -1, np.argmax(p_zero, axis=1))
        ctrl_zero_acc = float(np.mean(pr_zero == y_te_np))
        ctrl_zero_abstain = float(np.mean(pr_zero == -1))

        rng_c = np.random.default_rng(fold_seed + 999)
        t_perm = torch.from_numpy(rng_c.permutation(e_te.shape[1])).to(dev)
        p_shuf, _ = _pred_probs(e_te[:, t_perm, :], a_te)
        ctrl_shuf_acc = float(np.mean(np.argmax(p_shuf, axis=1) == y_te_np))

        b_perm = torch.from_numpy(rng_c.permutation(e_te.shape[0])).to(dev)
        p_mis, _ = _pred_probs(e_te[b_perm], a_te)
        ctrl_mis_acc = float(np.mean(np.argmax(p_mis, axis=1) == y_te_np))

        p_swap, _ = _pred_probs(e_te, a_te[:, [1, 0]])
        ctrl_swap_acc = float(np.mean(np.argmax(p_swap, axis=1) == (1 - y_te_np)))

        del e_tr, a_tr, e_va, a_va, e_te, a_te
        if use_cuda:
            torch.cuda.empty_cache()

    # CPU single-hop inference latency check (1 window on CPU)
    m_cpu = build_causal_refc_model(len(ch_idx)).eval()
    m_cpu.load_state_dict(best_state)
    e_1 = torch.randn(1, 640, len(ch_idx))
    a_1 = torch.randn(1, 2, 8, 640)
    with torch.no_grad():
        _ = _fast_pure_coupling_forward(m_cpu, e_1, a_1)
        t_c0 = time.perf_counter()
        for _ in range(10):
            _ = _fast_pure_coupling_forward(m_cpu, e_1, a_1)
        ms_hop_cpu = ((time.perf_counter() - t_c0) * 1000.0) / 10.0

    res_dict = {
        "montage": montage_name,
        "n_ch": len(ch_idx),
        "n_params": int(sum(p.numel() for p in m_cpu.parameters())),
        "fold": fold_id,
        "hop_acc_10s": hop_acc_10s,
        "bal_acc_10s": bal_acc_10s,
        "hop_acc_7s": win_accs_short["7s"],
        "hop_acc_5s": win_accs_short["5s"],
        "trial_acc": float(np.mean(trial_accs)),
        "abstain_rate": float(np.mean(abstain)),
        "subj_hop_accs": subj_accs,
        "ms_per_hop_gpu": float(ms_hop_gpu),
        "ms_per_hop_cpu": float(ms_hop_cpu),
        "ctrl_zero_eeg_acc": ctrl_zero_acc,
        "ctrl_zero_eeg_abstain": ctrl_zero_abstain,
        "ctrl_time_shuffle": ctrl_shuf_acc,
        "ctrl_audio_mismatch": ctrl_mis_acc,
        "ctrl_slot_swap_equiv": ctrl_swap_acc,
    }
    res_json.parent.mkdir(parents=True, exist_ok=True)
    res_json.write_text(json.dumps(res_dict, indent=2), encoding="utf-8")
    return res_dict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/dtu_channel_study"))
    ap.add_argument("--n-folds", type=int, default=3, help="3-fold Grouped LOSO across all 18 subjects (6 subjects/fold)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--hop-samples-train", type=int, default=128, help="2.0s stride for fast training; 0.5s hop used at test")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    smoke = run_smoke_gate(args.search_root)
    if args.smoke_only:
        return 0

    paths = discover_dtu_paths(args.search_root)
    trials, audio_bank = build_or_load_dtu_compact_cache(
        paths["eeg_dir"], paths["audio_dir"],
        args.out_dir / "cache",
        search_root=args.search_root,
        max_subjects=args.max_subjects,
    )

    _log("Building 10s causal window dataset (0.5s hop = 32 samples @ 64 Hz) ...")
    win_data_10s = build_window_dataset(trials, audio_bank, win_samples=640, hop_samples=32)
    _log(f"Total 10s causal windows across {len(trials)} trials: {len(win_data_10s['y'])}")

    subjects = sorted({str(t["subject_id"]) for t in trials})
    n_folds = min(int(args.n_folds), len(subjects))
    subj_groups = [subjects[i::n_folds] for i in range(n_folds)]
    devices = _available_devices()
    _log(f"Dispatching {n_folds}-fold Grouped LOSO across {len(subjects)} DTU subjects on {devices} ...")

    win_sids = win_data_10s["subject_id"]
    all_widx = np.arange(len(win_sids), dtype=np.int64)
    train_stride = max(1, int(args.hop_samples_train) // 32)

    jobs = []
    for f_idx in range(n_folds):
        te_s = set(subj_groups[f_idx])
        rem_sorted = sorted(set(subjects) - te_s)
        n_va = max(2, len(rem_sorted) // 5)
        va_s = set(rem_sorted[(f_idx * n_va) % len(rem_sorted) : (f_idx * n_va) % len(rem_sorted) + n_va])
        if len(va_s) < n_va:
            va_s |= set(rem_sorted[: n_va - len(va_s)])
        tr_s = set(rem_sorted) - va_s
        assert not (tr_s & te_s) and not (va_s & te_s) and not (tr_s & va_s), "Subject leakage!"

        tr_w = all_widx[np.isin(win_sids, list(tr_s))][::train_stride]
        va_w = all_widx[np.isin(win_sids, list(va_s))][::train_stride]
        te_w = all_widx[np.isin(win_sids, list(te_s))]
        te_tids = [i for i, t in enumerate(trials) if str(t["subject_id"]) in te_s]
        for m_name in ("DTU_6", "DTU_8", "DTU_14", "DTU_16"):
            jobs.append((m_name, f_idx, tr_w, va_w, te_w, te_tids))

    results: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {}
        for j_idx, (m_name, f_idx, tr_w, va_w, te_w, te_tids) in enumerate(jobs):
            dev = devices[j_idx % len(devices)]
            fut = ex.submit(
                _train_eval_fold_gpu,
                montage_name=m_name,
                fold_id=f_idx,
                tr_widx=tr_w,
                va_widx=va_w,
                te_widx=te_w,
                win_data_10s=win_data_10s,
                trials=trials,
                audio_bank=audio_bank,
                test_trial_indices=te_tids,
                device=dev,
                epochs=args.epochs,
                patience=args.patience,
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
                f"  {res['montage']:6s} fold {res['fold']:02d} | "
                f"10s={res['hop_acc_10s']:.3f} 7s={res['hop_acc_7s']:.3f} 5s={res['hop_acc_5s']:.3f} "
                f"trial={res['trial_acc']:.3f} | zero_abstain={res['ctrl_zero_eeg_abstain']:.2f} "
                f"shuf={res['ctrl_time_shuffle']:.3f} mis={res['ctrl_audio_mismatch']:.3f} "
                f"swap={res['ctrl_slot_swap_equiv']:.3f}"
            )

    _log(f"Completed all {len(jobs)} montage-fold runs in {time.perf_counter() - t_train0:.1f}s")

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
        summary_rows.append({
            "montage": m_name,
            "n_ch": sub[0]["n_ch"],
            "n_params": sub[0]["n_params"],
            "hop_acc_10s": round(mean_h, 4),
            "hop_ci95_10s": [round(lo_h, 4), round(hi_h, 4)],
            "delta_vs_6ch": round(d_mean, 4),
            "delta_ci95": [round(d_lo, 4), round(d_hi, 4)],
            "bal_acc_10s": round(float(np.mean([r["bal_acc_10s"] for r in sub])), 4),
            "hop_acc_7s": round(float(np.mean([r["hop_acc_7s"] for r in sub])), 4),
            "hop_acc_5s": round(float(np.mean([r["hop_acc_5s"] for r in sub])), 4),
            "trial_acc_50s": round(float(np.mean([r["trial_acc"] for r in sub])), 4),
            "abstain_rate": round(float(np.mean([r["abstain_rate"] for r in sub])), 4),
            "ms_per_hop_cpu": round(float(np.mean([r["ms_per_hop_cpu"] for r in sub])), 3),
            "ms_per_hop_gpu": round(float(np.mean([r["ms_per_hop_gpu"] for r in sub])), 3),
            "ctrl_zero_eeg_acc": round(float(np.mean([r["ctrl_zero_eeg_acc"] for r in sub])), 4),
            "ctrl_zero_eeg_abstain": round(float(np.mean([r["ctrl_zero_eeg_abstain"] for r in sub])), 4),
            "ctrl_time_shuffle": round(float(np.mean([r["ctrl_time_shuffle"] for r in sub])), 4),
            "ctrl_audio_mismatch": round(float(np.mean([r["ctrl_audio_mismatch"] for r in sub])), 4),
            "ctrl_slot_swap_equiv": round(float(np.mean([r["ctrl_slot_swap_equiv"] for r in sub])), 4),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "smoke": smoke,
        "summary": summary_rows,
        "per_subject_10s": subj_scores_by_m,
        "folds": results,
    }
    (args.out_dir / "dtu_channel_study_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    with (args.out_dir / "dtu_channel_study_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    _log(f"=== DTU CHANNEL-COUNT BENCHMARK SUMMARY ({len(subjects)} Subjects, {n_folds}-Fold Grouped LOSO, Strictly Causal) ===")
    for row in summary_rows:
        _log(
            f"  {row['montage']:6s} ({row['n_ch']:2d}ch, {row['n_params']:5d}p, {row['ms_per_hop_cpu']:.2f}ms CPU) | "
            f"10s={row['hop_acc_10s']:.3f} {row['hop_ci95_10s']} (d={row['delta_vs_6ch']:+.3f} {row['delta_ci95']}) | "
            f"7s={row['hop_acc_7s']:.3f} 5s={row['hop_acc_5s']:.3f} trial={row['trial_acc_50s']:.3f} | "
            f"zero_abs={row['ctrl_zero_eeg_abstain']:.2f} shuf={row['ctrl_time_shuffle']:.3f} mis={row['ctrl_audio_mismatch']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
