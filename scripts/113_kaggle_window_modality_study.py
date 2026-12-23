#!/usr/bin/env python
"""Kaggle Dual-T4 Window-Size & Modality-Schedule Study (0.5-3s IMU+Gaze -> 5-10s EEG).

Reuses `scripts/83_window_latency_study.py` (SepFormer+DOA caching & replay),
`scripts/112_kaggle_m1_2spk_baseline.py` (Kaggle discovery + SpeechBrain compat),
and `scripts/78_two_speaker_lr_benchmark.py` (`[-45, +45]` 2-speaker protocol).

Compares 13 causal streaming configurations on the exact same cached separated streams:
  1. Fixed windows (all modalities): 0.5s, 1s, 2s, 3s, 5s, 7s, 10s
  2. EEG-only ablation at 5s, 7s, 10s (gaze & IMU zeroed)
  3. Progressive horizon schedules:
       - sched_3s_gi_to_5s_eeg      : 0.5-3s IMU+Gaze -> 5s EEG-dominant (GI=0.3x)
       - sched_3s_gi_to_10s_eeg     : 0.5-3s IMU+Gaze -> 10s EEG-dominant (GI=0.3x)
       - sched_3s_gi_to_10s_eeg_pure: 0.5-3s IMU+Gaze -> >=5s pure EEG (GI=0.0x)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass
from datetime import datetime
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import shutil
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer
from src.deployment.causal_dsp import StatefulCausalGammatonePreprocessor
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s83 = importlib.import_module("scripts.83_window_latency_study")
s112 = importlib.import_module("scripts.112_kaggle_m1_2spk_baseline")


@dataclass(frozen=True)
class StudyConfig:
    name: str
    window_sec: float
    fast_lock_min_sec: float | None = None
    eeg_ramp_start_sec: float = 2.0
    eeg_ramp_full_sec: float | None = None
    post_eeg_gi_scale: float = 1.0
    eeg_only: bool = False


DEFAULT_STUDY_CONFIGS: tuple[StudyConfig, ...] = (
    # Fixed windows (all modalities)
    StudyConfig("fixed_0.5s", 0.5),
    StudyConfig("fixed_1s", 1.0),
    StudyConfig("fixed_2s", 2.0),
    StudyConfig("fixed_3s", 3.0),
    StudyConfig("fixed_5s", 5.0),
    StudyConfig("fixed_7s", 7.0),
    StudyConfig("fixed_10s", 10.0),
    # EEG-only baselines at 5s, 7s, 10s
    StudyConfig("eeg_only_5s", 5.0, eeg_only=True),
    StudyConfig("eeg_only_7s", 7.0, eeg_only=True),
    StudyConfig("eeg_only_10s", 10.0, eeg_only=True),
    # Progressive schedules: 0.5-3s IMU+Gaze -> 5-10s EEG-dominant
    StudyConfig(
        "sched_3s_gi_to_5s_eeg",
        window_sec=5.0,
        fast_lock_min_sec=0.5,
        eeg_ramp_start_sec=3.0,
        eeg_ramp_full_sec=5.0,
        post_eeg_gi_scale=0.3,
    ),
    StudyConfig(
        "sched_3s_gi_to_10s_eeg",
        window_sec=10.0,
        fast_lock_min_sec=0.5,
        eeg_ramp_start_sec=3.0,
        eeg_ramp_full_sec=5.0,
        post_eeg_gi_scale=0.3,
    ),
    StudyConfig(
        "sched_3s_gi_to_10s_eeg_pure",
        window_sec=10.0,
        fast_lock_min_sec=0.5,
        eeg_ramp_start_sec=3.0,
        eeg_ramp_full_sec=5.0,
        post_eeg_gi_scale=0.0,
    ),
)


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [WIN-STUDY] {msg}", flush=True)


def _replay_study_config(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    trial_data: dict[str, Any],
    cache: dict[str, Any],
    cfg_spec: StudyConfig,
    device: str,
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
) -> dict[str, Any]:
    ctrl_overrides = {
        "tau_sec": 0.9,
        "min_margin": 0.06,
        "min_norm_certainty": 0.015,
        "moderate_margin": 0.16,
        "high_margin": 0.32,
        "moderate_certainty": 0.06,
        "high_certainty": 0.18,
        "moderate_target_gain_db": 3.0,
        "moderate_competitor_gain_db": -9.0,
        "high_target_gain_db": 5.5,
        "high_competitor_gain_db": -16.0,
        "competitor_floor_db": -16.0,
    }
    rt_cfg = DynamicAADRuntimeConfig(
        k_max=4,
        hop_sec=hop_sec,
        filter_mode="hmm",
        controller_mode="A_conf",
        sample_rate_hz=16000,
        mix_reference_k=1.0,
        confirm_hits=1,
        ema_tau_sec=0.75,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=rt_cfg, melt=MELTCollector(run_id="win_study"), device="cpu")
    win_smp = max(32, int(round(float(cfg_spec.window_sec) * 64.0)))
    pipe = RawDynamicAADPipeline(
        ref_model=ref_model,
        runtime=runtime,
        window_samples_64hz=win_smp,
        fast_lock_min_sec=cfg_spec.fast_lock_min_sec,
        eeg_ramp_start_sec=cfg_spec.eeg_ramp_start_sec,
        eeg_ramp_full_sec=cfg_spec.eeg_ramp_full_sec,
        post_eeg_gi_scale=cfg_spec.post_eeg_gi_scale,
        device=device,
    )
    pipe.reset(session_id=f"ws_{cfg_spec.name}")
    pipe.warmup()
    mixer = StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=1.0))

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = (
        np.zeros_like(trial_data["gaze_valid"], dtype=bool)
        if cfg_spec.eeg_only
        else np.asarray(trial_data["gaze_valid"], dtype=bool)
    )
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = (
        np.zeros_like(trial_data["imu_acc"], dtype=np.float32)
        if cfg_spec.eeg_only
        else np.asarray(trial_data["imu_acc"], dtype=np.float32)
    )
    imu_gyro = (
        np.zeros_like(trial_data["imu_gyro"], dtype=np.float32)
        if cfg_spec.eeg_only
        else np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    )

    n_ticks = int(cache["n_ticks"])
    delay_ticks = int(cache["delay_ticks"])
    frame_eeg = int(cache["frame_eeg"])
    sep_frames = cache["sep_frames"]
    hop_dets = cache["hop_dets"]
    aud_64_map = cache.get("aud_64_chunks")

    g_cur = 0
    i_cur = 0
    eeg_fifo: deque[np.ndarray] = deque()
    enh_chunks: list[np.ndarray] = []
    cur_gains = {"sep_0": 1.0, "sep_1": 1.0}
    hop_timeline: list[dict[str, Any]] = []
    gain_trace: list[dict[str, Any]] = []
    aad_ms_list: list[float] = []

    for tk in range(n_ticks):
        t_ms = (tk + 1) * frame_ms
        sep_arr = sep_frames[tk]
        out_f = mixer.render({"sep_0": sep_arr[0], "sep_1": sep_arr[1]}, cur_gains)
        enh_chunks.append(out_f)

        e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
        eeg_fifo.append(eeg_500[e0:e1])
        if tk < delay_ticks:
            continue

        tk_phys = tk - delay_ticks
        t_phys_sec = (tk_phys + 1) * (frame_ms / 1000.0)
        if aud_64_map is not None:
            for k, out_k in enumerate(aud_64_map[tk]):
                if len(out_k) > 0:
                    pipe.aud_rings[k].append(out_k)
        else:
            sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
            sep_4[:2] = sep_arr
            pipe.push_audio_chunk(sep_4)
        pipe.push_eeg_chunk(eeg_fifo.popleft())

        g_next = int(np.searchsorted(gaze_t, t_phys_sec, side="right"))
        if g_next > g_cur:
            pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
            g_cur = g_next
        i_next = int(np.searchsorted(imu_t, t_phys_sec, side="right"))
        if i_next > i_cur:
            pipe.push_imu_samples(
                imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_phys_sec
            )
            i_cur = i_next
        else:
            pipe.imu_prep.advance_clock_to(t_phys_sec)

        if tk in hop_dets:
            step_dets, step_has_doa = hop_dets[tk]
            t_a0 = time.perf_counter()
            res = pipe.step_if_ready(
                t_ms=t_ms, detections=step_dets, has_doa=step_has_doa, deadline_budget_ms=hop_sec * 1000.0
            )
            if res.get("warmed_up"):
                aad_ms_list.append((time.perf_counter() - t_a0) * 1000.0)
                hop_timeline.append(res)
                tg = res.get("target_gains_lin") or {}
                cur_gains = {f"sep_{k}": float(tg.get(f"sep_{k}", 1.0)) for k in range(2)}
                gain_trace.append(
                    {
                        "t_sec": round(float(res["t_ms"]) / 1000.0, 2),
                        "top": int(np.argmax(np.asarray(res["probs"][:2]))),
                        "gains_db": {k: 20.0 * float(np.log10(max(v, 1e-6))) for k, v in cur_gains.items()},
                    }
                )

    runtime.end_session()
    act_tk = (
        min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))
        if hop_timeline
        else 0
    )
    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(cache["raw_frames"][act_tk:])
    tgt_act = np.concatenate(cache["tgt_frames"][act_tk:])
    sep_act = np.stack([np.concatenate([f[k] for f in sep_frames[act_tk:]]) for k in range(2)], axis=0)

    si_raw = s70._lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = s70._lag_aligned_si_sdr_db(enh_act, tgt_act)
    delay_smp = s70.estimate_output_delay_samples(enh_act, tgt_act)
    sep_sdrs = [s70._lag_aligned_si_sdr_db(sep_act[k], tgt_act) for k in range(2)]
    true_sep_idx = int(np.argmax(sep_sdrs))

    first_boost_ms = next((g["t_sec"] * 1000.0 for g in gain_trace if max(g["gains_db"].values()) > 0.1), None)
    active_start_ms = float(hop_timeline[0]["t_ms"]) if hop_timeline else 10000.0
    seg_gain_db, post_boost_gain_db = s71._compute_segmental_and_post_boost_gains(
        enh_act=enh_act,
        raw_act=raw_act,
        tgt_act=tgt_act,
        enh_delay_smp=delay_smp,
        first_boost_t_ms=first_boost_ms,
        active_start_t_ms=active_start_ms,
    )
    hop_correct = [int(g["top"] == true_sep_idx) for g in gain_trace]
    trial_maj = int(sum(hop_correct) > (len(hop_correct) / 2.0)) if hop_correct else 0
    return {
        "subject": int(trial_data.get("subject_num", -1)),
        "n_active_hops": len(hop_timeline),
        "hop_acc": float(np.mean(hop_correct)) if hop_correct else float("nan"),
        "trial_majority_correct": trial_maj,
        "first_boost_t_ms": first_boost_ms,
        "seg_1s_gain_db": float(seg_gain_db),
        "post_boost_gain_db": float(post_boost_gain_db),
        "global_gain_db": float(si_enh - si_raw),
        "aad_p50_ms": float(np.percentile(aad_ms_list, 50)) if aad_ms_list else 0.0,
        "aad_p99_ms": float(np.percentile(aad_ms_list, 99)) if aad_ms_list else 0.0,
        "curve_t_sec": [g["t_sec"] for g in gain_trace],
        "curve_correct": hop_correct,
        "curve_probs": [list(map(float, r["probs"][:2])) for r in hop_timeline],
    }


def _build_cheat_controls() -> list[dict[str, Any]]:
    """All Milestone 3 anti-cheating & ablation controls evaluated alongside the window sweep."""
    return [
        {"name": "ctrl_zero_eeg_10s", "cfg": StudyConfig("ctrl_zero_eeg_10s", 10.0), "kind": "zero_eeg", "desc": "EEG=0, Gaze+IMU kept (isolates Gaze+IMU ceiling at 10s)"},
        {"name": "ctrl_zero_eeg_no_gaze_10s", "cfg": StudyConfig("ctrl_zero_eeg_no_gaze_10s", 10.0), "kind": "zero_eeg_no_gaze", "desc": "EEG=0, Gaze dropped, IMU kept (isolates IMU-only shortcut)"},
        {"name": "ctrl_eeg_time_shuffle_10s", "cfg": StudyConfig("ctrl_eeg_time_shuffle_10s", 10.0, eeg_only=True), "kind": "shuffle_eeg", "desc": "EEG samples shuffled in time, EEG-only (must collapse to ~0.50)"},
        {"name": "ctrl_eeg_audio_mismatch_10s", "cfg": StudyConfig("ctrl_eeg_audio_mismatch_10s", 10.0, eeg_only=True), "kind": "mismatch_eeg", "desc": "EEG from donor trial (i+1), EEG-only (must collapse to ~0.50)"},
        {"name": "ctrl_zero_all_sensors_10s", "cfg": StudyConfig("ctrl_zero_all_sensors_10s", 10.0, eeg_only=True), "kind": "zero_eeg", "desc": "EEG=0, Gaze=0, IMU=0 (audio-only / side-bias floor, must be ~0.50)"},
        {"name": "ctrl_gaze_only_3s", "cfg": StudyConfig("ctrl_gaze_only_3s", 3.0), "kind": "gaze_only", "desc": "EEG=0, IMU=0, Gaze kept at 3s (short-horizon Gaze-only)"},
        {"name": "ctrl_imu_only_3s", "cfg": StudyConfig("ctrl_imu_only_3s", 3.0), "kind": "zero_eeg_no_gaze", "desc": "EEG=0, Gaze=0, IMU kept at 3s (short-horizon IMU-only)"},
        {"name": "ctrl_bad_ch_drop_10s", "cfg": StudyConfig("ctrl_bad_ch_drop_10s", 10.0, eeg_only=True), "kind": "drop_2ch", "desc": "2/6 EEG channels (T7, T8) zeroed, EEG-only (channel-drop resilience)"},
        {"name": "ctrl_swapped_lr_az_eeg_only_10s", "cfg": StudyConfig("ctrl_swapped_lr_az_eeg_only_10s", 10.0, eeg_only=True), "kind": "swap_az", "desc": "Swap mic azimuths [+45, -45], EEG-only (checks L/R mic bias)"},
        {"name": "ctrl_speaker_id_swap_10s", "cfg": StudyConfig("ctrl_speaker_id_swap_10s", 10.0), "kind": "swap_id", "desc": "Swap track rows [1,0], target_idx=1-y, az=[+45,-45] (slot invariance)"},
    ]


def _attach_gammatone_64hz_cache(cache: dict[str, Any]) -> dict[str, Any]:
    """Precompute exact 64 Hz causal Gammatone chunks once per SepFormer cache (bit-identical, 10x faster replay)."""
    aud_prep = StatefulCausalGammatonePreprocessor(n_streams=4)
    aud_prep.reset()
    delay_ticks = int(cache["delay_ticks"])
    aud_64: dict[int, list[np.ndarray]] = {}
    for tk, sep_arr in enumerate(cache["sep_frames"]):
        if tk < delay_ticks:
            continue
        sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
        sep_4[:2] = sep_arr
        aud_64[tk] = aud_prep.process_synchronized_chunk(sep_4, emit_64hz=True)
    cache["aud_64_chunks"] = aud_64
    return cache


_W_STATE: dict[str, Any] = {}


def _init_replay_worker(h1b_dir_s: str, sel_dir_s: str, folds_needed: list[int], devices: list[str]) -> None:
    torch.set_num_threads(1)
    ident = mp.current_process()._identity
    w_idx = (ident[0] - 1) if ident else 0
    dev_str = devices[w_idx % max(1, len(devices))]
    models: dict[int, tuple[Any, Any]] = {}
    for fi in folds_needed:
        rm, sm = s68._load_fold_models(fold=fi, h1b_ckpt_dir=Path(h1b_dir_s), selector_ckpt_dir=Path(sel_dir_s))
        models[fi] = (rm.to(dev_str).eval(), sm.eval())
    _W_STATE["device"] = dev_str
    _W_STATE["models"] = models


def _run_replay_worker(pkt_path_str: str) -> tuple[int, str, str, dict[str, Any], dict[str, Any], float]:
    t_w0 = time.perf_counter()
    with open(pkt_path_str, "rb") as pf:
        pkt = pickle.load(pf)
    i = int(pkt["idx"])
    tid = str(pkt["tid"])
    fi = int(pkt["fold"])
    dev_str = _W_STATE["device"]
    rm, sm = _W_STATE["models"][fi]

    td = pkt["td"]
    cache = pkt["cache"]
    configs = DEFAULT_STUDY_CONFIGS
    controls = _build_cheat_controls()
    donor_eeg = pkt.get("donor_eeg")
    seed = int(pkt["seed"])

    out_cfg: dict[str, dict[str, Any]] = {}
    for c in configs:
        out_cfg[c.name] = _strip_heavy(
            _replay_study_config(ref_model=rm, selector=sm, trial_data=td, cache=cache, cfg_spec=c, device=dev_str)
        )

    out_ctrl: dict[str, dict[str, Any]] = {}
    for ct in controls:
        kind = ct["kind"]
        if kind == "swap_az":
            if pkt.get("cache_swap_az") is None:
                continue
            use_cache = pkt["cache_swap_az"]
            ptd = td
        elif kind == "swap_id":
            if pkt.get("cache_swap_id") is None:
                continue
            use_cache = pkt["cache_swap_id"]
            ptd = pkt["td_swap_id"]
        else:
            use_cache = cache
            ptd = _apply_trial_perturbation(
                pkt["base_td"], kind=kind, idx=i, all_items=None, donor_eeg=donor_eeg, seed=seed
            )
        out_ctrl[ct["name"]] = _strip_heavy(
            _replay_study_config(ref_model=rm, selector=sm, trial_data=ptd, cache=use_cache, cfg_spec=ct["cfg"], device=dev_str)
        )
    return i, tid, dev_str, out_cfg, out_ctrl, time.perf_counter() - t_w0


def _apply_trial_perturbation(
    base_td: dict[str, Any],
    *,
    kind: str,
    idx: int,
    all_items: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    donor_eeg: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=(kind in ("zero_eeg_no_gaze",)))
    td["subject_num"] = base_td.get("subject_num", -1)
    if kind in ("zero_eeg", "zero_eeg_no_gaze"):
        td["eeg_500hz"] = np.zeros_like(td["eeg_500hz"])
    elif kind == "gaze_only":
        td["eeg_500hz"] = np.zeros_like(td["eeg_500hz"])
        td["imu_acc"] = np.zeros_like(td["imu_acc"])
        td["imu_gyro"] = np.zeros_like(td["imu_gyro"])
    elif kind == "shuffle_eeg":
        rng = np.random.default_rng(int(seed) + idx)
        perm = rng.permutation(len(td["eeg_500hz"]))
        td["eeg_500hz"] = td["eeg_500hz"][perm].copy()
    elif kind == "mismatch_eeg":
        if donor_eeg is None:
            assert all_items is not None
            n = len(all_items)
            donor_td = all_items[(idx + 1) % n][1]
            d_eeg = np.asarray(donor_td["eeg_500hz"], dtype=np.float32)
            if n == 1:
                d_eeg = d_eeg[::-1].copy()
        else:
            d_eeg = np.asarray(donor_eeg, dtype=np.float32)
        m = min(len(td["eeg_500hz"]), len(d_eeg))
        td["eeg_500hz"] = np.zeros_like(td["eeg_500hz"])
        td["eeg_500hz"][:m] = d_eeg[:m]
    elif kind == "drop_2ch":
        td["eeg_500hz"] = td["eeg_500hz"].copy()
        td["eeg_500hz"][:, [1, 4]] = 0.0  # T7, T8
    elif kind == "swap_id":
        td["aud_16khz"] = td["aud_16khz"][[1, 0]].copy()
        td["target_idx"] = 1 - int(td["target_idx"])
    return td


def _run_future_sample_causality_check(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator_fn: Any,
    base_td: dict[str, Any],
    device: str,
    t_cut_sec: float = 15.0,
) -> dict[str, Any]:
    """Perturb ALL streams strictly after t_cut_sec and assert earlier predictions are bit-identical."""
    sep_cfg = CausalNeuralSeparatorConfig(
        n_sources=2, input_sr_hz=16000, model_sr_hz=8000 if str(device).startswith("cuda") else 16000,
        context_sec=1.6 if str(device).startswith("cuda") else 1.0, step_sec=0.25,
    )
    if not str(device).startswith("cuda"):
        # Deterministic mock fn matching smoke gate sample rate
        pass
    td_a = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
    td_b = copy.deepcopy(td_a)
    rng = np.random.default_rng(999)
    a_cut = int(round(t_cut_sec * 16000))
    e_cut = int(round(t_cut_sec * 500))
    # Replace future audio with independent noise scaled to identical suffix power so fixture's global equal_rms stays constant
    fut_a = td_a["aud_16khz"][:, a_cut:]
    fut_rms = np.sqrt(np.mean(fut_a ** 2, axis=1, keepdims=True) + 1e-12)
    noise_a = rng.normal(0.0, 1.0, size=fut_a.shape).astype(np.float64)
    noise_a = noise_a / np.sqrt(np.mean(noise_a ** 2, axis=1, keepdims=True) + 1e-12) * fut_rms
    td_b["aud_16khz"][:, a_cut:] = noise_a.astype(np.float32)
    td_b["eeg_500hz"][e_cut:] = rng.normal(0.0, 5.0, size=td_b["eeg_500hz"][e_cut:].shape).astype(np.float32)
    gm = td_b["gaze_t"] > t_cut_sec
    td_b["gaze_xyz"][gm] = rng.normal(0.0, 0.5, size=td_b["gaze_xyz"][gm].shape).astype(np.float32)
    im = td_b["imu_t"] > t_cut_sec
    td_b["imu_acc"][im] = rng.normal(0.0, 2.0, size=td_b["imu_acc"][im].shape).astype(np.float32)
    td_b["imu_gyro"][im] = rng.normal(0.0, 30.0, size=td_b["imu_gyro"][im].shape).astype(np.float32)

    cfg_sched = StudyConfig(
        "causality_sched_3s_10s", window_sec=10.0, fast_lock_min_sec=0.5,
        eeg_ramp_start_sec=3.0, eeg_ramp_full_sec=5.0, post_eeg_gi_scale=0.3,
    )
    sep_a = CausalOverlapNeuralSeparator(separator_fn, sep_cfg)
    sep_b = CausalOverlapNeuralSeparator(separator_fn, sep_cfg)
    cache_a = s83._extract_sep_and_doa_cache(separator=sep_a, trial_data=td_a, azimuths_deg=[-45.0, 45.0])
    cache_b = s83._extract_sep_and_doa_cache(separator=sep_b, trial_data=td_b, azimuths_deg=[-45.0, 45.0])
    ra = _replay_study_config(ref_model=ref_model, selector=selector, trial_data=td_a, cache=cache_a, cfg_spec=cfg_sched, device=device)
    rb = _replay_study_config(ref_model=ref_model, selector=selector, trial_data=td_b, cache=cache_b, cfg_spec=cfg_sched, device=device)

    safe_t = t_cut_sec - 0.5
    diffs = []
    for t1, p1, p2 in zip(ra["curve_t_sec"], ra["curve_probs"], rb["curve_probs"]):
        if t1 <= safe_t:
            diffs.append(float(np.max(np.abs(np.asarray(p1) - np.asarray(p2)))))
    max_diff = float(max(diffs)) if diffs else float("nan")
    return {
        "n_pre_cut_hops_checked": len(diffs),
        "t_cut_sec": t_cut_sec,
        "safe_check_until_sec": safe_t,
        "max_prob_diff": max_diff,
        "passed": bool(diffs and max_diff <= 1e-5),
    }


def _strip_heavy(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "curve_probs"}


def _agg_with_subject_ci(rows: list[dict[str, Any]], n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    base = s83._agg(rows)
    accs = np.asarray([r["hop_acc"] for r in rows if np.isfinite(r["hop_acc"])], dtype=np.float64)
    subjs = np.asarray([r["subject"] for r in rows if np.isfinite(r["hop_acc"])], dtype=np.int64)
    trial_maj = float(np.mean([r["trial_majority_correct"] for r in rows])) if rows else float("nan")
    ci_lo, ci_hi = float("nan"), float("nan")
    uniq = np.unique(subjs)
    if len(uniq) >= 2:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            vals = np.concatenate([accs[subjs == s] for s in pick])
            boots.append(float(np.mean(vals)))
        ci_lo, ci_hi = [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])]
    return {
        **base,
        "trial_majority_acc": round(trial_maj, 4),
        "hop_acc_subj_ci95": [ci_lo, ci_hi],
    }


def _run_smoke_gate(configs: list[StudyConfig], controls: list[dict[str, Any]], out_dir: Path) -> None:
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
    import soundfile  # noqa: F401
    from huggingface_hub import snapshot_download  # noqa: F401
    from speechbrain.inference.separation import SepformerSeparation  # noqa: F401

    smoke_dir = out_dir / "_smoke_gate"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    sel = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval()
    sep_fn = lambda x: np.stack([x * 0.7, x * 0.3], axis=0)
    sep = CausalOverlapNeuralSeparator(
        sep_fn,
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
    )
    td = s67._make_synthetic_raw_trial(duration_sec=14.0, target_idx=0, seed=42)
    td["subject_num"] = 1
    cache = _attach_gammatone_64hz_cache(
        s83._extract_sep_and_doa_cache(separator=sep, trial_data=td, azimuths_deg=[-45.0, 45.0])
    )
    for c in configs:
        r = _replay_study_config(ref_model=ref, selector=sel, trial_data=td, cache=cache, cfg_spec=c, device="cpu")
        assert r["n_active_hops"] > 0, f"Smoke failed for {c.name}: 0 active hops"
    for ct in controls:
        ptd = _apply_trial_perturbation(td, kind=ct["kind"], idx=0, all_items=[({"fold": 0}, td)])
        rc = _replay_study_config(ref_model=ref, selector=sel, trial_data=ptd, cache=cache, cfg_spec=ct["cfg"], device="cpu")
        assert rc["n_active_hops"] > 0, f"Smoke failed for control {ct['name']}"
    caus = _run_future_sample_causality_check(
        ref_model=ref, selector=sel, separator_fn=sep_fn, base_td=td, device="cpu", t_cut_sec=8.0
    )
    assert caus["passed"], f"Future-sample causality smoke check FAILED: {caus}"
    shutil.rmtree(smoke_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    s112._ensure_torchaudio_speechbrain_compat()
    ap = argparse.ArgumentParser(description="Kaggle Window-Size & Modality-Schedule Study (0.5-10s)")
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--extract-root", type=Path, default=Path("/kaggle/working/_m1_extracted"))
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_sepformer_2spk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/artifacts/two_speaker_aad/window_study_v1"))
    ap.add_argument("--tar-out", type=Path, default=Path("/kaggle/working/two_speaker_aad_window_study_v1.tar.gz"))
    ap.add_argument("--n-trials", type=int, default=20)
    ap.add_argument("--n-spatial-cheat-trials", type=int, default=10, help="Trials for swapped-azimuth & swapped-ID SepFormer caches.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    configs = list(DEFAULT_STUDY_CONFIGS)
    controls = _build_cheat_controls()
    if args.synthetic_smoke or not args.skip_smoke:
        _log("Running pre-flight smoke gate across all 13 window configs + 11 cheat-proof & causality controls ...")
        t_sm = time.perf_counter()
        _run_smoke_gate(configs, controls, args.out_dir)
        _log(f"Smoke gate PASSED ({time.perf_counter()-t_sm:.2f}s, {len(configs)} configs + {len(controls)+1} controls)")
        if args.synthetic_smoke:
            return 0

    found = s112.discover_kaggle_inputs(
        args.input_root,
        args.extract_root,
        overrides={k: None for k in ("manifest", "oof_npz", "b2_npz", "imu_npz", "gaze_npz", "h1b_dir", "selector_dir")},
    )
    h1b_dir = Path(found["selected_h1b_dir"])
    sel_dir = Path(found["selected_selector_dir"])
    manifest_p = Path(found["manifest"])
    oof_p = Path(found["oof_npz"])

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    n_cpu = max(2, os.cpu_count() or 4)
    _log(f"Using devices={devices} | CPUs={n_cpu} | h1b={h1b_dir.name} | sel={sel_dir.name}")

    jsonl_path = args.out_dir / "trial_results.jsonl"
    results_by_cfg: dict[str, list[dict[str, Any]]] = {c.name: [] for c in configs}
    results_by_ctrl: dict[str, list[dict[str, Any]]] = {ct["name"]: [] for ct in controls}
    done_trials: set[str] = set()
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_trials.add(rec["trial_id"])
            for cname, row in rec.get("configs", {}).items():
                if cname in results_by_cfg:
                    results_by_cfg[cname].append(row)
            for kname, row in rec.get("cheat_controls", {}).items():
                if kname in results_by_ctrl:
                    results_by_ctrl[kname].append(row)
        _log(f"Resumed {len(done_trials)} completed trials from {jsonl_path}")

    cand_trials = s68.select_stratified_outer_trials(
        oof_npz=oof_p, split_manifest=manifest_p, n_trials=int(args.n_trials) + 12, seed=int(args.seed)
    )
    from huggingface_hub import snapshot_download

    tok = s112._resolve_hf_token_silent()
    patterns = []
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
    hf_actual = Path(
        snapshot_download(
            repo_id="aspire-osu/maestro-eeg-dataset",
            repo_type="dataset",
            revision=s112.PINNED_MAESTRO_REV,
            allow_patterns=patterns,
            local_dir=str(args.hf_root),
            max_workers=min(32, n_cpu * 4),
            token=tok,
        )
    )

    def _load_cand(tr: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        try:
            td = s68._extract_raw_trial_from_hf(
                hf_root=hf_actual,
                subj_str=tr["subject_str"],
                trial_str=tr["trial_str"],
                target_idx=int(tr["target_idx"]),
                duration_sec=30.0,
            )
            td["subject_num"] = int(tr["subject_num"])
            return tr, td
        except FileNotFoundError:
            return None

    with ThreadPoolExecutor(max_workers=n_cpu) as io_pool:
        loaded = list(io_pool.map(_load_cand, cand_trials))

    todo: list[tuple[dict[str, Any], dict[str, Any]]] = []
    picked_count = len(done_trials)
    for item in loaded:
        if item is None:
            continue
        tr, td = item
        tid = f"{tr['subject_str']}/{tr['trial_str']}"
        if tid in done_trials:
            continue
        if picked_count >= int(args.n_trials):
            break
        todo.append((tr, td))
        picked_count += 1

    if todo:
        folds_needed = sorted({int(tr["fold"]) for tr, _ in todo})
        _ = make_speechbrain_sepformer_fn(model_id=s112.DEFAULT_SEPFORMER_ID, savedir=str(args.sep_dir), device=devices[0])
        sep_cfg = CausalNeuralSeparatorConfig(
            n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25
        )
        sep_fns = {
            d: make_speechbrain_sepformer_fn(model_id=s112.DEFAULT_SEPFORMER_ID, savedir=str(args.sep_dir), device=d)
            for d in devices
        }
        gpu_seps = {d: CausalOverlapNeuralSeparator(sep_fns[d], sep_cfg) for d in devices}

        prev_th = torch.get_num_threads()
        torch.set_num_threads(1)
        causality_path = args.out_dir / "causality_check.json"
        tmp_pkt_dir = args.out_dir / "_tmp_replay_pkts"
        shutil.rmtree(tmp_pkt_dir, ignore_errors=True)
        tmp_pkt_dir.mkdir(parents=True, exist_ok=True)
        try:
            n_sp = min(len(todo), max(1, int(args.n_spatial_cheat_trials)))
            caches: list[dict[str, Any]] = [{} for _ in todo]
            caches_swap_az: list[dict[str, Any] | None] = [None] * len(todo)
            caches_swap_id: list[dict[str, Any] | None] = [None] * len(todo)

            _log(f"Stage A: Pre-separating {len(todo)} trials + {n_sp} swapped-az/ID caches across {devices} ...")

            def _sep_job(i: int, dev_str: str, _st: Any) -> None:
                tr, base_td = todo[i]
                td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
                caches[i] = s83._extract_sep_and_doa_cache(separator=gpu_seps[dev_str], trial_data=td, azimuths_deg=[-45.0, 45.0])
                if i < n_sp:
                    caches_swap_az[i] = s83._extract_sep_and_doa_cache(
                        separator=gpu_seps[dev_str], trial_data=td, azimuths_deg=[45.0, -45.0]
                    )
                    td_id = _apply_trial_perturbation(base_td, kind="swap_id", idx=i, all_items=todo, seed=args.seed)
                    caches_swap_id[i] = s83._extract_sep_and_doa_cache(
                        separator=gpu_seps[dev_str], trial_data=td_id, azimuths_deg=[45.0, -45.0]
                    )
                _log(f"  [Sep {i+1}/{len(todo)}] {tr['subject_str']}/{tr['trial_str']} ({dev_str}) p50={caches[i]['sep_p50_ms']:.1f}ms")

            s80._run_jobs_lockfree(len(todo), [(d, None) for d in devices], _sep_job)

            _log("Running deterministic future-sample causality injection test on trial 0 ...")
            rm0, sm0 = s68._load_fold_models(fold=int(todo[0][0]["fold"]), h1b_ckpt_dir=h1b_dir, selector_ckpt_dir=sel_dir)
            caus_res = _run_future_sample_causality_check(
                ref_model=rm0.to(devices[0]).eval(),
                selector=sm0.eval(),
                separator_fn=sep_fns[devices[0]],
                base_td=todo[0][1],
                device=devices[0],
                t_cut_sec=15.0,
            )
            causality_path.write_text(json.dumps(caus_res, indent=2), encoding="utf-8")
            _log(f"Future-sample causality test: passed={caus_res['passed']} max_diff={caus_res['max_prob_diff']:.2e}")

            # Release Stage A GPU models before spawning ProcessPoolExecutor workers
            del rm0, sm0, gpu_seps, sep_fns
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            _log(f"Precomputing 64 Hz causal Gammatone caches & staging {len(todo)} packets across {n_cpu} CPUs ...")
            t_gam0 = time.perf_counter()

            def _prep_packet(i: int) -> str:
                tr, base_td = todo[i]
                td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
                td["subject_num"] = base_td["subject_num"]
                c_main = _attach_gammatone_64hz_cache(caches[i])
                c_saz = _attach_gammatone_64hz_cache(caches_swap_az[i]) if caches_swap_az[i] is not None else None
                c_sid = _attach_gammatone_64hz_cache(caches_swap_id[i]) if caches_swap_id[i] is not None else None
                td_sid = (
                    _apply_trial_perturbation(base_td, kind="swap_id", idx=i, all_items=todo, seed=args.seed)
                    if c_sid is not None
                    else None
                )
                donor_td = todo[(i + 1) % len(todo)][1]
                d_eeg = np.asarray(donor_td["eeg_500hz"], dtype=np.float32)
                if len(todo) == 1:
                    d_eeg = d_eeg[::-1].copy()
                pkt = {
                    "idx": i,
                    "tid": f"{tr['subject_str']}/{tr['trial_str']}",
                    "fold": int(tr["fold"]),
                    "base_td": base_td,
                    "td": td,
                    "td_swap_id": td_sid,
                    "donor_eeg": d_eeg,
                    "cache": c_main,
                    "cache_swap_az": c_saz,
                    "cache_swap_id": c_sid,
                    "seed": int(args.seed),
                }
                pkt_p = tmp_pkt_dir / f"trial_{i:03d}.pkl"
                with open(pkt_p, "wb") as pf:
                    pickle.dump(pkt, pf, protocol=pickle.HIGHEST_PROTOCOL)
                return str(pkt_p)

            with ThreadPoolExecutor(max_workers=n_cpu) as p_pool:
                pkt_paths = list(p_pool.map(_prep_packet, range(len(todo))))
            _log(f"Gammatone 64 Hz pre-cache + packets ready in {time.perf_counter()-t_gam0:.1f}s")

            _log(f"Stage B+C: Launching {n_cpu} GIL-free worker processes across {devices} ({len(todo)} trials x {len(configs)+len(controls)} runs) ...")
            mp_ctx = mp.get_context("spawn")
            done_cnt = 0
            with ProcessPoolExecutor(
                max_workers=n_cpu,
                mp_context=mp_ctx,
                initializer=_init_replay_worker,
                initargs=(str(h1b_dir), str(sel_dir), folds_needed, devices),
            ) as ex:
                futs = [ex.submit(_run_replay_worker, p) for p in pkt_paths]
                for fut in as_completed(futs):
                    i, tid, dev_str, out_cfg, out_ctrl, elapsed_s = fut.result()
                    done_cnt += 1
                    with jsonl_path.open("a", encoding="utf-8") as jf:
                        jf.write(json.dumps({"trial_id": tid, "configs": out_cfg, "cheat_controls": out_ctrl}) + "\n")
                        jf.flush()
                    for cname, row in out_cfg.items():
                        results_by_cfg[cname].append(row)
                    for kname, row in out_ctrl.items():
                        results_by_ctrl[kname].append(row)
                    _log(
                        f"  [Replay {done_cnt}/{len(todo)}] {tid} ({dev_str}, {elapsed_s:.1f}s) | "
                        f"3s={out_cfg['fixed_3s']['hop_acc']:.2f} 10s={out_cfg['fixed_10s']['hop_acc']:.2f} "
                        f"sched={out_cfg['sched_3s_gi_to_10s_eeg']['hop_acc']:.2f} | "
                        f"zeroEEG={out_ctrl['ctrl_zero_eeg_no_gaze_10s']['hop_acc']:.2f} shuf={out_ctrl['ctrl_eeg_time_shuffle_10s']['hop_acc']:.2f}"
                    )
        finally:
            shutil.rmtree(tmp_pkt_dir, ignore_errors=True)
            torch.set_num_threads(prev_th)

    summary = {c.name: _agg_with_subject_ci(results_by_cfg[c.name]) for c in configs if results_by_cfg[c.name]}
    ctrl_summary = {ct["name"]: _agg_with_subject_ci(results_by_ctrl[ct["name"]]) for ct in controls if results_by_ctrl[ct["name"]]}
    caus_loaded = json.loads((args.out_dir / "causality_check.json").read_text(encoding="utf-8")) if (args.out_dir / "causality_check.json").exists() else None
    full_out = {"window_study": summary, "cheat_controls": ctrl_summary, "future_sample_causality": caus_loaded}
    (args.out_dir / "window_study_summary.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    lines = [
        "# Window-Size, Modality-Schedule & Anti-Cheating Audit Report",
        "",
        f"- **Trials:** `{len(results_by_cfg[configs[0].name])}` stratified `outer_test_20` trials (`[-45°, +45°]`, SepFormer)",
        "",
        "## 1. Window-Size & Modality-Schedule Study (`0.5–3 s` IMU+Gaze → `5–10 s` EEG-Main)",
        "",
        "| Config | Boosted | Hops | Hop Acc | Subj 95% CI | Trial Maj Acc | First Boost | Seg 1 s | Post-Boost | AAD p50 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for c in configs:
        if c.name not in summary:
            continue
        s = summary[c.name]
        fb = f"{s['first_boost_sec']:.2f}s" if np.isfinite(s["first_boost_sec"]) else "n/a"
        pb = f"{s['post_boost_db']:+.2f} dB" if np.isfinite(s["post_boost_db"]) else "n/a"
        lines.append(
            f"| `{c.name}` | {s['n_boosted']}/{s['n_trials']} | {s['hops']:.1f} | **{s['hop_acc']:.3f}** | "
            f"`[{s['hop_acc_subj_ci95'][0]:.3f}, {s['hop_acc_subj_ci95'][1]:.3f}]` | {s['trial_majority_acc']:.3f} | "
            f"{fb} | `{s['seg_1s_db']:+.2f} dB` | `{pb}` | {s['aad_p50_ms']:.1f} ms |"
        )

    lines.extend([
        "",
        "## 2. Anti-Cheating & Negative Controls (2-Speaker Real-Time Streams)",
        "",
        "| Control | What It Tests | Trials | Boosted | Hop Acc | Trial Maj | Post-Boost | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for ct in controls:
        kn = ct["name"]
        if kn not in ctrl_summary:
            continue
        s = ctrl_summary[kn]
        pb = f"{s['post_boost_db']:+.2f} dB" if np.isfinite(s["post_boost_db"]) else "n/a"
        ha = float(s["hop_acc"])
        if ct["kind"] in ("shuffle_eeg", "mismatch_eeg"):
            verdict = "PASS (near chance)" if abs(ha - 0.5) <= 0.10 else "CHECK (above chance)"
        elif kn == "ctrl_zero_all_sensors_10s":
            verdict = "PASS (no audio/side leak)" if abs(ha - 0.5) <= 0.08 and s["n_boosted"] == 0 else "CHECK"
        elif ct["kind"] in ("swap_az", "swap_id"):
            verdict = "PASS (tracks swapped target)" if ha >= 0.60 else "CHECK"
        else:
            verdict = "INFO (modality ablation)"
        lines.append(
            f"| `{kn}` | {ct['desc']} | {s['n_trials']} | {s['n_boosted']}/{s['n_trials']} | "
            f"**{ha:.3f}** | {s['trial_majority_acc']:.3f} | `{pb}` | {verdict} |"
        )
    if caus_loaded:
        lines.extend([
            "",
            "## 3. Future-Sample Leakage Causality Check",
            f"- **Cutoff:** `t_cut = {caus_loaded['t_cut_sec']} s` (mutated all future EEG, Gaze, IMU, Audio; checked `{caus_loaded['n_pre_cut_hops_checked']}` hops `<= {caus_loaded['safe_check_until_sec']} s`)",
            f"- **Max abs probability diff:** `{caus_loaded['max_prob_diff']:.2e}` → **`{'PASS' if caus_loaded['passed'] else 'FAIL'}`**",
        ])

    rep_md = "\n".join(lines) + "\n"
    (args.out_dir / "WINDOW_STUDY_REPORT.md").write_text(rep_md, encoding="utf-8")
    print("\n" + rep_md, flush=True)

    with tarfile.open(args.tar_out, "w:gz") as tf:
        tf.add(args.out_dir, arcname=args.out_dir.name)
    _log(f"Saved archive -> {args.tar_out} ({time.perf_counter()-t0:.1f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
