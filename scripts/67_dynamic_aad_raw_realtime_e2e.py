"""Step 1A-Full: True Raw-to-Output 1.0x Real-Time MAESTRO Pipeline with ms Telemetry.

Streams raw 500 Hz EEG, 16 kHz 4-speaker .flac audio, ~50 Hz Tobii gaze, and ~64 Hz IMU
tick-by-tick through stateful causal DSP preprocessors -> frozen RefCAADModel
(`forward_candidate_coupling`, include_spatial_head=False) -> DynamicAADStreamingRuntime
-> decoupled StreamMixerRenderer, logging millisecond-timestamped telemetry every 500 ms hop.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.audio_controller import (
    compute_si_sdr_db,
    compute_target_to_interference_ratio_db,
)
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel
from src.synchronization.timing_parser import parse_timing_json

_MAESTRO_AZ_DEG = (-67.5, -22.5, 22.5, 67.5)


def _az_to_dir(az_deg: float) -> np.ndarray:
    r = math.radians(float(az_deg))
    return np.array([math.sin(r), 0.0, math.cos(r)], dtype=np.float64)


def _load_flac_4ch(flac_dir: Path, *, sample_rate_hz: int = 16000, duration_sec: float = 30.0) -> np.ndarray:
    import soundfile as sf
    import torchaudio.functional as TAF

    files = sorted(Path(flac_dir).glob("*.flac")) or sorted(Path(flac_dir).rglob("*.flac"))
    if len(files) < 4:
        raise FileNotFoundError(f"Expected >= 4 .flac files in {flac_dir}, found {len(files)}")
    n_target = int(round(duration_sec * sample_rate_hz))
    tracks: list[np.ndarray] = []
    for fp in files[:4]:
        wav, sr = sf.read(str(fp), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if int(sr) != int(sample_rate_hz):
            wav = TAF.resample(torch.from_numpy(wav).unsqueeze(0), int(sr), int(sample_rate_hz)).squeeze(0).numpy()
        if len(wav) < n_target:
            wav = np.pad(wav, (0, n_target - len(wav)))
        tracks.append(wav[:n_target].astype(np.float64))
    return np.stack(tracks, axis=0)  # (4, N)


def align_raw_trial_with_timing_json(
    trial_data: dict[str, Any],
    timing_dict: dict[str, Any],
    *,
    eeg_fs_hz: float = 500.0,
) -> dict[str, Any]:
    """Align raw EEG, Gaze, and IMU arrays to stimulus onset (`anchor_unix`) using `parse_timing_json`."""
    tinfo = parse_timing_json(timing_dict)
    out = dict(trial_data)

    # 1. EEG: eeg_t_sec starts at `eeg_first_sample_unix`
    eeg_offset_sec = float(tinfo.anchor_unix - tinfo.eeg_first_sample_unix)
    if eeg_offset_sec > 0.0:
        eeg_start_idx = max(0, int(round(eeg_offset_sec * float(eeg_fs_hz))))
        out["eeg_500hz"] = np.asarray(trial_data["eeg_500hz"])[eeg_start_idx:]

    # 2. Tobii Gaze & IMU: Tobii `t = 0` corresponds to `tobii_recording_start_unix`.
    # Retain `[-0.5, 0.0)` pre-anchor warmup so causal IIR & gyro-bias estimators prime before t=0.
    if tinfo.tobii_recording_start_unix is not None:
        tobii_offset_sec = float(tinfo.anchor_unix - tinfo.tobii_recording_start_unix)
        g_t = np.asarray(trial_data["gaze_t"], dtype=np.float64) - tobii_offset_sec
        g_keep = np.isfinite(g_t) & (g_t >= -0.5)
        out["gaze_t"] = g_t[g_keep]
        out["gaze_xyz"] = np.asarray(trial_data["gaze_xyz"])[g_keep]
        out["gaze_valid"] = np.asarray(trial_data["gaze_valid"])[g_keep]

        i_t = np.asarray(trial_data["imu_t"], dtype=np.float64) - tobii_offset_sec
        i_keep = np.isfinite(i_t) & (i_t >= -0.5)
        out["imu_t"] = i_t[i_keep]
        out["imu_acc"] = np.asarray(trial_data["imu_acc"])[i_keep]
        out["imu_gyro"] = np.asarray(trial_data["imu_gyro"])[i_keep]

    return out


def _make_synthetic_raw_trial(
    *,
    duration_sec: float = 15.0,
    target_idx: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_eeg = int(round(duration_sec * 500))
    n_aud = int(round(duration_sec * 16000))
    n_gaze = int(round(duration_sec * 50))
    n_imu = int(round(duration_sec * 64))

    eeg_500 = (15.0 * rng.standard_normal((n_eeg, 6))).astype(np.float32)
    t_aud = np.arange(n_aud, dtype=np.float64) / 16000.0
    aud_16k = np.stack(
        [0.2 * np.sin(2.0 * math.pi * (170.0 + 65.0 * k) * t_aud) + 0.02 * rng.standard_normal(n_aud) for k in range(4)],
        axis=0,
    )
    gaze_t = (np.arange(n_gaze, dtype=np.float64) + 0.5) / 50.0
    tgt_dir = _az_to_dir(_MAESTRO_AZ_DEG[target_idx]).astype(np.float32)
    gaze_xyz = np.tile(tgt_dir[None, :], (n_gaze, 1)) + 0.02 * rng.standard_normal((n_gaze, 3)).astype(np.float32)
    gaze_valid = np.ones(n_gaze, dtype=bool)

    imu_t = (np.arange(n_imu, dtype=np.float64) + 0.5) / 64.0
    imu_acc = np.tile(np.array([0.0, 9.81, 0.0], dtype=np.float32), (n_imu, 1))
    imu_gyro = np.zeros((n_imu, 3), dtype=np.float32)
    return {
        "eeg_500hz": eeg_500,
        "aud_16khz": aud_16k,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "target_idx": int(target_idx),
    }


_RISK_AWARE_CONTROLLER_OVERRIDES: dict[str, Any] = {
    "min_margin": 0.25,
    "min_norm_certainty": 0.10,
    "moderate_margin": 0.35,
    "high_margin": 0.50,
    "moderate_certainty": 0.18,
    "high_certainty": 0.35,
    "moderate_target_gain_db": 1.5,
    "moderate_competitor_gain_db": -2.0,
    "high_target_gain_db": 4.0,
    "high_competitor_gain_db": -5.0,
    "competitor_floor_db": -5.0,
}


def run_raw_realtime_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    trial_data: dict[str, Any],
    out_dir: Path,
    filter_mode: str = "hmm",
    controller_mode: str = "A_conf",
    controller_profile: str = "default",
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
    speedup: float = 1.0,
    data_label: str = "SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE",
    device: str = "cpu",
    include_gaze_free_yaw: bool = False,
    quiet: bool = False,
    save_wav: bool = False,
) -> dict[str, Any]:
    if speedup < 0:
        raise ValueError(f"speedup must be >= 0 (0 = unpaced fast-forward), got {speedup}")

    ctrl_overrides = _RISK_AWARE_CONTROLLER_OVERRIDES if controller_profile == "risk_aware" else None
    melt = MELTCollector(run_id=f"stage6_raw_{filter_mode}_{controller_mode}")
    cfg = DynamicAADRuntimeConfig(
        k_max=4,
        hop_sec=hop_sec,
        filter_mode=filter_mode,
        controller_mode=controller_mode,
        sample_rate_hz=16000,
        confirm_hits=1,
        audio_callback_budget_ms=5.0,
        ema_tau_sec=2.0 if controller_profile == "risk_aware" else 5.0,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    pipe = RawDynamicAADPipeline(
        ref_model=ref_model,
        runtime=runtime,
        device=device,
        include_gaze_free_yaw=include_gaze_free_yaw,
    )
    pipe.reset(session_id="raw_e2e_0")

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    aud_16k = np.asarray(trial_data["aud_16khz"], dtype=np.float64)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    target_idx = int(trial_data.get("target_idx", 0))

    n_aud_total = aud_16k.shape[1]
    frame_aud = int(round((frame_ms / 1000.0) * 16000))  # 320
    frame_eeg = int(round((frame_ms / 1000.0) * 500))    # 10
    n_ticks = min(n_aud_total // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))

    aud_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=1 if float(speedup) <= 0.0 else 0)
    stop_audio = threading.Event()
    enh_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []

    def _audio_cb_thread() -> None:
        period = 0.0 if float(speedup) <= 0.0 else (frame_ms / 1000.0) / float(speedup)
        next_t = time.perf_counter()
        for tk in range(n_ticks):
            if stop_audio.is_set():
                break
            s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
            chunk4 = aud_16k[:, s0:s1]
            frame_dict = {f"src_{k}": chunk4[k] for k in range(4)}
            out_f = runtime.render_audio_frame(frame_dict)
            aud_q.put(chunk4)
            enh_chunks.append(out_f.copy())
            raw_chunks.append(np.mean(chunk4, axis=0))
            tgt_chunks.append(chunk4[target_idx].copy())
            int_chunks.append(np.mean(np.delete(chunk4, target_idx, axis=0), axis=0))
            next_t += period
            slp = next_t - time.perf_counter()
            if slp > 0:
                time.sleep(slp)

    detections = [
        SourceDetection(
            direction=_az_to_dir(_MAESTRO_AZ_DEG[k]),
            stream_id=f"src_{k}",
            source_id=f"src_{k}",
            confidence=0.95,
        )
        for k in range(4)
    ]

    t_wall0 = time.perf_counter()
    cb_thread = threading.Thread(target=_audio_cb_thread, name="raw-audio-cb", daemon=True)
    cb_thread.start()

    hop_timeline: list[dict[str, Any]] = []
    deadline_misses = 0
    g_cur = 0
    i_cur = 0

    if not quiet:
        print("t_ms   | wall_ms | spk   | tgt   | probs                  | margin | a_gz | a_im | tot_ms | cb_p99")

    try:
        for tk in range(n_ticks):
            t_sec = (tk + 1) * (frame_ms / 1000.0)
            t_ms = t_sec * 1000.0

            # Ingest 20 ms raw audio chunk from callback queue (paced)
            chunk4 = aud_q.get(timeout=5.0)
            pipe.push_audio_chunk(chunk4)

            # Ingest 20 ms raw EEG chunk
            e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
            pipe.push_eeg_chunk(eeg_500[e0:e1])

            # Ingest raw gaze & IMU packets up to t_sec
            g_next = int(np.searchsorted(gaze_t, t_sec, side="right"))
            if g_next > g_cur:
                pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
                g_cur = g_next

            i_next = int(np.searchsorted(imu_t, t_sec, side="right"))
            if i_next > i_cur:
                pipe.push_imu_samples(imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_sec)
                i_cur = i_next
            else:
                pipe.imu_prep.advance_clock_to(t_sec)

            if (tk + 1) % hops_every_ticks == 0:
                res = pipe.step_if_ready(t_ms=t_ms, detections=detections, deadline_budget_ms=hop_sec * 1000.0)
                wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 2)
                res["wall_ms"] = wall_ms
                if res.get("warmed_up"):
                    if res["deadline_missed"]:
                        deadline_misses += 1
                    cb_now = runtime.get_audio_callback_stats()["p99_ms"]
                    res["audio_cb_p99_ms"] = round(cb_now, 4)
                    hop_timeline.append(res)
                    melt.traces.append({"t_ms": res["t_ms"], "wall_ms": wall_ms, **res})
                    if not quiet:
                        pr_s = ",".join(f"{p:.2f}" for p in res["probs"][:4])
                        ag = float(np.mean(res["alpha_gaze"]))
                        ai = float(np.mean(res["alpha_imu"]))
                        print(
                            f"{int(res['t_ms']):6d} | {wall_ms:7.1f} | {str(res['chosen_speaker']):5s} | "
                            f"src_{target_idx} | [{pr_s}] | {res['margin']:6.3f} | {ag:4.2f} | {ai:4.2f} | "
                            f"{res['total_hop_ms']:6.2f} | {cb_now:6.3f}"
                        )
    finally:
        stop_audio.set()
        cb_thread.join(timeout=2.0)
        runtime.end_session()

    cb_stats = runtime.get_audio_callback_stats()
    ren_tel = runtime.renderer.get_telemetry()
    melt_paths = melt.flush_to_dir(out_dir)

    audio_metrics: dict[str, float] | None = None
    if enh_chunks and raw_chunks and tgt_chunks:
        enh_sig = np.concatenate(enh_chunks)
        raw_sig = np.concatenate(raw_chunks)
        tgt_sig = np.concatenate(tgt_chunks)
        int_sig = np.concatenate(int_chunks)
        si_raw = compute_si_sdr_db(raw_sig, tgt_sig)
        si_enh = compute_si_sdr_db(enh_sig, tgt_sig)
        si_gain_act = float("nan")
        if hop_timeline:
            act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))
            if len(enh_chunks) - act_tk > 10:
                enh_act = np.concatenate(enh_chunks[act_tk:])
                raw_act = np.concatenate(raw_chunks[act_tk:])
                tgt_act = np.concatenate(tgt_chunks[act_tk:])
                si_gain_act = float(compute_si_sdr_db(enh_act, tgt_act) - compute_si_sdr_db(raw_act, tgt_act))
        audio_metrics = {
            "si_sdr_raw_db": float(si_raw),
            "si_sdr_enhanced_db": float(si_enh),
            "si_sdr_gain_db": float(si_enh - si_raw),
            "si_sdr_gain_active_db": si_gain_act,
            "tir_raw_db": float(compute_target_to_interference_ratio_db(tgt_sig, int_sig)),
        }
        if save_wav:
            import soundfile as sf

            out_dir.mkdir(parents=True, exist_ok=True)
            act_tk = 0
            if hop_timeline:
                act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))
            sf.write(str(out_dir / "raw_mix_active.wav"), np.concatenate(raw_chunks[act_tk:]), 16000)
            sf.write(str(out_dir / "enhanced_active.wav"), np.concatenate(enh_chunks[act_tk:]), 16000)
            sf.write(str(out_dir / "target_active.wav"), np.concatenate(tgt_chunks[act_tk:]), 16000)

    summary = {
        "data_label": data_label,
        "filter_mode": filter_mode,
        "controller_mode": controller_mode,
        "hop_sec": float(hop_sec),
        "speedup": float(speedup),
        "n_active_hops": len(hop_timeline),
        "deadline_missed": int(deadline_misses),
        "hop_compute_p99_ms": float(np.percentile([r["total_hop_ms"] for r in hop_timeline], 99)) if hop_timeline else 0.0,
        "audio_callback_stats": cb_stats,
        "renderer_telemetry": ren_tel,
        "real_audio_metrics": audio_metrics,
        "melt_files": {k: str(v) for k, v in melt_paths.items()},
        "timeline": hop_timeline,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step 1A-Full: Raw-to-Output 1.0x Real-Time E2E Pipeline.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--raw-trial-npz", type=Path, default=None)
    p.add_argument("--timing-json", type=Path, default=None, help="MAESTRO media/timing/*.json to align raw EEG/Gaze/IMU to anchor_unix.")
    p.add_argument("--flac-dir", type=Path, default=None)
    p.add_argument("--h1b-ckpt", type=Path, default=None)
    p.add_argument("--selector-ckpt", type=Path, default=None)
    p.add_argument("--filter-mode", choices=("ema", "hmm"), default="hmm")
    p.add_argument("--controller-mode", choices=("A_conf", "B_heintz", "C_hybrid"), default="A_conf")
    p.add_argument("--controller-profile", choices=("default", "risk_aware"), default="default")
    p.add_argument("--hop-sec", type=float, default=0.5)
    p.add_argument("--duration-sec", type=float, default=15.0)
    p.add_argument("--speedup", type=float, default=1.0)
    p.add_argument("--save-wav", action="store_true", help="Save raw_mix_active.wav, enhanced_active.wav, target_active.wav.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "stage6_raw_realtime_e2e")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        trial = _make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        summary = run_raw_realtime_e2e(
            ref_model=ref,
            selector=sel,
            trial_data=trial,
            out_dir=args.out_dir,
            filter_mode=args.filter_mode,
            controller_mode=args.controller_mode,
            controller_profile=args.controller_profile,
            hop_sec=args.hop_sec,
            speedup=args.speedup,
            data_label="SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE",
            device="cpu",
        )
        print(
            f"[RAW_SYNTHETIC_SMOKE] active_hops={summary['n_active_hops']} "
            f"deadline_missed={summary['deadline_missed']} "
            f"cb_p99_ms={summary['audio_callback_stats']['p99_ms']:.4f}"
        )
        return 0

    missing = [
        name
        for name, val in (
            ("--raw-trial-npz", args.raw_trial_npz),
            ("--flac-dir", args.flac_dir),
            ("--h1b-ckpt", args.h1b_ckpt),
            ("--selector-ckpt", args.selector_ckpt),
        )
        if val is None or not Path(val).exists()
    ]
    if missing:
        print(f"ERROR: Missing required real-data inputs: {missing}. Pass --synthetic-smoke for CI.", file=sys.stderr)
        return 2

    import importlib

    s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
    h1b_raw = torch.load(str(args.h1b_ckpt), map_location="cpu", weights_only=False)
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

    sd = torch.load(args.selector_ckpt, map_location="cpu", weights_only=True)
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

    z = np.load(args.raw_trial_npz, allow_pickle=False)
    aud_16k = _load_flac_4ch(args.flac_dir, sample_rate_hz=16000, duration_sec=args.duration_sec)
    trial = {
        "eeg_500hz": z["eeg_500hz"],
        "aud_16khz": aud_16k,
        "gaze_t": z["gaze_t"],
        "gaze_xyz": z["gaze_xyz"],
        "gaze_valid": z["gaze_valid"],
        "imu_t": z["imu_t"],
        "imu_acc": z["imu_acc"],
        "imu_gyro": z["imu_gyro"],
        "target_idx": int(z["target_idx"]) if "target_idx" in z else 0,
    }
    if args.timing_json is not None:
        if not args.timing_json.exists():
            raise FileNotFoundError(f"Missing timing JSON: {args.timing_json}")
        trial = align_raw_trial_with_timing_json(trial, json.loads(args.timing_json.read_text(encoding="utf-8")))
    summary = run_raw_realtime_e2e(
        ref_model=ref,
        selector=sel,
        trial_data=trial,
        out_dir=args.out_dir,
        filter_mode=args.filter_mode,
        controller_mode=args.controller_mode,
        controller_profile=args.controller_profile,
        hop_sec=args.hop_sec,
        speedup=args.speedup,
        data_label="REAL_RAW_MAESTRO_REPLAY",
        device=args.device,
        include_gaze_free_yaw=(in_imu in (9, 25)),
        save_wav=bool(args.save_wav),
    )
    print(
        f"[RAW_REAL_REPLAY] active_hops={summary['n_active_hops']} "
        f"deadline_missed={summary['deadline_missed']} "
        f"hop_p99_ms={summary['hop_compute_p99_ms']:.2f} "
        f"cb_p99_ms={summary['audio_callback_stats']['p99_ms']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
