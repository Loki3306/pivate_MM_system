"""True raw-to-output causal streaming orchestrator (Step 1A-Full).

Connects existing stateful causal preprocessors (`StatefulCausalEEGPreprocessor`,
`StatefulCausalGammatonePreprocessor`, `StatefulCausalIMUPreprocessor` + `CausalVQF6D`,
and causal ZOH gaze) to frozen `RefCAADModel.forward_candidate_coupling` (`include_spatial_head=False`)
and `DynamicAADStreamingRuntime` (`AudioSourceManager` -> `DynamicCandidateAADNet` ->
`CausalTemporalAttentionFilter` -> `AudioController` -> `StreamMixerRenderer`).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import torch

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.bocpd_switch_filter import CausalBOCPDAttentionFilter
from src.deployment.causal_dsp import (
    FROZEN_H1B_CHANNELS,
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
    apply_causal_window_candidate_transforms,
)
from src.deployment.imu_streaming_preprocessor import RingBuffer2D, StatefulCausalIMUPreprocessor
from src.deployment.stage3_6_streaming_runtime import DynamicAADStreamingRuntime
from src.deployment.subject_calibration import CausalSubjectCalibrator
from src.models.ref_c_aad import RefCAADModel

_FAST_IDX = {c: i for i, c in enumerate(FAST_CHANNELS)}
_SLOW_IDX = {c: i for i, c in enumerate(SLOW_CHANNELS)}


def _compute_gaze_imu_onset(
    g_dir_np: np.ndarray,
    g_val_np: np.ndarray,
    ig_rad: np.ndarray,
    iv_np: np.ndarray,
    has_imu_b: bool,
) -> float:
    """Compute causal Gaze/IMU turn/saccade onset strength in [0, 1] from current window."""
    gaze_onset = 0.0
    n_t = int(g_dir_np.shape[0])
    if n_t >= 96:
        rec_slice = slice(n_t - 48, n_t)
        prev_slice = slice(max(0, n_t - 144), n_t - 48)
        v_rec = g_val_np[rec_slice] > 0.5
        v_prev = g_val_np[prev_slice] > 0.5
        if int(np.sum(v_rec)) >= 8 and int(np.sum(v_prev)) >= 8:
            d_rec = np.mean(g_dir_np[rec_slice][v_rec], axis=0)
            d_prev = np.mean(g_dir_np[prev_slice][v_prev], axis=0)
            nr, npv = float(np.linalg.norm(d_rec)), float(np.linalg.norm(d_prev))
            if nr > 1e-6 and npv > 1e-6:
                cos_th = float(np.clip(np.dot(d_rec / nr, d_prev / npv), -1.0, 1.0))
                theta = float(np.arccos(cos_th))
                gaze_onset = float(np.clip((theta - 0.15) / 0.55, 0.0, 1.0))

    imu_onset = 0.0
    if has_imu_b and ig_rad.shape[0] >= 48:
        iv_rec = iv_np[-48:] > 0.5
        if int(np.sum(iv_rec)) >= 8:
            norms = np.linalg.norm(ig_rad[-48:][iv_rec], axis=1)
            omega_p90 = float(np.percentile(norms, 90))
            imu_onset = float(np.clip((omega_p90 - 0.25) / 0.85, 0.0, 1.0))

    return float(np.clip(max(gaze_onset, imu_onset), 0.0, 1.0))


class CausalZOHGazeTracker:
    """Strictly causal sample-by-sample ZOH + 10 Hz Butterworth LP tracker producing 64 Hz `[gx, gy, gz, valid]`."""

    def __init__(
        self,
        *,
        fs_out: float = 64.0,
        max_hold_sec: float = 0.5,
        lp_hz: float = 10.0,
        ring_capacity_sec: float = 35.0,
    ) -> None:
        self.fs_out = float(fs_out)
        self.dt_out = 1.0 / self.fs_out
        self.max_hold_sec = float(max_hold_sec)
        self.lp_hz = float(lp_hz)
        if 0.0 < self.lp_hz < 0.5 * self.fs_out:
            self._lp_sos = butter(2, self.lp_hz / (0.5 * self.fs_out), btype="low", output="sos")
            self._lp_zi_unit = sosfilt_zi(self._lp_sos)
        else:
            self._lp_sos = None
            self._lp_zi_unit = None
        cap = max(1280, int(round(ring_capacity_sec * self.fs_out)))
        self.ring = RingBuffer2D(capacity=cap, n_channels=4, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.ring.reset()
        self._last_t: float | None = None
        self._last_valid_t: float | None = None
        self._last_xyz = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2, 3), dtype=np.float64) if self._lp_sos is not None else None
        self._lp_active = False
        self._next_k = 0

    def push_samples(self, t_rel: np.ndarray, gaze3d_xyz: np.ndarray, valid: np.ndarray) -> None:
        t_arr = np.asarray(t_rel, dtype=np.float64).reshape(-1)
        g_arr = np.asarray(gaze3d_xyz, dtype=np.float32).reshape(-1, 3)
        v_arr = np.asarray(valid, dtype=bool).reshape(-1)
        if len(t_arr) == 0:
            return
        fin_t = np.isfinite(t_arr)
        if not np.all(fin_t):
            t_arr, g_arr, v_arr = t_arr[fin_t], g_arr[fin_t], v_arr[fin_t]
        if len(t_arr) > 1 and np.any(np.diff(t_arr) < 0):
            order = np.argsort(t_arr, kind="mergesort")
            t_arr, g_arr, v_arr = t_arr[order], g_arr[order], v_arr[order]
        for ti, gi, vi in zip(t_arr, g_arr, v_arr):
            if self._last_t is not None and ti <= self._last_t - 1e-6:
                continue
            if ti >= 0.0:
                self._emit_until(float(ti))
            if vi and np.all(np.isfinite(gi)):
                norm = float(np.linalg.norm(gi))
                if norm > 1e-6:
                    self._last_xyz = (gi / norm).astype(np.float32)
                    self._last_valid_t = float(ti)
            self._last_t = float(ti)

    def _emit_until(self, t_target: float) -> None:
        while (self._next_k * self.dt_out) <= t_target + 1e-12:
            tg = self._next_k * self.dt_out
            is_fresh = (
                self._last_valid_t is not None
                and (tg - self._last_valid_t) <= self.max_hold_sec + 1e-9
            )
            if is_fresh:
                xyz = self._last_xyz.astype(np.float64)
                if self._lp_sos is not None and self._lp_zi is not None:
                    if not self._lp_active:
                        self._lp_zi = self._lp_zi_unit[:, :, np.newaxis] * xyz[np.newaxis, np.newaxis, :]
                        self._lp_active = True
                    y, self._lp_zi = sosfilt(self._lp_sos, xyz[None, :], axis=0, zi=self._lp_zi)
                    xyz = y[0]
                    nrm = float(np.linalg.norm(xyz))
                    if nrm > 1e-6:
                        xyz = xyz / nrm
                row = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float32)
            else:
                self._lp_active = False
                row = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            self.ring.append(row[None, :])
            self._next_k += 1

    def read_window(self, end_sample_64: int, window_len: int = 640) -> tuple[np.ndarray, np.ndarray]:
        target_t = (int(end_sample_64) - 1) * self.dt_out
        if self.ring.total_written < int(end_sample_64):
            self._emit_until(target_t)
        w = self.ring.read_window_ending_at(int(end_sample_64), int(window_len))
        return w[:, :3].copy(), (w[:, 3] > 0.5).astype(np.float32)


class RawDynamicAADPipeline:
    """Tick-by-tick raw EEG/Audio/Gaze/IMU -> pure couple_logits -> DynamicAADStreamingRuntime."""

    def __init__(
        self,
        *,
        ref_model: RefCAADModel,
        runtime: DynamicAADStreamingRuntime,
        eeg_channels: Sequence[str] = FROZEN_H1B_CHANNELS,
        eeg_input_channels: Sequence[str] | None = None,
        eeg_fs_in: int = 500,
        eeg_notch_hz: float = 60.0,
        eeg_ref_mode: str = "good_subset_car",
        eeg_ref_channels: Sequence[str] | None = None,
        tie_eps: float = 1e-4,
        device: str | torch.device = "cpu",
        window_samples_64hz: int = 640,
        fast_lock_min_sec: float | None = None,
        eeg_ramp_start_sec: float = 2.0,
        eeg_ramp_full_sec: float | None = None,
        post_eeg_gi_scale: float = 1.0,
        include_gaze_free_yaw: bool = False,
        n_audio_streams: int = 4,
        enable_switch_reset: bool = False,
        switch_margin_thresh: float = 0.85,
        switch_confirm_hops: int = 2,
        calibrate_subject: bool = False,
        calibrator: CausalSubjectCalibrator | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.ref_model = ref_model.to(self.device).eval()
        self.runtime = runtime
        self.window_samples = int(window_samples_64hz)
        self.fast_lock_min_samples = (
            max(32, int(round(float(fast_lock_min_sec) * 64.0)))
            if fast_lock_min_sec is not None
            else None
        )
        self.eeg_ramp_start_samples = max(74, int(round(float(eeg_ramp_start_sec) * 64.0)))
        self.eeg_ramp_full_samples = (
            self.window_samples
            if eeg_ramp_full_sec is None
            else max(self.eeg_ramp_start_samples, int(round(float(eeg_ramp_full_sec) * 64.0)))
        )
        self.post_eeg_gi_scale = float(np.clip(post_eeg_gi_scale, 0.0, 1.0))
        self.include_gaze_free_yaw = bool(include_gaze_free_yaw)
        self.n_audio_streams = int(n_audio_streams)
        self.enable_switch_reset = bool(enable_switch_reset)
        self.switch_margin_thresh = float(switch_margin_thresh)
        self.switch_confirm_hops = max(1, int(switch_confirm_hops))
        self.calibrate_subject = bool(calibrate_subject)
        self.eeg_channels = tuple(eeg_channels)
        self.tie_eps = float(tie_eps)
        self.calibrator: CausalSubjectCalibrator | None = (
            calibrator
            if calibrator is not None
            else (CausalSubjectCalibrator(n_channels=len(self.eeg_channels)) if self.calibrate_subject else None)
        )

        self.eeg_prep = StatefulCausalEEGPreprocessor(
            eeg_input_channels if eeg_input_channels is not None else self.eeg_channels,
            selected_channels=self.eeg_channels,
            fs_in=int(eeg_fs_in),
            notch_hz=float(eeg_notch_hz),
            ref_mode=str(eeg_ref_mode),
            ref_channels=eeg_ref_channels,
        )
        self.aud_prep = StatefulCausalGammatonePreprocessor(n_streams=self.n_audio_streams)
        self.imu_prep = StatefulCausalIMUPreprocessor(enable_vqf=True)
        self.gaze_tracker = CausalZOHGazeTracker()

        cap = max(self.window_samples * 2, 1280)
        self.eeg_ring = RingBuffer2D(capacity=cap, n_channels=len(self.eeg_channels), dtype=np.float32)
        self.aud_rings = [RingBuffer2D(capacity=cap, n_channels=8, dtype=np.float32) for _ in range(self.n_audio_streams)]

        self._last_hop_end_64 = 0
        self._win_anchor_64 = 0
        self._last_switch_reset_64 = -192
        self._prev_long_winner: int | None = None
        self._switch_consec = 0
        self._switch_cand: int | None = None
        self._bocpd_gaze_consec = 0
        self._bocpd_gaze_cand: int | None = None
        self._eeg_dsp_ms_accum = 0.0
        self._aud_dsp_ms_accum = 0.0
        self._gaze_imu_dsp_ms_accum = 0.0
        self._sensor_lock = threading.Lock()

    def reset(self, session_id: str = "raw_realtime_0") -> None:
        with self._sensor_lock:
            self.eeg_prep.reset()
            if self.calibrator is not None:
                self.calibrator.reset()
            self.aud_prep.reset()
            self.imu_prep.reset()
            self.gaze_tracker.reset()
            self.eeg_ring.reset()
            for r in self.aud_rings:
                r.reset()
            self._last_hop_end_64 = 0
            self._win_anchor_64 = 0
            self._last_switch_reset_64 = -192
            self._prev_long_winner = None
            self._switch_consec = 0
            self._switch_cand = None
            self._bocpd_gaze_consec = 0
            self._bocpd_gaze_cand = None
            self._eeg_dsp_ms_accum = 0.0
            self._aud_dsp_ms_accum = 0.0
            self._gaze_imu_dsp_ms_accum = 0.0
        self.runtime.start_session(session_id=session_id)
        self.warmup()

    def warmup(self) -> None:
        """Warm up CUDA/cuDNN kernels once before real-time pacing begins."""
        if self.device.type != "cuda":
            return
        with torch.no_grad():
            e = torch.zeros((1, self.window_samples, len(self.eeg_channels)), dtype=torch.float32, device=self.device)
            a = [torch.zeros((1, self.window_samples, 8), dtype=torch.float32, device=self.device) for _ in range(self.n_audio_streams)]
            _ = self.ref_model.forward_candidate_coupling(e, a)
            torch.cuda.synchronize(self.device)

    def push_eeg_chunk(self, raw_eeg_500hz_tc: np.ndarray) -> float:
        t0 = time.perf_counter()
        with self._sensor_lock:
            out_64 = self.eeg_prep.process_chunk(raw_eeg_500hz_tc, emit_64hz=True)
            if len(out_64) > 0:
                if self.calibrate_subject and self.calibrator is not None:
                    out_64 = np.asarray(self.calibrator.whiten_eeg_chunk(out_64), dtype=np.float32)
                self.eeg_ring.append(out_64)
            ms = (time.perf_counter() - t0) * 1000.0
            self._eeg_dsp_ms_accum += ms
        return ms

    def push_audio_chunk(self, raw_audio_4x16khz: np.ndarray) -> float:
        t0 = time.perf_counter()
        with self._sensor_lock:
            outs_64 = self.aud_prep.process_synchronized_chunk(raw_audio_4x16khz, emit_64hz=True)
            for k, out_k in enumerate(outs_64):
                if len(out_k) > 0:
                    self.aud_rings[k].append(out_k)
            ms = (time.perf_counter() - t0) * 1000.0
            self._aud_dsp_ms_accum += ms
        return ms

    def push_imu_samples(
        self,
        t_rel: np.ndarray,
        acc_mps2: np.ndarray,
        gyro_dps: np.ndarray,
        *,
        covered_until_rel_sec: float | None = None,
    ) -> float:
        t0 = time.perf_counter()
        t_arr = np.asarray(t_rel, dtype=np.float64).reshape(-1)
        a_arr = np.asarray(acc_mps2, dtype=np.float64).reshape(-1, 3)
        g_arr = np.asarray(gyro_dps, dtype=np.float64).reshape(-1, 3)
        fin = np.isfinite(t_arr) & np.all(np.isfinite(a_arr), axis=1) & np.all(np.isfinite(g_arr), axis=1)
        t_arr, a_arr, g_arr = t_arr[fin], a_arr[fin], g_arr[fin]
        if len(t_arr) > 1 and np.any(np.diff(t_arr) < 0):
            order = np.argsort(t_arr, kind="mergesort")
            t_arr, a_arr, g_arr = t_arr[order], a_arr[order], g_arr[order]
        with self._sensor_lock:
            if len(t_arr) > 0:
                self.imu_prep.push_cleaned_samples(t_arr, a_arr, g_arr, covered_until_rel_sec=covered_until_rel_sec)
                vqf = getattr(self.imu_prep, "vqf", None)
                if vqf is not None:
                    for ti, ai, gi in zip(t_arr, a_arr, g_arr):
                        vqf.update(float(ti), ai, gi)
            elif covered_until_rel_sec is not None:
                self.imu_prep.push_cleaned_samples(t_arr, a_arr, g_arr, covered_until_rel_sec=covered_until_rel_sec)
            ms = (time.perf_counter() - t0) * 1000.0
            self._gaze_imu_dsp_ms_accum += ms
        return ms

    def push_gaze_samples(self, t_rel: np.ndarray, gaze3d_xyz: np.ndarray, valid: np.ndarray) -> float:
        t0 = time.perf_counter()
        with self._sensor_lock:
            self.gaze_tracker.push_samples(t_rel, gaze3d_xyz, valid)
            ms = (time.perf_counter() - t0) * 1000.0
            self._gaze_imu_dsp_ms_accum += ms
        return ms

    def step_if_ready(
        self,
        *,
        t_ms: float,
        detections: Sequence[Any],
        onset: float = 0.0,
        has_doa: bool = True,
        deadline_budget_ms: float = 500.0,
        stream_vad: Sequence[bool] | dict[Any, bool] | None = None,
    ) -> dict[str, Any]:
        """Run causal inference once >= min_samples exist (progressive fast-lock if enabled)."""
        with self._sensor_lock:
            avail_64 = min(self.eeg_ring.total_written, *(r.total_written for r in self.aud_rings))
            min_samples = self.window_samples if self.fast_lock_min_samples is None else min(self.window_samples, self.fast_lock_min_samples)
            if avail_64 < min_samples:
                # Keep per-hop DSP accumulators bounded to the current 500 ms hop rather than summing all 10s of warm-up
                self._eeg_dsp_ms_accum = 0.0
                self._aud_dsp_ms_accum = 0.0
                self._gaze_imu_dsp_ms_accum = 0.0
                return {"warmed_up": False, "t_ms": float(t_ms), "samples_64hz": int(avail_64)}

            t_hop0 = time.perf_counter()
            end_64 = int(avail_64)
            cur_win = min(self.window_samples, max(min_samples, end_64 - self._win_anchor_64))
            new_samples = max(1, end_64 - self._last_hop_end_64)

            # 1. Finalize causal EEG + Audio windows (growing up to self.window_samples)
            t0 = time.perf_counter()
            eeg_raw_w = self.eeg_ring.read_window_ending_at(end_64, cur_win)
            eeg_new = self.eeg_ring.read_window_ending_at(end_64, min(new_samples, cur_win))
            eeg_norm_w, _ = self.eeg_prep.finalize_window(eeg_raw_w, new_hop_64hz_tc=eeg_new, end_sample_64=end_64)
            eeg_norm_w = np.nan_to_num(eeg_norm_w, nan=0.0, posinf=0.0, neginf=0.0)
            eeg_fin_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            aud_raw_ws = [r.read_window_ending_at(end_64, cur_win) for r in self.aud_rings]
            aud_news = [r.read_window_ending_at(end_64, min(new_samples, cur_win)) for r in self.aud_rings]
            aud_norm_ws = self.aud_prep.finalize_candidate_windows(aud_raw_ws, new_hops_ktm=aud_news)
            k_act = len(detections) if (detections and 1 <= len(detections) <= self.n_audio_streams) else None
            _, aud_qm = apply_causal_window_candidate_transforms(aud_norm_ws, np.arange(self.n_audio_streams, dtype=np.int64), active_k=k_act)
            aud_fin_ms = (time.perf_counter() - t0) * 1000.0

            # 2. Snapshot Gaze + IMU causal windows
            t0 = time.perf_counter()
            g_dir_np, g_val_np = self.gaze_tracker.read_window(end_64, cur_win)
            imu_out = self.imu_prep.read_window(end_64, cur_win)
            slow_w = np.nan_to_num(np.asarray(imu_out["slow_v2"][:, : len(SLOW_CHANNELS)], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            fast_w = np.nan_to_num(np.asarray(imu_out["fast_v2"][:, : len(FAST_CHANNELS)], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            has_imu_b = bool(imu_out["has_imu"])
            ig_rad = np.nan_to_num(
                np.deg2rad(
                    fast_w[:, [_FAST_IDX["gx_corr_s"], _FAST_IDX["gy_corr_s"], _FAST_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
                ).astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            ia_mps2 = np.nan_to_num(
                (fast_w[:, [_FAST_IDX["acc_dyn_x_s"], _FAST_IDX["acc_dyn_y_s"], _FAST_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)).astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            iv_np = (slow_w[:, _SLOW_IDX["sample_valid"]] > 0.5).astype(np.float32)
            if not has_imu_b:
                iv_np.fill(0.0)
            gi_snap_ms = (time.perf_counter() - t0) * 1000.0
            eeg_accum_snap = self._eeg_dsp_ms_accum
            aud_accum_snap = self._aud_dsp_ms_accum
            gi_accum_snap = self._gaze_imu_dsp_ms_accum
            self._eeg_dsp_ms_accum = 0.0
            self._aud_dsp_ms_accum = 0.0
            self._gaze_imu_dsp_ms_accum = 0.0
            self._last_hop_end_64 = end_64

        n_act = k_act if k_act is not None else self.n_audio_streams
        min_eeg_smp = self.eeg_ramp_start_samples if self.fast_lock_min_samples is not None else 74
        has_mh = hasattr(self.ref_model, "forward_multihorizon_coupling")
        s_ea: torch.Tensor | None = None
        s_ea_mh: torch.Tensor | None = None
        ref_caad_ms = 0.0
        if has_mh and cur_win >= min_eeg_smp:
            t0 = time.perf_counter()
            eeg_t = torch.from_numpy(eeg_norm_w).unsqueeze(0).to(self.device)
            aud_list = [torch.from_numpy(aud_qm[k]).unsqueeze(0).to(self.device) for k in range(n_act)]
            with torch.no_grad():
                s_ea, s_ea_mh = self.ref_model.forward_multihorizon_coupling(eeg_t, aud_list)
            if n_act < self.n_audio_streams:
                pad_n = self.n_audio_streams - n_act
                s_ea = torch.nn.functional.pad(s_ea, (0, pad_n), value=0.0)
                s_ea_mh = torch.nn.functional.pad(s_ea_mh, (0, 0, 0, pad_n), value=0.0)
            ref_caad_ms = (time.perf_counter() - t0) * 1000.0

        # 2b. Causal 2.0s fast-horizon switch detector: flush stale >2s history on confirmed switch
        switch_triggered = False
        fast_len = 128
        if (
            self.enable_switch_reset
            and cur_win >= 256
            and self._prev_long_winner is not None
            and (end_64 - self._last_switch_reset_64) >= 192
            and len(detections) >= 2
        ):
            k_use = min(len(detections), self.n_audio_streams)
            if 0 <= self._prev_long_winner < k_use:
                if s_ea_mh is not None:
                    s_ea_fast = s_ea_mh[0, :k_use, 0].detach().cpu().numpy().astype(np.float64)
                else:
                    eeg_fast_t = torch.from_numpy(eeg_norm_w[-fast_len:]).unsqueeze(0).to(self.device)
                    aud_fast_list = [
                        torch.from_numpy(aud_qm[k, -fast_len:]).unsqueeze(0).to(self.device)
                        for k in range(n_act)
                    ]
                    with torch.no_grad():
                        s_ea_fast = (
                            self.ref_model.forward_candidate_coupling(eeg_fast_t, aud_fast_list)[0, :k_use]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                ea_std = float(np.std(s_ea_fast))
                s_ea_z = (s_ea_fast - float(np.mean(s_ea_fast))) / (ea_std + 1e-6) if ea_std > 1e-4 else np.zeros(k_use, dtype=np.float64)

                g_val_f = g_val_np[-fast_len:] > 0.5
                if has_doa and float(np.mean(g_val_f)) >= 0.2:
                    g_dir_f = g_dir_np[-fast_len:][g_val_f]
                    c_dirs_f = np.stack(
                        [np.asarray(detections[k].direction, dtype=np.float64) for k in range(k_use)],
                        axis=0,
                    )
                    cos_f = np.mean(g_dir_f @ c_dirs_f.T, axis=0)
                    gaze_fast = (cos_f - float(np.mean(cos_f))) * 3.0
                    fast_score = 0.5 * s_ea_z + gaze_fast
                else:
                    fast_score = s_ea_z

                fast_winner = int(np.argmax(fast_score))
                fast_margin = float(fast_score[fast_winner] - fast_score[self._prev_long_winner])
                if fast_winner != self._prev_long_winner and fast_margin >= self.switch_margin_thresh:
                    self._switch_consec = self._switch_consec + 1 if self._switch_cand == fast_winner else 1
                    self._switch_cand = fast_winner
                else:
                    self._switch_consec = 0
                    self._switch_cand = None

                if self._switch_consec >= self.switch_confirm_hops:
                    switch_triggered = True
                    self._win_anchor_64 = end_64 - fast_len
                    self._last_switch_reset_64 = end_64
                    self._switch_consec = 0
                    self._switch_cand = None
                    cur_win = fast_len
                    eeg_norm_w = eeg_norm_w[-fast_len:]
                    aud_qm = aud_qm[:, -fast_len:]
                    g_dir_np = g_dir_np[-fast_len:]
                    g_val_np = g_val_np[-fast_len:]
                    slow_w = slow_w[-fast_len:]
                    fast_w = fast_w[-fast_len:]
                    ig_rad = ig_rad[-fast_len:]
                    ia_mps2 = ia_mps2[-fast_len:]
                    iv_np = iv_np[-fast_len:]
                    if s_ea_mh is not None:
                        s_ea = s_ea_mh[:, :, 0].clone()
                        s_ea_mh = s_ea_mh[:, :, 0:1].expand_as(s_ea_mh).clone()
                    self.runtime.temporal_filter.reset()

        # 3. Frozen RefCAADModel pure couple_logits (ramped in smoothly during fast-lock)
        if cur_win < min_eeg_smp:
            s_ea = torch.zeros((1, self.n_audio_streams), dtype=torch.float32, device=self.device)
            s_ea_mh = None
        else:
            if s_ea is None:
                t0 = time.perf_counter()
                eeg_t = torch.from_numpy(eeg_norm_w).unsqueeze(0).to(self.device)
                aud_list = [torch.from_numpy(aud_qm[k]).unsqueeze(0).to(self.device) for k in range(n_act)]
                with torch.no_grad():
                    s_ea = self.ref_model.forward_candidate_coupling(eeg_t, aud_list)
                if n_act < self.n_audio_streams:
                    s_ea = torch.nn.functional.pad(s_ea, (0, self.n_audio_streams - n_act), value=0.0)
                ref_caad_ms = (time.perf_counter() - t0) * 1000.0
            if self.fast_lock_min_samples is not None and cur_win < self.eeg_ramp_full_samples:
                w_ea = float(cur_win - self.eeg_ramp_start_samples) / float(
                    max(1, self.eeg_ramp_full_samples - self.eeg_ramp_start_samples)
                )
                w_ea = float(np.clip(w_ea, 0.0, 1.0))
                s_ea = s_ea * w_ea
                if s_ea_mh is not None:
                    s_ea_mh = s_ea_mh * w_ea

        # 4. DynamicAADStreamingRuntime (AudioSourceManager + live rel_feats + DynamicSelector + Filter + Controller)
        t0 = time.perf_counter()
        is_bocpd = isinstance(self.runtime.temporal_filter, CausalBOCPDAttentionFilter)
        eff_onset = (
            max(float(onset), _compute_gaze_imu_onset(g_dir_np, g_val_np, ig_rad, iv_np, has_imu_b))
            if is_bocpd
            else float(onset)
        )
        if (
            is_bocpd
            and cur_win > 128
            and self._prev_long_winner is not None
            and (end_64 - self._last_switch_reset_64) >= 160
            and has_doa
            and len(detections) >= 2
        ):
            k_use = min(len(detections), self.n_audio_streams)
            if 0 <= self._prev_long_winner < k_use and g_val_np.shape[0] >= 32:
                gv_05 = g_val_np[-32:] > 0.5
                if float(np.mean(gv_05)) >= 0.25 and eff_onset >= 0.35:
                    c_dirs_05 = np.stack(
                        [np.asarray(detections[k].direction, dtype=np.float64) for k in range(k_use)],
                        axis=0,
                    )
                    cos_05 = np.mean(g_dir_np[-32:][gv_05] @ c_dirs_05.T, axis=0)
                    g_win = int(np.argmax(cos_05))
                    g_mar = float(cos_05[g_win] - cos_05[self._prev_long_winner])
                    if g_win != self._prev_long_winner and g_mar >= 0.15:
                        self._bocpd_gaze_consec = self._bocpd_gaze_consec + 1 if self._bocpd_gaze_cand == g_win else 1
                        self._bocpd_gaze_cand = g_win
                    else:
                        self._bocpd_gaze_consec = 0
                        self._bocpd_gaze_cand = None
                else:
                    self._bocpd_gaze_consec = 0
                    self._bocpd_gaze_cand = None

                if self._bocpd_gaze_consec >= 2:
                    flush_len = 64
                    switch_triggered = True
                    self._win_anchor_64 = end_64 - flush_len
                    self._last_switch_reset_64 = end_64
                    self._bocpd_gaze_consec = 0
                    self._bocpd_gaze_cand = None
                    cur_win = flush_len
                    g_dir_np = g_dir_np[-flush_len:]
                    g_val_np = g_val_np[-flush_len:]
                    slow_w = slow_w[-flush_len:]
                    fast_w = fast_w[-flush_len:]
                    ig_rad = ig_rad[-flush_len:]
                    ia_mps2 = ia_mps2[-flush_len:]
                    iv_np = iv_np[-flush_len:]
                    s_ea = torch.zeros_like(s_ea)
                    if s_ea_mh is not None:
                        s_ea_mh = torch.zeros_like(s_ea_mh)
                    self.runtime.temporal_filter.reset()
        gi_scale = (
            self.post_eeg_gi_scale
            if (self.post_eeg_gi_scale < 1.0 and cur_win >= self.eeg_ramp_full_samples)
            else 1.0
        )
        g_val_eff = g_val_np * gi_scale if gi_scale < 1.0 else g_val_np
        iv_eff = iv_np * gi_scale if gi_scale < 1.0 else iv_np
        has_imu_eff = bool(has_imu_b and gi_scale > 0.0)
        omega_mean = np.mean(ig_rad, axis=0).astype(np.float64) if has_imu_eff else np.zeros(3, dtype=np.float64)
        if not np.all(np.isfinite(omega_mean)):
            omega_mean = np.zeros(3, dtype=np.float64)
        rt_res = self.runtime.step_hop(
            t_rel_sec=float(t_ms) / 1000.0,
            detections=detections,
            rel_feats=None,
            ea_logits=s_ea.cpu(),
            ea_logits_mh=(s_ea_mh.cpu() if s_ea_mh is not None else None),
            imu_slow=torch.from_numpy(slow_w).unsqueeze(0),
            imu_fast=torch.from_numpy(fast_w).unsqueeze(0),
            has_imu=torch.tensor([has_imu_eff], dtype=torch.bool),
            gaze_dir_head=torch.from_numpy(g_dir_np),
            gaze_valid=torch.from_numpy(g_val_eff),
            imu_gyro_head=torch.from_numpy(ig_rad),
            imu_acc_head=torch.from_numpy(ia_mps2),
            imu_valid=torch.from_numpy(iv_eff),
            include_gaze_free_yaw=self.include_gaze_free_yaw,
            omega_head=omega_mean,
            onset=eff_onset,
            has_doa=bool(has_doa),
            gaze_fresh_frac=float(np.mean(g_val_eff)),
            imu_valid_frac=float(np.mean(iv_eff)),
            deadline_budget_ms=float(deadline_budget_ms),
            stream_vad=stream_vad,
        )
        if is_bocpd:
            cp_prob = float(self.runtime.temporal_filter.changepoint_prob)
            if self._prev_long_winner is None:
                # Session start: allow initial run-length to grow past r <= 2 before arming reset
                self._last_switch_reset_64 = end_64
            elif cp_prob >= 0.40 and cur_win > 128 and (end_64 - self._last_switch_reset_64) >= 160:
                switch_triggered = True
                self._win_anchor_64 = end_64 - 128
                self._last_switch_reset_64 = end_64
        dyn_sel_ms = (time.perf_counter() - t0) * 1000.0

        eeg_dsp_ms = eeg_accum_snap + eeg_fin_ms
        audio_env_ms = aud_accum_snap + aud_fin_ms
        gaze_imu_dsp_ms = gi_accum_snap + gi_snap_ms

        total_hop_ms = (time.perf_counter() - t_hop0) * 1000.0 + eeg_dsp_ms - eeg_fin_ms + audio_env_ms - aud_fin_ms + gaze_imu_dsp_ms - gi_snap_ms
        ctrl = rt_res.get("controller", {})
        gains_lin = rt_res.get("target_gains_lin", {})
        probs_list = [round(float(x), 4) for x in np.asarray(rt_res.get("posterior", rt_res["probs"])).tolist()]
        k_act_out = len(detections) if (detections and 1 <= len(detections) <= self.n_audio_streams) else self.n_audio_streams
        probs_act = np.asarray(rt_res.get("posterior", rt_res["probs"]), dtype=np.float64)[:k_act_out]
        is_tie_abstain = False
        chosen_spk = ctrl.get("active_source_id")
        if probs_act.size >= 2 and np.all(np.isfinite(probs_act)):
            sorted_p = np.sort(probs_act)
            if float(sorted_p[-1] - sorted_p[-2]) <= self.tie_eps:
                is_tie_abstain = True
                chosen_spk = None
            else:
                self._prev_long_winner = int(np.argmax(probs_act))
        elif probs_act.size == 1 and np.all(np.isfinite(probs_act)):
            self._prev_long_winner = 0
        ag_list = [round(float(x), 4) for x in np.asarray(rt_res["alpha_gaze"]).tolist()]
        ai_list = [round(float(x), 4) for x in np.asarray(rt_res["alpha_imu"]).tolist()]
        return {
            "warmed_up": True,
            "t_ms": float(t_ms),
            "hop_id": int(rt_res["hop_id"]),
            "active_k": int(rt_res["active_k"]),
            "switch_reset": bool(switch_triggered),
            "is_tie_abstain": bool(is_tie_abstain),
            "changepoint_prob": round(float(rt_res.get("changepoint_prob", 0.0)), 4),
            "switch_prob": round(float(rt_res.get("switch_prob", 0.0)), 4),
            "vad_frozen": bool(rt_res.get("vad_frozen", False)),
            "chosen_speaker": chosen_spk,
            "probs": probs_list,
            "margin": float(ctrl.get("margin", 0.0)),
            "norm_certainty": float(ctrl.get("norm_certainty", 0.0)),
            "alpha_gaze": ag_list,
            "alpha_imu": ai_list,
            "s_ea": [round(float(x), 4) for x in s_ea[0].detach().cpu().tolist()],
            "gains_db": [
                round(20.0 * np.log10(max(float(gains_lin.get(f"src_{k}", 1.0)), 1e-6)), 2)
                for k in range(4)
            ],
            "fallback_active": str(ctrl.get("confidence_level", "neutral")) == "neutral",
            "confidence_level": float(ctrl.get("confidence_level", 0.0)) if not isinstance(ctrl.get("confidence_level"), str) else 0.0,
            "target_gains_lin": {str(k): float(v) for k, v in gains_lin.items()},
            "target_gain_db": float(ctrl.get("target_gain_db", 0.0)),
            "competitor_gain_db": float(ctrl.get("competitor_gain_db", 0.0)),
            "eeg_dsp_ms": round(eeg_dsp_ms, 3),
            "audio_env_ms": round(audio_env_ms, 3),
            "gaze_imu_dsp_ms": round(gaze_imu_dsp_ms, 3),
            "ref_caad_ms": round(ref_caad_ms, 3),
            "dynamic_selector_ms": round(dyn_sel_ms, 3),
            "total_hop_ms": round(total_hop_ms, 3),
            "deadline_missed": bool(total_hop_ms > float(deadline_budget_ms)),
        }
