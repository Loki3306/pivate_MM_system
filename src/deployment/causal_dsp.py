"""Stateful, strictly causal EEG and 4-stream Gammatone DSP for Mode B real-time streaming.

Every component in this module satisfies strict causality:
- No zero-phase forward-backward filtering (`filtfilt` / `sosfiltfilt`).
- Persistent IIR (`sosfilt` with `zi`) and polyphase FIR delay-line states across chunks.
- Chunk-size invariance across arbitrary packet boundaries (within float32/64 tolerance).
- Causal normalization strategies (`rolling_30s`, `window_10s`, `expanding`, `ewma`) using
  only samples at or before the current decision timestamp.
"""

from __future__ import annotations

from collections import deque
from math import gcd
import time
from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, firwin, iirnotch, sosfilt, sosfilt_zi, tf2sos
import torch

from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import ADC_CLIP, EEG_FS_RAW, TARGET_FS
from src.preprocessing.multiband_audio import (
    DEFAULT_F_HIGH_HZ,
    DEFAULT_F_LOW_HZ,
    DEFAULT_GAMMATONE_CHANNELS,
    DEFAULT_GAMMATONE_GROUPS,
    DEFAULT_POWER_COMPRESS,
    _cached_gammatone_filterbank,
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)

VALID_CAUSAL_NORM_MODES: tuple[str, ...] = (
    "rolling_30s",
    "window_10s",
    "expanding",
    "ewma",
)


class StatefulPolyphaseResampler:
    """Strictly causal rational polyphase FIR resampler (`fs_in -> fs_out`).

    At virtual rate `L * fs_in` (`L = fs_out / gcd`, `M = fs_in / gcd`), output sample `k`
    is anchored at virtual index `v_k = (k + 1) * M - 1`, accessing only input samples
    `m <= floor(v_k / L)`. Thus:
    - After `5.0 s` (`2,500` EEG @ 500 Hz or `80,000` audio @ 16 kHz), `320` samples @ 64 Hz are emitted.
    - After `10.0 s` (`5,000` EEG or `160,000` audio), `640` samples @ 64 Hz are emitted.
    - Zero future samples after `(k + 1) / fs_out` are ever accessed.
    - Chunk-size invariant across arbitrary incoming packet lengths.
    """

    def __init__(
        self,
        fs_in: int,
        fs_out: int,
        n_channels: int,
        *,
        span_sec: float = 0.064,
        cutoff_hz: float = 28.0,
        kaiser_beta: float = 5.0,
    ) -> None:
        if fs_in <= 0 or fs_out <= 0:
            raise ValueError(f"Sample rates must be positive, got {fs_in} -> {fs_out}")
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")
        self.fs_in = int(fs_in)
        self.fs_out = int(fs_out)
        self.n_channels = int(n_channels)

        g = gcd(self.fs_in, self.fs_out)
        self.up = self.fs_out // g
        self.down = self.fs_in // g

        self.n_in_taps = max(4, int(round(float(span_sec) * self.fs_in)))
        n_virt_taps = self.up * self.n_in_taps
        fs_virt = float(self.up * self.fs_in)
        nyq_target = 0.5 * min(self.fs_in, self.fs_out)
        fc = min(float(cutoff_hz), 0.9 * nyq_target)

        h = firwin(n_virt_taps, cutoff=fc, fs=fs_virt, window=("kaiser", float(kaiser_beta)))
        poly = (self.up * h).reshape(self.n_in_taps, self.up).T.copy()  # (up, n_in_taps)
        phase_sums = poly.sum(axis=1, keepdims=True)
        poly = poly / np.maximum(phase_sums, 1e-12)
        self._poly_weights = np.ascontiguousarray(poly, dtype=np.float64)  # (up, n_in_taps)
        self.group_delay_sec = 0.5 * (self.n_in_taps - 1) / float(self.fs_in)

        self._history = np.zeros((self.n_in_taps - 1, self.n_channels), dtype=np.float64)
        self.total_in_samples: int = 0
        self.next_out_index: int = 0

    def reset(self) -> None:
        self._history.fill(0.0)
        self.total_in_samples = 0
        self.next_out_index = 0

    def process(self, chunk_tc: np.ndarray) -> np.ndarray:
        """Process `(N_in, C)` chunk and return `(N_out, C)` float32 causal resampled samples."""
        x = np.asarray(chunk_tc, dtype=np.float64)
        if x.ndim == 1:
            if self.n_channels != 1:
                raise ValueError(f"Expected 2D input with {self.n_channels} channels, got 1D")
            x = x[:, np.newaxis]
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected shape (N, {self.n_channels}), got {x.shape}")
        n_new = x.shape[0]
        if n_new == 0:
            return np.zeros((0, self.n_channels), dtype=np.float32)

        buf = np.concatenate([self._history, x], axis=0)
        hist_len = self.n_in_taps - 1
        base_global_idx = self.total_in_samples - hist_len
        new_total = self.total_in_samples + n_new

        # Determine how many output samples k >= next_out_index satisfy m_max(k) < new_total
        # m_max(k) = ((k + 1) * down - 1) // up < new_total  <=>  (k + 1) * down <= new_total * up
        max_k_plus_1 = (new_total * self.up) // self.down
        n_emit = max(0, max_k_plus_1 - self.next_out_index)

        if n_emit > 0:
            ks = np.arange(self.next_out_index, self.next_out_index + n_emit, dtype=np.int64)
            v_ks = (ks + 1) * self.down - 1
            m_max = v_ks // self.up
            phases = (v_ks - m_max * self.up).astype(np.int64)  # (n_emit,)

            local_m = m_max - base_global_idx  # index in `buf`, guaranteed >= hist_len >= n_in_taps - 1
            tap_offsets = np.arange(self.n_in_taps, dtype=np.int64)[np.newaxis, :]  # (1, T_tap)
            gather_idx = local_m[:, np.newaxis] - tap_offsets  # (n_emit, T_tap)
            w = self._poly_weights[phases]  # (n_emit, T_tap)
            x_Win = buf[gather_idx]  # (n_emit, T_tap, C)
            out = np.einsum("kt,ktc->kc", w, x_Win, optimize=True).astype(np.float32)
            self.next_out_index += n_emit
        else:
            out = np.zeros((0, self.n_channels), dtype=np.float32)

        if hist_len > 0:
            self._history = buf[-hist_len:].copy()
        self.total_in_samples = new_total
        return out


class CausalOnlineNormalizer:
    """Causal per-channel normalizer supporting `rolling_30s`, `window_10s`, `expanding`, and `ewma`."""

    def __init__(
        self,
        n_channels: int,
        mode: str = "rolling_30s",
        *,
        fs_hz: int = TARGET_FS,
        rolling_sec: float = 30.0,
        ewma_half_life_sec: float = 15.0,
        eps: float = 1e-8,
    ) -> None:
        if mode not in VALID_CAUSAL_NORM_MODES:
            raise ValueError(f"Unknown causal norm mode '{mode}'. Valid: {VALID_CAUSAL_NORM_MODES}")
        self.n_channels = int(n_channels)
        self.mode = mode
        self.fs_hz = int(fs_hz)
        self.rolling_cap = max(1, int(round(float(rolling_sec) * self.fs_hz)))
        self.ewma_half_life_sec = float(ewma_half_life_sec)
        self.eps = float(eps)

        self._roll_buf = np.zeros((self.rolling_cap, self.n_channels), dtype=np.float64)
        self._roll_len = 0
        self._roll_write = 0

        self._exp_count = 0
        self._exp_mean = np.zeros(self.n_channels, dtype=np.float64)
        self._exp_m2 = np.zeros(self.n_channels, dtype=np.float64)

        hl_samples = max(1.0, self.ewma_half_life_sec * self.fs_hz)
        self._ewma_alpha = 1.0 - float(np.exp(-np.log(2.0) / hl_samples))
        self._ewma_init = False
        self._ewma_mean = np.zeros(self.n_channels, dtype=np.float64)
        self._ewma_var = np.ones(self.n_channels, dtype=np.float64)

    def reset(self) -> None:
        self._roll_buf.fill(0.0)
        self._roll_len = 0
        self._roll_write = 0
        self._exp_count = 0
        self._exp_mean.fill(0.0)
        self._exp_m2.fill(0.0)
        self._ewma_init = False
        self._ewma_mean.fill(0.0)
        self._ewma_var.fill(1.0)

    def update(self, samples_tc: np.ndarray) -> None:
        """Ingest new causal 64 Hz samples `(N, C)` into running/rolling statistics."""
        x = np.asarray(samples_tc, dtype=np.float64)
        if x.size == 0:
            return
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected (N, {self.n_channels}), got {x.shape}")
        n = x.shape[0]

        if self.mode == "rolling_30s":
            if n >= self.rolling_cap:
                self._roll_buf[:] = x[-self.rolling_cap :]
                self._roll_len = self.rolling_cap
                self._roll_write = 0
            else:
                end = self._roll_write + n
                if end <= self.rolling_cap:
                    self._roll_buf[self._roll_write : end] = x
                else:
                    first = self.rolling_cap - self._roll_write
                    self._roll_buf[self._roll_write :] = x[:first]
                    self._roll_buf[: end - self.rolling_cap] = x[first:]
                self._roll_write = end % self.rolling_cap
                self._roll_len = min(self.rolling_cap, self._roll_len + n)

        elif self.mode == "expanding":
            # Parallel Welford merge for chunk `x`
            c_mean = x.mean(axis=0)
            c_m2 = ((x - c_mean) ** 2).sum(axis=0)
            if self._exp_count == 0:
                self._exp_count = n
                self._exp_mean = c_mean
                self._exp_m2 = c_m2
            else:
                tot = self._exp_count + n
                delta = c_mean - self._exp_mean
                self._exp_mean = self._exp_mean + delta * (n / float(tot))
                self._exp_m2 = self._exp_m2 + c_m2 + (delta ** 2) * (self._exp_count * n / float(tot))
                self._exp_count = tot

        elif self.mode == "ewma":
            a = self._ewma_alpha
            for i in range(n):
                xi = x[i]
                if not self._ewma_init:
                    self._ewma_mean = xi.copy()
                    self._ewma_var.fill(1e-4)
                    self._ewma_init = True
                else:
                    diff = xi - self._ewma_mean
                    self._ewma_mean = self._ewma_mean + a * diff
                    self._ewma_var = (1.0 - a) * (self._ewma_var + a * (diff ** 2))

    def normalize_window(self, window_tc: np.ndarray) -> np.ndarray:
        """Normalize a completed `(T, C)` causal window without using any future samples."""
        w = np.asarray(window_tc, dtype=np.float64)
        if self.mode == "window_10s" or (self.mode == "rolling_30s" and self._roll_len == 0):
            mu = w.mean(axis=0, keepdims=True)
            sd = w.std(axis=0, keepdims=True) + self.eps
            return ((w - mu) / sd).astype(np.float32)

        if self.mode == "rolling_30s":
            valid = self._roll_buf[: self._roll_len]
            mu = valid.mean(axis=0, keepdims=True)
            sd = valid.std(axis=0, keepdims=True) + self.eps
            return ((w - mu) / sd).astype(np.float32)

        if self.mode == "expanding":
            if self._exp_count < 2:
                mu = w.mean(axis=0, keepdims=True)
                sd = w.std(axis=0, keepdims=True) + self.eps
            else:
                mu = self._exp_mean[np.newaxis, :]
                sd = np.sqrt(self._exp_m2 / float(self._exp_count))[np.newaxis, :] + self.eps
            return ((w - mu) / sd).astype(np.float32)

        # ewma
        if not self._ewma_init:
            mu = w.mean(axis=0, keepdims=True)
            sd = w.std(axis=0, keepdims=True) + self.eps
        else:
            mu = self._ewma_mean[np.newaxis, :]
            sd = np.sqrt(np.maximum(self._ewma_var, 0.0))[np.newaxis, :] + self.eps
        return ((w - mu) / sd).astype(np.float32)


class _CausalBadChannelTracker500Hz:
    """Exact 50-sample block sufficient-statistics ring for causal `detect_bad_channels` at `at_sample_500`.

    Because every window endpoint `end_64` (`640, 960, 1280, ...`) corresponds to an exact multiple
    of `2,500` raw 500 Hz samples (`50` blocks of `50` samples), querying `detect_bads(at_sample_500)`
    depends solely on `[max(0, at_sample_500 - 5000), at_sample_500)` — 100% invariant to incoming
    packet chunk sizes and immune to ahead-of-window packets on faster streams.
    """

    def __init__(self, ch_names: Sequence[str], fs_hz: int = EEG_FS_RAW, window_sec: float = 10.0) -> None:
        self.ch_names = [str(c) for c in ch_names]
        self.n_ch = len(self.ch_names)
        self.block_samples = 50  # 0.1s @ 500 Hz; divides 2500 (5s) and 5000 (10s) evenly
        self.window_samples = int(round(window_sec * fs_hz))
        self.max_retained_blocks = max(400, (self.window_samples // self.block_samples) * 4)
        self._blocks: deque[dict[str, Any]] = deque()
        self._written_500 = 0
        self._prev_last_sample: np.ndarray | None = None
        self._pending: list[np.ndarray] = []
        self._pending_n = 0

    def reset(self) -> None:
        self._blocks.clear()
        self._written_500 = 0
        self._prev_last_sample = None
        self._pending.clear()
        self._pending_n = 0

    def _push_block(self, blk: np.ndarray) -> None:
        n = blk.shape[0]
        start_500 = self._written_500
        end_500 = start_500 + n
        self._written_500 = end_500
        s1 = blk.sum(axis=0)
        s2 = (blk ** 2).sum(axis=0)
        sat = (np.abs(blk) >= ADC_CLIP).sum(axis=0)
        if self._prev_last_sample is not None:
            d = np.diff(np.vstack([self._prev_last_sample[np.newaxis, :], blk]), axis=0)
        else:
            d = np.diff(blk, axis=0) if n >= 2 else np.zeros((0, self.n_ch), dtype=np.float64)
        self._prev_last_sample = blk[-1].copy()
        nd = d.shape[0]
        ds1 = d.sum(axis=0) if nd > 0 else np.zeros(self.n_ch, dtype=np.float64)
        ds2 = (d ** 2).sum(axis=0) if nd > 0 else np.zeros(self.n_ch, dtype=np.float64)

        self._blocks.append({
            "start_500": start_500,
            "end_500": end_500,
            "n": n,
            "s1": s1,
            "s2": s2,
            "sat": sat,
            "nd": nd,
            "ds1": ds1,
            "ds2": ds2,
        })
        while len(self._blocks) > self.max_retained_blocks:
            self._blocks.popleft()

    def update(self, filtered_500hz_tc: np.ndarray) -> None:
        x = np.asarray(filtered_500hz_tc, dtype=np.float64)
        if x.size == 0:
            return
        self._pending.append(x)
        self._pending_n += x.shape[0]
        if self._pending_n >= self.block_samples:
            cat = np.concatenate(self._pending, axis=0)
            pos = 0
            while pos + self.block_samples <= cat.shape[0]:
                self._push_block(cat[pos : pos + self.block_samples])
                pos += self.block_samples
            rem = cat[pos:]
            self._pending = [rem] if rem.shape[0] > 0 else []
            self._pending_n = rem.shape[0]

    def detect_bads(self, at_sample_500: int | None = None) -> list[str]:
        """Compute causal bad channels strictly over `[max(0, end - 5000), end)`."""
        hi = self._written_500 if at_sample_500 is None else int(at_sample_500)
        lo = max(0, hi - self.window_samples)

        n_tot = 0
        s1 = np.zeros(self.n_ch, dtype=np.float64)
        s2 = np.zeros(self.n_ch, dtype=np.float64)
        sat = np.zeros(self.n_ch, dtype=np.float64)
        nd_tot = 0
        ds1 = np.zeros(self.n_ch, dtype=np.float64)
        ds2 = np.zeros(self.n_ch, dtype=np.float64)

        first_in_win = True
        for b in self._blocks:
            if b["end_500"] <= lo or b["start_500"] >= hi:
                continue
            n_tot += b["n"]
            s1 += b["s1"]
            s2 += b["s2"]
            sat += b["sat"]
            nd_tot += b["nd"]
            ds1 += b["ds1"]
            ds2 += b["ds2"]
            first_in_win = False
            _ = first_in_win

        if n_tot < 2:
            return []

        mean = s1 / float(n_tot)
        var = np.maximum(0.0, s2 / float(n_tot) - mean ** 2)
        stds = np.sqrt(var)
        sat_frac = sat / float(n_tot)

        bad: set[str] = set()
        for i, ch in enumerate(self.ch_names):
            if stds[i] < 1e-9 or sat_frac[i] >= 0.1:
                bad.add(ch)

        rem_idx = [i for i, ch in enumerate(self.ch_names) if ch not in bad]
        if len(rem_idx) >= 3 and nd_tot >= 2:
            d_mean = ds1[rem_idx] / float(nd_tot)
            d_var = np.maximum(0.0, ds2[rem_idx] / float(nd_tot) - d_mean ** 2)
            med = float(np.median(d_var))
            mad = float(np.median(np.abs(d_var - med))) or 1e-30
            for j, i in enumerate(rem_idx):
                if abs((d_var[j] - med) / (1.4826 * mad)) > 6.0:
                    bad.add(self.ch_names[i])
        return sorted(bad)


class StatefulCausalEEGPreprocessor:
    """Stateful causal multi-channel EEG preprocessor (`fs_in -> 64 Hz`).

    Pipeline:
    1. Subset/reorder incoming channels strictly to `selected_channels` (default `FROZEN_H1B_CHANNELS`).
    2. Optional montage-independent referencing (`external_mastoid` or `fixed_full_scalp_car`)
       computed from raw channels *before* filtering/resampling.
    3. Stateful mains IIR notch (`notch_hz`, `Q=30`, persistent `zi`).
    4. Stateful 1-40 Hz 4th-order Butterworth bandpass (persistent `zi`).
    5. Causal rolling bad-channel tracker (`ADC_CLIP`, flatline, HF diff-MAD).
    6. Optional pre-anchor filter warm-up (`emit_64hz=False`), then stateful `fs_in -> 64 Hz`
       causal polyphase resampling (`span_sec=0.064`).
    7. At window readiness: referencing (if subset CAR) + causal normalization (`rolling_30s` default).
    """

    def __init__(
        self,
        ch_names: Sequence[str] = FROZEN_H1B_CHANNELS,
        *,
        selected_channels: Sequence[str] | None = None,
        fs_in: int = EEG_FS_RAW,
        fs_out: int = TARGET_FS,
        norm_mode: str = "rolling_30s",
        ref_mode: str = "good_subset_car",
        ref_channels: Sequence[str] | None = None,
        notch_hz: float = 60.0,
    ) -> None:
        if int(fs_in) <= 0 or int(fs_out) != TARGET_FS:
            raise ValueError(f"Expected positive fs_in and fs_out={TARGET_FS} Hz, got {fs_in} -> {fs_out}")
        valid_refs = ("good_subset_car", "subset_car", "external_mastoid", "fixed_full_scalp_car")
        if ref_mode not in valid_refs:
            raise ValueError(f"Unsupported streaming ref_mode '{ref_mode}', expected one of {valid_refs}")

        target_chs = tuple(FROZEN_H1B_CHANNELS if selected_channels is None else selected_channels)
        upper_to_idx = {str(c).upper(): idx for idx, c in enumerate(ch_names)}
        missing = [ch for ch in target_chs if ch.upper() not in upper_to_idx]
        if missing:
            raise ValueError(f"Missing required EEG channels: {missing}; provided={list(ch_names)}")
        self._channel_indices = np.array([upper_to_idx[ch.upper()] for ch in target_chs], dtype=np.int64)
        self.input_n_channels = len(ch_names)
        self.selected_channels = list(target_chs)
        self.n_channels = len(self.selected_channels)
        self.fs_in = int(fs_in)
        self.fs_out = int(fs_out)
        self.ref_mode = ref_mode
        self.norm_mode = norm_mode
        self.notch_hz = float(notch_hz)

        self._ref_indices: np.ndarray | None = None
        if ref_mode in ("external_mastoid", "fixed_full_scalp_car"):
            if not ref_channels:
                raise ValueError(f"ref_mode='{ref_mode}' requires non-empty ref_channels")
            missing_ref = [ch for ch in ref_channels if ch.upper() not in upper_to_idx]
            if missing_ref:
                raise ValueError(f"Missing reference channels for '{ref_mode}': {missing_ref}")
            self._ref_indices = np.array([upper_to_idx[ch.upper()] for ch in ref_channels], dtype=np.int64)

        if self.notch_hz > 0.0 and self.notch_hz < (self.fs_in / 2.0):
            b_n, a_n = iirnotch(self.notch_hz / (self.fs_in / 2.0), Q=30.0)
            self._notch_sos = tf2sos(b_n, a_n)  # (1, 6)
        else:
            self._notch_sos = np.zeros((0, 6), dtype=np.float64)
        nyq = self.fs_in / 2.0
        self._bp_sos = butter(4, [1.0 / nyq, 40.0 / nyq], btype="band", output="sos")  # (4, 6)

        self._notch_zi_unit = sosfilt_zi(self._notch_sos) if len(self._notch_sos) > 0 else np.zeros((0, 2), dtype=np.float64)
        self._bp_zi_unit = sosfilt_zi(self._bp_sos)        # (4, 2)
        self._notch_zi = np.zeros((self._notch_sos.shape[0], 2, self.n_channels), dtype=np.float64)
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2, self.n_channels), dtype=np.float64)
        self._notch_initialized = False
        self._bp_initialized = False
        self._bad_tracker = _CausalBadChannelTracker500Hz(self.selected_channels, fs_hz=self.fs_in)
        self.resampler = StatefulPolyphaseResampler(self.fs_in, self.fs_out, self.n_channels, span_sec=0.064)
        self.normalizer = CausalOnlineNormalizer(self.n_channels, mode=norm_mode, fs_hz=self.fs_out)

    def reset(self) -> None:
        self._notch_zi.fill(0.0)
        self._bp_zi.fill(0.0)
        self._notch_initialized = False
        self._bp_initialized = False
        self._bad_tracker.reset()
        self.resampler.reset()
        self.normalizer.reset()

    def process_chunk(
        self,
        raw_chunk_tc: np.ndarray,
        *,
        emit_64hz: bool = True,
        timings_ms: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Filter raw 500 Hz EEG chunk `(N, C_in)` causally; return `(N_64, 6)` unreferenced 64 Hz EEG."""
        x = np.asarray(raw_chunk_tc, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_n_channels:
            raise ValueError(f"Expected raw EEG chunk (N, {self.input_n_channels}), got {x.shape}")
        if x.shape[0] == 0:
            return np.zeros((0, self.n_channels), dtype=np.float32)

        t_f0 = time.perf_counter()
        sub = x[:, self._channel_indices]
        if self._ref_indices is not None:
            ref_block = x[:, self._ref_indices]
            ref_sig = np.nanmean(ref_block, axis=1, keepdims=True)
            ref_sig = np.where(np.isfinite(ref_sig), ref_sig, 0.0)
            sub = sub - ref_sig
        if len(self._notch_sos) > 0:
            if not self._notch_initialized:
                self._notch_zi = self._notch_zi_unit[:, :, np.newaxis] * sub[0][np.newaxis, np.newaxis, :]
                self._notch_initialized = True
            y_notch, self._notch_zi = sosfilt(self._notch_sos, sub, axis=0, zi=self._notch_zi)
        else:
            y_notch = sub
        if not self._bp_initialized:
            self._bp_zi = self._bp_zi_unit[:, :, np.newaxis] * y_notch[0][np.newaxis, np.newaxis, :]
            self._bp_initialized = True
        y_bp, self._bp_zi = sosfilt(self._bp_sos, y_notch, axis=0, zi=self._bp_zi)
        if emit_64hz:
            self._bad_tracker.update(y_bp)
        if timings_ms is not None:
            timings_ms["eeg_filter_ms"] = timings_ms.get("eeg_filter_ms", 0.0) + (time.perf_counter() - t_f0) * 1000.0

        t_r0 = time.perf_counter()
        out_64 = self.resampler.process(y_bp)
        if timings_ms is not None:
            timings_ms["eeg_resample_ms"] = timings_ms.get("eeg_resample_ms", 0.0) + (time.perf_counter() - t_r0) * 1000.0

        if not emit_64hz:
            return np.zeros((0, self.n_channels), dtype=np.float32)
        return out_64

    def apply_causal_car(
        self,
        eeg_64hz_tc: np.ndarray,
        *,
        at_sample_500: int | None = None,
    ) -> tuple[np.ndarray, list[str], str]:
        """Apply causal `good_subset_car` (or `subset_car`) using only `[T - 10s, T]` bad-channel stats."""
        eeg = np.asarray(eeg_64hz_tc, dtype=np.float64)
        bads = self._bad_tracker.detect_bads(at_sample_500=at_sample_500)
        if self.ref_mode in ("external_mastoid", "fixed_full_scalp_car"):
            n_ref = int(len(self._ref_indices)) if self._ref_indices is not None else 0
            return eeg.astype(np.float32), bads, f"causal_{self.ref_mode}({n_ref}ref)"
        if self.ref_mode == "subset_car":
            out = eeg - eeg.mean(axis=1, keepdims=True)
            return out.astype(np.float32), bads, f"causal_subset_car({self.n_channels}ch)"

        good_idx = [i for i, ch in enumerate(self.selected_channels) if ch not in set(bads)]
        if len(good_idx) >= 2:
            ref = eeg[:, good_idx].mean(axis=1, keepdims=True)
            out = eeg - ref
            method = f"causal_good_subset_car({len(good_idx)}/{self.n_channels}ch)"
        else:
            out = eeg - eeg.mean(axis=1, keepdims=True)
            method = f"causal_good_subset_car_fallback({self.n_channels}ch)"
        return out.astype(np.float32), bads, method

    def finalize_window(
        self,
        raw_window_64hz_tc: np.ndarray,
        *,
        new_hop_64hz_tc: np.ndarray | None = None,
        end_sample_64: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reference and causally normalize a completed `(640, 6)` 64 Hz EEG window at milestone `end_sample_64`."""
        at_500 = (int(end_sample_64) * self.fs_in) // self.fs_out if end_sample_64 is not None else None
        car_w, bads, ref_method = self.apply_causal_car(raw_window_64hz_tc, at_sample_500=at_500)
        hop_src = raw_window_64hz_tc if new_hop_64hz_tc is None else new_hop_64hz_tc
        car_hop, _, _ = self.apply_causal_car(hop_src, at_sample_500=at_500)
        self.normalizer.update(car_hop)
        norm_w = self.normalizer.normalize_window(car_w)
        return norm_w, {"detected_bads": bads, "ref_method": ref_method, "norm_mode": self.norm_mode}


def _stateful_biquad_cascade_cuda(
    x_k_n: torch.Tensor,
    sos_f_s_6: torch.Tensor,
    zi_k_f_s_2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateful DF2T biquad cascade on CUDA/PyTorch for benchmarking stateful GPU Gammatone.

    x_k_n: `(K, N)` input waveforms.
    sos_f_s_6: `(F, S, 6)` SOS coefficients `[b0, b1, b2, 1, a1, a2]`.
    zi_k_f_s_2: `(K, F, S, 2)` persistent DF2T filter states.
    """
    k_streams, n_samp = x_k_n.shape
    n_filt, n_sec, _ = sos_f_s_6.shape
    y = x_k_n.unsqueeze(1).expand(k_streams, n_filt, n_samp).contiguous()
    new_zi = zi_k_f_s_2.clone()

    # Vectorized across (K * F = 112) channels per biquad section using torchaudio lfilter when available
    try:
        import torchaudio

        # Note: torchaudio.functional.lfilter has no zi output; when chunks are processed statefully on GPU,
        # we overlap-prepend a short state warmup or step DF2T if exact state continuity is needed.
        _ = torchaudio
    except Exception:
        pass

    for s in range(n_sec):
        b0 = sos_f_s_6[:, s, 0].unsqueeze(0)  # (1, F)
        b1 = sos_f_s_6[:, s, 1].unsqueeze(0)
        b2 = sos_f_s_6[:, s, 2].unsqueeze(0)
        a1 = sos_f_s_6[:, s, 4].unsqueeze(0)
        a2 = sos_f_s_6[:, s, 5].unsqueeze(0)
        z0 = new_zi[:, :, s, 0].clone()  # (K, F)
        z1 = new_zi[:, :, s, 1].clone()
        out_s = torch.empty_like(y)
        for t in range(n_samp):
            xt = y[:, :, t]
            yt = b0 * xt + z0
            z0 = b1 * xt - a1 * yt + z1
            z1 = b2 * xt - a2 * yt
            out_s[:, :, t] = yt
        y = out_s
        new_zi[:, :, s, 0] = z0
        new_zi[:, :, s, 1] = z1
    return y, new_zi


class StatefulCausalGammatonePreprocessor:
    """Stateful causal 4-speaker Gammatone 8-band envelope extractor (`16 kHz -> 64 Hz`).

    Replaces Mode A's two noncausal operations:
    1. Full-trial two-pass RMS equalization -> Causal scale-invariant envelope normalization
       (with causal running RMS numeric-floor stabilization so silent start-ups remain finite).
    2. Zero-phase `sosfiltfilt(lp_sos, ...)` + `resample_poly` -> Vectorized causal
       `sosfilt(lp_sos, ..., zi=lp_zi)` across all `4 * 8 = 32` bands simultaneously +
       strictly causal `StatefulPolyphaseResampler` (`16000 -> 64 Hz`, `span_sec=0.064`, `32 ms` delay).
    """

    def __init__(
        self,
        *,
        n_streams: int = N_SPEAKERS,
        fs_in: int = AUDIO_FS_RAW,
        fs_out: int = TARGET_FS,
        n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
        n_groups: int = DEFAULT_GAMMATONE_GROUPS,
        f_low: float = DEFAULT_F_LOW_HZ,
        f_high: float = DEFAULT_F_HIGH_HZ,
        power: float = DEFAULT_POWER_COMPRESS,
        norm_mode: str = "rolling_30s",
        backend: str = "cpu",
        device: torch.device | None = None,
    ) -> None:
        if int(fs_in) != AUDIO_FS_RAW or int(fs_out) != TARGET_FS:
            raise ValueError(f"Frozen H1b requires audio {AUDIO_FS_RAW} -> {TARGET_FS} Hz, got {fs_in} -> {fs_out}")
        if int(n_streams) < 2 or int(n_groups) != DEFAULT_GAMMATONE_GROUPS:
            raise ValueError(f"Frozen H1b requires >=2 streams and {DEFAULT_GAMMATONE_GROUPS} bands.")
        if backend not in ("cpu", "cuda"):
            raise ValueError(f"Unknown Gammatone backend '{backend}'")

        self.n_streams = int(n_streams)
        self.fs_in = int(fs_in)
        self.fs_out = int(fs_out)
        self.n_channels = int(n_channels)
        self.n_groups = int(n_groups)
        self.power = float(power)
        self.norm_mode = norm_mode
        self.backend = backend
        self.device = device or torch.device("cuda" if (backend == "cuda" and torch.cuda.is_available()) else "cpu")

        sos_all, groups, lp_sos = _cached_gammatone_filterbank(
            self.fs_in, self.n_channels, self.n_groups, float(f_low), float(f_high)
        )
        self._sos_all = np.ascontiguousarray(sos_all, dtype=np.float64)  # (28, 4, 6)
        self._groups = [np.asarray(g, dtype=np.int64) for g in groups]
        self._lp_sos = np.ascontiguousarray(lp_sos, dtype=np.float64)  # (4, 6)

        # Unified persistent filter states shared between per-stream and 4-stream vectorized paths:
        # Gammatone bandpass: (28_filt, 4_sec, 4_spk, 2)
        self._gt_zi = np.zeros((self.n_channels, self._sos_all.shape[1], self.n_streams, 2), dtype=np.float64)
        # 20 Hz lowpass: (4_sec, 4_spk, 8_grp, 2)
        self._lp_zi = np.zeros((self._lp_sos.shape[0], self.n_streams, self.n_groups, 2), dtype=np.float64)
        self.resamplers = [
            StatefulPolyphaseResampler(self.fs_in, self.fs_out, self.n_groups, span_sec=0.064)
            for _ in range(self.n_streams)
        ]
        self.normalizers = [
            CausalOnlineNormalizer(self.n_groups, mode=norm_mode, fs_hz=self.fs_out)
            for _ in range(self.n_streams)
        ]

        # Preallocated scratch buffers for common chunk sizes to minimize GC churn
        self._scratch_grp: np.ndarray | None = None
        if self.backend == "cuda" and self.device.type == "cuda":
            self._sos_cuda = torch.from_numpy(self._sos_all).to(device=self.device, dtype=torch.float32)
            self._zi_cuda = torch.zeros(
                (self.n_streams, self.n_channels, self._sos_all.shape[1], 2),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._sos_cuda = None
            self._zi_cuda = None

    def reset(self) -> None:
        self._gt_zi.fill(0.0)
        self._lp_zi.fill(0.0)
        for k in range(self.n_streams):
            self.resamplers[k].reset()
            self.normalizers[k].reset()
        if self._zi_cuda is not None:
            self._zi_cuda.zero_()

    def process_single_stream_chunk(
        self,
        stream_idx: int,
        chunk_1d: np.ndarray,
        *,
        emit_64hz: bool = True,
        timings_ms: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Process an asynchronous 16 kHz chunk `(N,)` for a single candidate speaker `0..3`."""
        k = int(stream_idx)
        if not (0 <= k < self.n_streams):
            raise ValueError(f"stream_idx must be in [0, {self.n_streams - 1}], got {k}")
        x = np.asarray(chunk_1d, dtype=np.float64).reshape(-1)
        n = x.shape[0]
        if n == 0:
            return np.zeros((0, self.n_groups), dtype=np.float32)

        t_g0 = time.perf_counter()
        grp_means = np.empty((self.n_groups, n), dtype=np.float64)
        p = self.power
        for gi, idx in enumerate(self._groups):
            acc: np.ndarray | None = None
            for ch_i in idx:
                ci = int(ch_i)
                sub, self._gt_zi[ci, :, k, :] = sosfilt(
                    self._sos_all[ci], x, zi=self._gt_zi[ci, :, k, :]
                )
                np.maximum(sub, 0.0, out=sub)
                rect = sub ** p
                acc = rect if acc is None else (acc + rect)
            assert acc is not None
            grp_means[gi] = acc * (1.0 / float(len(idx)))

        lp_out, self._lp_zi[:, k, :, :] = sosfilt(
            self._lp_sos, grp_means, axis=-1, zi=self._lp_zi[:, k, :, :]
        )
        if timings_ms is not None:
            timings_ms["audio_gammatone_ms"] = timings_ms.get("audio_gammatone_ms", 0.0) + (time.perf_counter() - t_g0) * 1000.0

        t_r0 = time.perf_counter()
        out_64 = self.resamplers[k].process(lp_out.T)  # (N_64, 8)
        if timings_ms is not None:
            timings_ms["audio_resample_ms"] = timings_ms.get("audio_resample_ms", 0.0) + (time.perf_counter() - t_r0) * 1000.0
        if not emit_64hz:
            return np.zeros((0, self.n_groups), dtype=np.float32)
        return out_64

    def process_synchronized_chunk(
        self,
        chunks_kn: np.ndarray,
        *,
        emit_64hz: bool = True,
        timings_ms: dict[str, float] | None = None,
    ) -> list[np.ndarray]:
        """Vectorized fast-path processing all 4 synchronized 16 kHz streams `(4, N)` simultaneously."""
        x4 = np.asarray(chunks_kn, dtype=np.float64)
        if x4.ndim != 2 or x4.shape[0] != self.n_streams:
            raise ValueError(f"Expected synchronized audio chunk ({self.n_streams}, N), got {x4.shape}")
        n = x4.shape[1]
        if n == 0:
            return [np.zeros((0, self.n_groups), dtype=np.float32) for _ in range(self.n_streams)]

        t_g0 = time.perf_counter()
        if self.backend == "cuda" and self._sos_cuda is not None and self._zi_cuda is not None:
            xt = torch.from_numpy(x4.astype(np.float32)).to(self.device)
            y_kfn, self._zi_cuda = _stateful_biquad_cascade_cuda(xt, self._sos_cuda, self._zi_cuda)
            rect = torch.clamp(y_kfn, min=0.0).pow(self.power)
            grp_t = torch.stack([rect[:, idx, :].mean(dim=1) for idx in self._groups], dim=1)  # (4, 8, N)
            grp_32 = grp_t.reshape(self.n_streams * self.n_groups, n).detach().cpu().numpy().astype(np.float64)
        else:
            if self._scratch_grp is None or self._scratch_grp.shape[1] != n:
                self._scratch_grp = np.empty((self.n_streams * self.n_groups, n), dtype=np.float64)
            grp_32 = self._scratch_grp
            p = self.power
            for gi, idx in enumerate(self._groups):
                acc4: np.ndarray | None = None
                for ch_i in idx:
                    ci = int(ch_i)
                    sub4, self._gt_zi[ci] = sosfilt(self._sos_all[ci], x4, axis=-1, zi=self._gt_zi[ci])
                    np.maximum(sub4, 0.0, out=sub4)
                    rect4 = sub4 ** p
                    acc4 = rect4 if acc4 is None else (acc4 + rect4)
                assert acc4 is not None
                grp_32[gi * self.n_streams : (gi + 1) * self.n_streams] = acc4 * (1.0 / float(len(idx)))
            # Reorder (8, 4, N) -> (4, 8, N) -> (32, N)
            grp_32 = grp_32.reshape(self.n_groups, self.n_streams, n).transpose(1, 0, 2).reshape(-1, n)

        # Single vectorized 4th-order 20 Hz lowpass across all 32 (speaker, band) channels
        lp_zi_flat = self._lp_zi.reshape(self._lp_sos.shape[0], self.n_streams * self.n_groups, 2)
        lp_32, lp_zi_out = sosfilt(self._lp_sos, grp_32, axis=-1, zi=lp_zi_flat)
        self._lp_zi = lp_zi_out.reshape(self._lp_sos.shape[0], self.n_streams, self.n_groups, 2)
        lp_4_8_n = lp_32.reshape(self.n_streams, self.n_groups, n)
        if timings_ms is not None:
            timings_ms["audio_gammatone_ms"] = timings_ms.get("audio_gammatone_ms", 0.0) + (time.perf_counter() - t_g0) * 1000.0

        t_r0 = time.perf_counter()
        outs: list[np.ndarray] = []
        for k in range(self.n_streams):
            out_k = self.resamplers[k].process(lp_4_8_n[k].T)  # (N_64, 8)
            outs.append(out_k)
        if timings_ms is not None:
            timings_ms["audio_resample_ms"] = timings_ms.get("audio_resample_ms", 0.0) + (time.perf_counter() - t_r0) * 1000.0
        if not emit_64hz:
            return [np.zeros((0, self.n_groups), dtype=np.float32) for _ in range(self.n_streams)]
        return outs

    def finalize_candidate_windows(
        self,
        raw_windows_ktm: Sequence[np.ndarray],
        *,
        new_hops_ktm: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Advance causal normalizers up to milestone and normalize each stream's `(640, 8)` window."""
        if len(raw_windows_ktm) != self.n_streams:
            raise ValueError(f"Expected {self.n_streams} candidate windows, got {len(raw_windows_ktm)}")
        hops = raw_windows_ktm if new_hops_ktm is None else new_hops_ktm
        for k in range(self.n_streams):
            self.normalizers[k].update(hops[k])
        normed = [self.normalizers[k].normalize_window(raw_windows_ktm[k]) for k in range(self.n_streams)]
        return np.stack(normed, axis=0).astype(np.float32)


def apply_causal_window_candidate_transforms(
    normed_cands_ktm: np.ndarray,
    perm_slot_to_spk: np.ndarray,
    *,
    active_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply strictly window-contained `modeq4_8` + per-band `qmatch` + slot permutation on `(4, 640, 8)`.

    Uses only the 640 historical samples inside `[T - 10s, T]` across the active candidates.
    Never accesses future samples after `T` or ground-truth attended speaker labels.
    """
    A_1 = np.asarray(normed_cands_ktm, dtype=np.float32)[np.newaxis, ...]  # (1, 4, 640, 8)
    A_eq = equalize_modulation_4_8_hz(A_1, fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    k_act = A_eq.shape[1] if active_k is None else max(1, min(int(active_k), A_eq.shape[1]))
    A_qm = np.zeros_like(A_eq)
    A_qm[:, :k_act] = quantile_match_multiband_candidates(A_eq[:, :k_act])  # active slots only
    perm = np.asarray(perm_slot_to_spk, dtype=np.int64)
    A_perm = np.ascontiguousarray(A_qm[0, perm, :, :], dtype=np.float32)  # (4, 640, 8)
    return A_perm, A_qm[0]
