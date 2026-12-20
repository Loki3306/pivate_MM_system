"""Strictly causal, unsupervised online subject calibration for 6-ch 64 Hz Ear-EEG and Gaze/IMU.

Provides:
1. `CausalSubjectCalibrator`: stateful chunk-by-chunk causal EEG mean & SPD covariance
   whitening (`(eeg_tc - mu) @ W` with symmetric inverse square root `W` blended from
   identity `I` during warmup), exact zero-EEG neutrality, causal gaze azimuth/elevation
   offset centering (`update_gaze_bias`, `center_gaze`), and causal stationary gyro bias
   tracking (`update_gyro_bias`).
2. `causal_whiten_batch_64hz`: vectorized offline batch helper over `(N, T, 6)` arrays
   with zero cross-trial or future leakage, numerically matching `CausalSubjectCalibrator`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _is_torch_tensor(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def _to_numpy_f64(x: Any) -> tuple[np.ndarray, bool, torch.device | None]:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy(), True, x.device
    return np.asarray(x, dtype=np.float64), False, None


def _restore_type(arr_f32: np.ndarray, is_torch: bool, device: torch.device | None) -> np.ndarray | torch.Tensor:
    if is_torch:
        return torch.from_numpy(arr_f32).to(device=device, dtype=torch.float32)
    return arr_f32


class CausalSubjectCalibrator:
    """Strictly causal online subject calibrator for 6-ch 64 Hz EEG, gaze, and gyro."""

    def __init__(
        self,
        n_channels: int = 6,
        ema_alpha: float = 0.08,
        warmup_samples: int = 128,
        ridge_eps: float = 1e-2,
        gaze_ema_alpha: float = 0.05,
        gaze_motion_thresh_dps: float = 5.0,
        gyro_ema_alpha: float = 0.05,
    ) -> None:
        if int(n_channels) < 1:
            raise ValueError(f"n_channels must be >= 1, got {n_channels}")
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if int(warmup_samples) < 0:
            raise ValueError(f"warmup_samples must be >= 0, got {warmup_samples}")
        if float(ridge_eps) <= 0.0:
            raise ValueError(f"ridge_eps must be > 0, got {ridge_eps}")
        if not (0.0 < float(gaze_ema_alpha) <= 1.0):
            raise ValueError(f"gaze_ema_alpha must be in (0, 1], got {gaze_ema_alpha}")
        if float(gaze_motion_thresh_dps) < 0.0:
            raise ValueError(f"gaze_motion_thresh_dps must be >= 0, got {gaze_motion_thresh_dps}")
        if not (0.0 < float(gyro_ema_alpha) <= 1.0):
            raise ValueError(f"gyro_ema_alpha must be in (0, 1], got {gyro_ema_alpha}")

        self.n_channels = int(n_channels)
        self.ema_alpha = float(ema_alpha)
        self.warmup_samples = int(warmup_samples)
        self.ridge_eps = float(ridge_eps)
        self.gaze_ema_alpha = float(gaze_ema_alpha)
        self.gaze_motion_thresh_dps = float(gaze_motion_thresh_dps)
        self.gyro_ema_alpha = float(gyro_ema_alpha)

        self._eye = np.eye(self.n_channels, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Reset all causal EEG, gaze, and gyro calibration states."""
        self.mu = np.zeros((self.n_channels,), dtype=np.float64)
        self.cov = np.eye(self.n_channels, dtype=np.float64)
        self._eeg_initialized = False
        self._n_eeg_samples = 0

        self.gaze_bias_az = 0.0
        self.gaze_bias_el = 0.0
        self._gaze_initialized = False
        self._n_gaze_samples = 0

        self.gyro_bias_dps = np.zeros((3,), dtype=np.float64)
        self._gyro_initialized = False
        self._n_gyro_samples = 0

    @property
    def n_eeg_samples(self) -> int:
        return self._n_eeg_samples

    @property
    def gaze_bias(self) -> np.ndarray:
        return np.array([self.gaze_bias_az, self.gaze_bias_el], dtype=np.float64)

    @property
    def gyro_bias(self) -> np.ndarray:
        return self.gyro_bias_dps.copy()

    def _compute_whitening_matrix(self) -> np.ndarray:
        """Compute warmup-blended symmetric inverse square root `W` from causal `cov`."""
        cov_sym = 0.5 * (self.cov + self.cov.T)
        lam, V = np.linalg.eigh(cov_sym)
        lam_clamped = np.maximum(lam, self.ridge_eps)
        inv_sqrt = 1.0 / np.sqrt(lam_clamped)
        W_raw = (V * inv_sqrt[None, :]) @ V.T
        W_raw = 0.5 * (W_raw + W_raw.T)

        if self.warmup_samples > 0:
            blend = min(1.0, float(self._n_eeg_samples) / float(self.warmup_samples))
        else:
            blend = 1.0
        return (1.0 - blend) * self._eye + blend * W_raw

    def whiten_eeg_chunk(self, eeg_tc: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Causally update EEG stats and whiten a `(T_chunk, C)` 64 Hz EEG chunk."""
        x, is_torch, device = _to_numpy_f64(eeg_tc)
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected 2D EEG chunk of shape (T, {self.n_channels}), got {x.shape}")

        L = int(x.shape[0])
        if L == 0:
            return _restore_type(np.zeros((0, self.n_channels), dtype=np.float32), is_torch, device)

        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # Exact zero-EEG neutrality: zero chunks keep exact zeros without corrupting stats.
        if float(np.linalg.norm(x)) == 0.0:
            return _restore_type(np.zeros((L, self.n_channels), dtype=np.float32), is_torch, device)

        chunk_mean = np.mean(x, axis=0)
        if not self._eeg_initialized:
            self.mu = chunk_mean.copy()
            xc = x - self.mu[None, :]
            chunk_cov = (xc.T @ xc) / float(L)
            # Tiny 1e-12 jitter keeps self.cov strictly SPD even when L < n_channels.
            self.cov = 0.5 * (chunk_cov + chunk_cov.T) + 1e-12 * self._eye
            self._eeg_initialized = True
        else:
            a = self.ema_alpha
            self.mu = (1.0 - a) * self.mu + a * chunk_mean
            xc = x - self.mu[None, :]
            chunk_cov = (xc.T @ xc) / float(L)
            cov_next = (1.0 - a) * self.cov + a * chunk_cov
            self.cov = 0.5 * (cov_next + cov_next.T)

        self._n_eeg_samples += L
        W = self._compute_whitening_matrix()
        out = xc @ W

        # Sample-level zero-EEG neutrality for partially zero-padded chunks.
        zero_rows = ~np.any(x != 0.0, axis=1)
        if np.any(zero_rows):
            out[zero_rows] = 0.0

        return _restore_type(out.astype(np.float32), is_torch, device)

    def calibrate_trial_causal(
        self,
        eeg_btc_or_tc: np.ndarray | torch.Tensor,
        chunk_len: int = 32,
    ) -> np.ndarray | torch.Tensor:
        """Causally calibrate a `(T, C)` trial or `(B, T, C)` batch in `chunk_len` chunks.

        Matches streaming `whiten_eeg_chunk` exactly (`max |diff| < 1e-5`) with zero
        cross-trial or future leakage.
        """
        c_len = int(chunk_len)
        if c_len < 1:
            raise ValueError(f"chunk_len must be >= 1, got {chunk_len}")

        x, is_torch, device = _to_numpy_f64(eeg_btc_or_tc)
        if x.ndim == 2:
            if x.shape[1] != self.n_channels:
                raise ValueError(f"Expected shape (T, {self.n_channels}), got {x.shape}")
            T = int(x.shape[0])
            self.reset()
            if T == 0:
                return _restore_type(np.zeros((0, self.n_channels), dtype=np.float32), is_torch, device)
            chunks = [self.whiten_eeg_chunk(x[s : s + c_len]) for s in range(0, T, c_len)]
            out = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            return _restore_type(out, is_torch, device)

        if x.ndim == 3:
            if x.shape[2] != self.n_channels:
                raise ValueError(f"Expected shape (B, T, {self.n_channels}), got {x.shape}")
            B, T, _ = x.shape
            if B == 0 or T == 0:
                return _restore_type(np.zeros((B, T, self.n_channels), dtype=np.float32), is_torch, device)
            out = np.empty((B, T, self.n_channels), dtype=np.float32)
            helper = CausalSubjectCalibrator(
                n_channels=self.n_channels,
                ema_alpha=self.ema_alpha,
                warmup_samples=self.warmup_samples,
                ridge_eps=self.ridge_eps,
                gaze_ema_alpha=self.gaze_ema_alpha,
                gaze_motion_thresh_dps=self.gaze_motion_thresh_dps,
                gyro_ema_alpha=self.gyro_ema_alpha,
            )
            for b in range(B):
                helper.reset()
                for s in range(0, T, c_len):
                    e = min(T, s + c_len)
                    out[b, s:e, :] = helper.whiten_eeg_chunk(x[b, s:e, :])
            return _restore_type(out, is_torch, device)

        raise ValueError(f"Expected 2D (T, C) or 3D (B, T, C) EEG, got shape {x.shape}")

    def update_gaze_bias(
        self,
        az: float | np.ndarray | torch.Tensor,
        el: float | np.ndarray | torch.Tensor,
        valid: bool | np.ndarray | torch.Tensor = True,
        motion_dps: float | np.ndarray | torch.Tensor = 0.0,
    ) -> tuple[float, float]:
        """Causally update gaze azimuth/elevation offset when valid and head/gaze motion is low."""
        az_np, _, _ = _to_numpy_f64(az)
        el_np, _, _ = _to_numpy_f64(el)
        az_flat = az_np.reshape(-1)
        el_flat = np.broadcast_to(el_np, az_np.shape).reshape(-1)

        if isinstance(valid, torch.Tensor):
            val_np = valid.detach().cpu().numpy().astype(bool)
        else:
            val_np = np.asarray(valid, dtype=bool)
        val_flat = np.broadcast_to(val_np, az_np.shape).reshape(-1)

        mot_np, _, _ = _to_numpy_f64(motion_dps)
        mot_flat = np.broadcast_to(mot_np, az_np.shape).reshape(-1)

        keep = (
            val_flat
            & np.isfinite(az_flat)
            & np.isfinite(el_flat)
            & np.isfinite(mot_flat)
            & (np.abs(mot_flat) <= self.gaze_motion_thresh_dps)
        )
        if np.any(keep):
            az_mean = float(np.mean(az_flat[keep]))
            el_mean = float(np.mean(el_flat[keep]))
            if not self._gaze_initialized:
                self.gaze_bias_az = az_mean
                self.gaze_bias_el = el_mean
                self._gaze_initialized = True
            else:
                a = self.gaze_ema_alpha
                self.gaze_bias_az = (1.0 - a) * self.gaze_bias_az + a * az_mean
                self.gaze_bias_el = (1.0 - a) * self.gaze_bias_el + a * el_mean
            self._n_gaze_samples += int(np.sum(keep))

        return (self.gaze_bias_az, self.gaze_bias_el)

    def center_gaze(
        self,
        az: float | np.ndarray | torch.Tensor,
        el: float | np.ndarray | torch.Tensor,
    ) -> tuple[Any, Any]:
        """Subtract tracked causal gaze bias from `(az, el)`."""
        if np.isscalar(az) and np.isscalar(el):
            return (float(az) - self.gaze_bias_az, float(el) - self.gaze_bias_el)
        if isinstance(az, torch.Tensor) or isinstance(el, torch.Tensor):
            az_t = az if isinstance(az, torch.Tensor) else torch.as_tensor(az)
            el_t = el if isinstance(el, torch.Tensor) else torch.as_tensor(el, device=az_t.device)
            return (az_t - self.gaze_bias_az, el_t - self.gaze_bias_el)
        return (np.asarray(az) - self.gaze_bias_az, np.asarray(el) - self.gaze_bias_el)

    def update_gyro_bias(
        self,
        gyro_dps: np.ndarray | torch.Tensor,
        is_stationary: bool | np.ndarray | torch.Tensor = True,
    ) -> np.ndarray:
        """Causally update 3-axis gyroscope bias (deg/s) during stationary intervals."""
        g_np, _, _ = _to_numpy_f64(gyro_dps)
        if g_np.ndim == 1:
            if g_np.shape[0] != 3:
                raise ValueError(f"Expected 3-axis gyro sample (3,), got {g_np.shape}")
            g_2d = g_np[None, :]
        elif g_np.ndim == 2 and g_np.shape[1] == 3:
            g_2d = g_np
        else:
            raise ValueError(f"Expected gyro_dps shape (3,) or (T, 3), got {g_np.shape}")

        if isinstance(is_stationary, torch.Tensor):
            stat_np = is_stationary.detach().cpu().numpy().astype(bool)
        else:
            stat_np = np.asarray(is_stationary, dtype=bool)
        stat_flat = np.broadcast_to(stat_np, (g_2d.shape[0],))

        keep = stat_flat & np.all(np.isfinite(g_2d), axis=1)
        if np.any(keep):
            g_mean = np.mean(g_2d[keep], axis=0)
            if not self._gyro_initialized:
                self.gyro_bias_dps = g_mean.copy()
                self._gyro_initialized = True
            else:
                a = self.gyro_ema_alpha
                self.gyro_bias_dps = (1.0 - a) * self.gyro_bias_dps + a * g_mean
            self._n_gyro_samples += int(np.sum(keep))

        return self.gyro_bias_dps.copy()

    def center_gyro(self, gyro_dps: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Subtract tracked stationary gyroscope bias from `gyro_dps`."""
        if isinstance(gyro_dps, torch.Tensor):
            bias_t = torch.as_tensor(self.gyro_bias_dps, device=gyro_dps.device, dtype=gyro_dps.dtype)
            return gyro_dps - bias_t
        return np.asarray(gyro_dps) - self.gyro_bias_dps


def causal_whiten_batch_64hz(
    eeg_btc: np.ndarray | torch.Tensor,
    chunk_len: int = 32,
    ema_alpha: float = 0.08,
    ridge_eps: float = 1e-2,
    warmup_chunks: int = 4,
) -> np.ndarray | torch.Tensor:
    """Vectorized offline causal whitening over `(N, T, 6)` EEG trials.

    Each trial `n` maintains independent causal running statistics across chunks of
    length `chunk_len` with zero cross-trial leakage and zero future leakage, matching
    `CausalSubjectCalibrator` (`max |diff| < 1e-5`).
    """
    c_len = int(chunk_len)
    if c_len < 1:
        raise ValueError(f"chunk_len must be >= 1, got {chunk_len}")
    alpha = float(ema_alpha)
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
    ridge = float(ridge_eps)
    if ridge <= 0.0:
        raise ValueError(f"ridge_eps must be > 0, got {ridge_eps}")
    w_chunks = int(warmup_chunks)
    if w_chunks < 0:
        raise ValueError(f"warmup_chunks must be >= 0, got {warmup_chunks}")

    x, is_torch, device = _to_numpy_f64(eeg_btc)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D EEG batch (N, T, C), got shape {x.shape}")

    N, T, C = x.shape
    if N == 0 or T == 0:
        return _restore_type(np.zeros((N, T, C), dtype=np.float32), is_torch, device)

    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    out = np.zeros((N, T, C), dtype=np.float32)
    eye = np.eye(C, dtype=np.float64)
    mu = np.zeros((N, C), dtype=np.float64)
    cov = np.broadcast_to(eye, (N, C, C)).copy()
    initialized = np.zeros((N,), dtype=bool)
    n_samples = np.zeros((N,), dtype=np.int64)
    warmup_samples = w_chunks * c_len

    for start in range(0, T, c_len):
        end = min(T, start + c_len)
        L = end - start
        x_c = x[:, start:end, :]  # (N, L, C)

        is_nz = np.any(x_c != 0.0, axis=(1, 2))
        if not np.any(is_nz):
            continue

        chunk_mean = np.mean(x_c, axis=1)  # (N, C)
        first_nz = is_nz & (~initialized)
        subseq_nz = is_nz & initialized

        if np.any(first_nz):
            mu[first_nz] = chunk_mean[first_nz]
        if np.any(subseq_nz):
            mu[subseq_nz] = (1.0 - alpha) * mu[subseq_nz] + alpha * chunk_mean[subseq_nz]

        xc = x_c - mu[:, None, :]  # (N, L, C)
        chunk_cov = np.einsum("nti,ntj->nij", xc, xc) / float(L)
        chunk_cov = 0.5 * (chunk_cov + np.swapaxes(chunk_cov, -1, -2))

        if np.any(first_nz):
            cov[first_nz] = chunk_cov[first_nz] + 1e-12 * eye[None, :, :]
        if np.any(subseq_nz):
            cov_next = (1.0 - alpha) * cov[subseq_nz] + alpha * chunk_cov[subseq_nz]
            cov[subseq_nz] = 0.5 * (cov_next + np.swapaxes(cov_next, -1, -2))

        initialized |= is_nz
        n_samples[is_nz] += L

        idx_nz = np.flatnonzero(is_nz)
        cov_nz = 0.5 * (cov[idx_nz] + np.swapaxes(cov[idx_nz], -1, -2))
        lam, V = np.linalg.eigh(cov_nz)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(lam, ridge))
        W_raw = np.einsum("nij,nj,nkj->nik", V, inv_sqrt, V)
        W_raw = 0.5 * (W_raw + np.swapaxes(W_raw, -1, -2))

        if warmup_samples > 0:
            blend = np.minimum(1.0, n_samples[idx_nz].astype(np.float64) / float(warmup_samples))[:, None, None]
        else:
            blend = np.ones((len(idx_nz), 1, 1), dtype=np.float64)
        W_nz = (1.0 - blend) * eye[None, :, :] + blend * W_raw

        out_nz = np.einsum("nti,nij->ntj", xc[idx_nz], W_nz)
        zero_rows = ~np.any(x_c[idx_nz] != 0.0, axis=2)
        if np.any(zero_rows):
            out_nz[zero_rows] = 0.0

        out[idx_nz, start:end, :] = out_nz.astype(np.float32)

    return _restore_type(out, is_torch, device)


class OnlineSpatialDipoleAdapter:
    """Strictly causal per-user spatial dipole centering & Gaze-Anchored RLS adapter.

    Designed for unseen-user (`LOSO`) adaptation during wearable use:
      1. Stage 1A (Unsupervised `d_LR` resting-asymmetry centering): maintains a causal
         trailing EMA `mu_d` updated on clean hops (`sqi >= min_sqi`) and subtracts it
         BEFORE predicting the current hop, eliminating static ear-contact/hemispheric offsets.
      2. Stage 1B (Gaze-Anchored or Self-Anchored Regularized RLS): updates `w_user` toward
         user-specific ear dipole geometry `(S_xx + rho*I) w = s_xy + rho*w_pop` only on
         high-confidence anchor hops (`anchor_weight > 0` and `sqi >= min_sqi`), shrinking
         safely toward frozen population weights `w_pop`.

    Enforces exact `d_lr == 0 -> lat_scalar == 0.0` neutrality and zero future leakage.
    """

    def __init__(
        self,
        d_dim: int = 16,
        pop_weight: np.ndarray | None = None,
        *,
        center_ema_alpha: float = 0.03,
        center_warmup_hops: int = 8,
        rls_forgetting: float = 0.992,
        prior_precision: float = 12.0,
        min_sqi: float = 0.45,
        target_scale: float | None = None,
        max_norm_ratio: float = 1.6,
    ) -> None:
        self.d_dim = int(d_dim)
        if self.d_dim < 1:
            raise ValueError(f"d_dim must be >= 1, got {d_dim}")
        self.center_ema_alpha = float(np.clip(center_ema_alpha, 1e-4, 1.0))
        self.center_warmup_hops = max(0, int(center_warmup_hops))
        self.rls_forgetting = float(np.clip(rls_forgetting, 0.5, 1.0))
        self.prior_precision = float(max(1e-3, prior_precision))
        self.min_sqi = float(np.clip(min_sqi, 0.0, 1.0))
        self.max_norm_ratio = float(max(1.0, max_norm_ratio))

        if pop_weight is None:
            self.w_pop = np.zeros((self.d_dim,), dtype=np.float64)
        else:
            w = np.asarray(pop_weight, dtype=np.float64).reshape(-1)
            if w.shape != (self.d_dim,):
                raise ValueError(f"Expected pop_weight shape ({self.d_dim},), got {w.shape}")
            self.w_pop = w.copy()

        pop_norm = float(np.linalg.norm(self.w_pop))
        self.target_scale = float(target_scale) if target_scale is not None else max(0.75, pop_norm)
        self._eye = np.eye(self.d_dim, dtype=np.float64)
        self.reset()

    def reset(self, pop_weight: np.ndarray | None = None) -> None:
        """Reset causal `mu_d` and RLS adapter back to population prior `w_pop`."""
        if pop_weight is not None:
            w = np.asarray(pop_weight, dtype=np.float64).reshape(-1)
            if w.shape != (self.d_dim,):
                raise ValueError(f"Expected pop_weight shape ({self.d_dim},), got {w.shape}")
            self.w_pop = w.copy()
        self.mu_d = np.zeros((self.d_dim,), dtype=np.float64)
        self._center_updates = 0
        self.S_xx = np.zeros((self.d_dim, self.d_dim), dtype=np.float64)
        self.s_xy = np.zeros((self.d_dim,), dtype=np.float64)
        self.w_user = self.w_pop.copy()
        self.n_anchor_updates = 0

    def step(
        self,
        d_lr_t: np.ndarray | torch.Tensor,
        *,
        sin_az_target: float | None = None,
        anchor_weight: float = 0.0,
        sqi: float = 1.0,
        center_dipole: bool = True,
        adapt_weights: bool = True,
    ) -> dict[str, Any]:
        """Predict first (strictly causal), then update centering and RLS spatial weights."""
        d_np, _, _ = _to_numpy_f64(d_lr_t)
        d_vec = np.nan_to_num(d_np.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if d_vec.shape != (self.d_dim,):
            raise ValueError(f"Expected d_lr shape ({self.d_dim},), got {d_vec.shape}")

        if float(np.linalg.norm(d_vec)) == 0.0:
            return {
                "lat_scalar": 0.0,
                "d_centered": np.zeros((self.d_dim,), dtype=np.float32),
                "updated_anchor": False,
            }

        blend = (
            min(1.0, float(self._center_updates) / float(self.center_warmup_hops))
            if self.center_warmup_hops > 0
            else (1.0 if self._center_updates > 0 else 0.0)
        )
        d_centered = d_vec - (blend * self.mu_d if center_dipole else 0.0)
        lat_scalar = float(np.dot(d_centered, self.w_user))

        sqi_val = float(sqi) if np.isfinite(sqi) else 0.0
        if center_dipole and sqi_val >= self.min_sqi:
            if self._center_updates == 0:
                self.mu_d = d_vec.copy()
            else:
                a = self.center_ema_alpha
                self.mu_d = (1.0 - a) * self.mu_d + a * d_vec
            self._center_updates += 1

        updated_anchor = False
        aw = float(anchor_weight) if np.isfinite(anchor_weight) else 0.0
        if adapt_weights and sin_az_target is not None and aw > 0.0 and sqi_val >= self.min_sqi and np.isfinite(sin_az_target):
            w_eff = aw * sqi_val
            y_tgt = float(sin_az_target) * self.target_scale
            self.S_xx = self.rls_forgetting * self.S_xx + w_eff * np.outer(d_centered, d_centered)
            self.s_xy = self.rls_forgetting * self.s_xy + w_eff * d_centered * y_tgt
            lhs = self.S_xx + self.prior_precision * self._eye
            rhs = self.s_xy + self.prior_precision * self.w_pop
            w_new = np.linalg.solve(lhs, rhs)
            max_norm = self.max_norm_ratio * max(1.0, float(np.linalg.norm(self.w_pop)))
            n_w = float(np.linalg.norm(w_new))
            if n_w > max_norm:
                w_new = w_new * (max_norm / n_w)
            self.w_user = w_new
            self.n_anchor_updates += 1
            updated_anchor = True

        return {
            "lat_scalar": lat_scalar,
            "d_centered": d_centered.astype(np.float32),
            "updated_anchor": updated_anchor,
        }


def run_causal_dipole_adaptation_session(
    d_lr_ntd: np.ndarray,
    cand_az_rad_ntk: np.ndarray,
    *,
    pop_weight: np.ndarray,
    sqi_nt: np.ndarray | None = None,
    anchor_az_nt: np.ndarray | None = None,
    anchor_weight_nt: np.ndarray | None = None,
    center_dipole: bool = True,
    adapt_weights: bool = True,
    center_ema_alpha: float = 0.03,
    rls_forgetting: float = 0.992,
    prior_precision: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly chronological causal spatial adaptation over a subject's trials `(N, T_hops, D)`.

    Trials are processed strictly in order `0 .. N-1` and hops `0 .. T_hops-1`, mimicking
    continuous wearable headset use across one unseen user's session while preserving exact
    zero-input neutrality (`d_lr == 0 -> s_lat == 0.0`).

    Returns `(s_lat_ntk, lat_scalar_nt)`.
    """
    d_arr = np.asarray(d_lr_ntd, dtype=np.float64)
    n_tr, n_hops, d_dim = d_arr.shape
    az_arr = np.asarray(cand_az_rad_ntk, dtype=np.float64)
    k_cand = az_arr.shape[-1]

    adapter = OnlineSpatialDipoleAdapter(
        d_dim=d_dim,
        pop_weight=pop_weight,
        center_ema_alpha=center_ema_alpha,
        rls_forgetting=rls_forgetting,
        prior_precision=prior_precision,
    )
    lat_scalar = np.zeros((n_tr, n_hops), dtype=np.float32)
    s_lat = np.zeros((n_tr, n_hops, k_cand), dtype=np.float32)

    for ni in range(n_tr):
        for ti in range(n_hops):
            sqi_v = 1.0 if sqi_nt is None else float(sqi_nt[ni, ti])
            az_t = None if anchor_az_nt is None else float(anchor_az_nt[ni, ti])
            aw_t = 0.0 if anchor_weight_nt is None else float(anchor_weight_nt[ni, ti])
            res = adapter.step(
                d_arr[ni, ti],
                sin_az_target=az_t,
                anchor_weight=aw_t,
                sqi=sqi_v,
                center_dipole=center_dipole,
                adapt_weights=adapt_weights,
            )
            ls = float(res["lat_scalar"])
            lat_scalar[ni, ti] = ls
            if abs(ls) > 0.0:
                az_k = az_arr[ni, ti] if az_arr.ndim == 3 else (az_arr[ni] if az_arr.ndim == 2 else az_arr)
                raw_k = ls * np.sin(az_k)
                s_lat[ni, ti] = (raw_k - np.mean(raw_k)).astype(np.float32)

    return s_lat, lat_scalar


__all__ = [
    "CausalSubjectCalibrator",
    "OnlineSpatialDipoleAdapter",
    "causal_whiten_batch_64hz",
    "run_causal_dipole_adaptation_session",
]
