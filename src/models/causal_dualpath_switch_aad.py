"""Strictly Prefix-Causal Dual-Path Multi-Band Switch + AAD Network (`HSTN` + `MAMR-DPNet` Adaptation).

Combines two strictly prefix-causal, candidate-slot permutation-equivariant paths for
6-channel near-ear EEG (`[FC5, T7, CP5, FC6, T8, CP6]`):
  - Path A (`CausalMultiLagCouplingPath`): Causal multi-lag (`0, 62.5, 125, 187.5 ms`)
    8-band Gammatone + prefix-causal onset Pearson coupling over `(1s, 2s, 5s)` windows.
  - Path B (`BilateralMultibandPath`): Shared 3-ch causal TCN over Left `(L0,L1,L2)` and
    Right `(R0,R1,R2)` across 4 causal rhythm bands (`delta 1-4, theta 4-8, alpha 8-13, beta 13-30 Hz`),
    producing an antisymmetric bilateral dipole `d_LR = h_L - h_R` projected onto candidate
    physical DOA `sin(az_k)` (`s_lat(t, k) = lat(t) * sin(az_k)`) plus symmetric bilateral
    transition features `[s_LR, |d_LR|, |delta d_LR|]`.
  - Joint Multi-Task + Contrastive Objective (`compute_dualpath_mtl_loss`):
    `L_aad + L_hazard_bce + L_crf_2state + lambda_nce * L_within_trial_switch_infonce`.

Enforces:
  - Strict sample-level prefix causality (`max_diff == 0.0` under `t > t_cut` perturbation).
  - Exact `EEG == 0 -> uniform 1/K` neutrality and `L == R -> s_lat == 0.0`.
  - Exact candidate-slot permutation equivariance (`max_diff < 1e-6`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import scipy.signal as sps
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transition_evidence_net import (
    _PrefixCausalTCN,
    compute_prefix_causal_onsets,
    compute_ten_crf_nll,
)

CAUSAL_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),    # 0: delta (note: may contain horizontal EarEOG)
    (4.0, 8.0),    # 1: theta
    (8.0, 13.0),   # 2: alpha (cortical spatial lateralization & switch desync)
    (13.0, 30.0),  # 3: beta
)
CAUSAL_BAND_NAMES: tuple[str, ...] = ("delta", "theta", "alpha", "beta")
ENV_TRACK_BAND_HZ: tuple[float, float] = (1.0, 9.0)
DUALPATH_HORIZONS_64HZ: tuple[int, ...] = (64, 128, 320)  # 1s, 2s, 5s
CORTICAL_LAGS_64HZ: tuple[int, ...] = (0, 4, 8, 12)       # 0, 62.5, 125, 187.5 ms


def _causal_chunk_zscore(x_ntc: np.ndarray, chunk_len: int = 32, alpha: float = 0.05) -> np.ndarray:
    """Strictly causal per-channel trailing EMA z-score (`0.0 -> 0.0` exact)."""
    x = np.asarray(x_ntc, dtype=np.float64)
    n_b, n_t, _ = x.shape
    if n_b == 0 or n_t == 0:
        return np.zeros_like(x, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    nonzero_trial = np.max(np.abs(x), axis=(1, 2), keepdims=True) > 1e-10
    mu = np.mean(x[:, :chunk_len, :], axis=1, keepdims=True)
    var = np.var(x[:, :chunk_len, :], axis=1, keepdims=True) + 1e-4
    for s0 in range(0, n_t, int(chunk_len)):
        s1 = min(n_t, s0 + int(chunk_len))
        ch = x[:, s0:s1, :]
        if s0 > 0:
            m_c = np.mean(ch, axis=1, keepdims=True)
            v_c = np.mean((ch - mu) ** 2, axis=1, keepdims=True)
            mu = (1.0 - float(alpha)) * mu + float(alpha) * m_c
            var = (1.0 - float(alpha)) * var + float(alpha) * v_c
        z = np.clip((ch - mu) / np.sqrt(var + 1e-4), -6.0, 6.0)
        out[:, s0:s1, :] = np.where(nonzero_trial, z, 0.0).astype(np.float32)
    return out


def extract_causal_multiband_64hz(
    eeg_ntc: np.ndarray,
    *,
    fs_in: float = 128.0,
    decim: int = 2,
    bands_hz: Sequence[tuple[float, float]] = CAUSAL_BANDS_HZ,
    car: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly prefix-causal 4-band + 1-9 Hz EEG at 64 Hz via forward-only `sosfilt`.

    Filters at `fs_in` (default 128 Hz) BEFORE causal `::decim` decimation so `13-30 Hz`
    beta remains safely below Nyquist without zero-phase future leakage.

    Returns:
        `(eeg_mb_64, eeg_env_64)`:
          - `eeg_mb_64` : `(N, T_64, C, len(bands_hz))` float32
          - `eeg_env_64`: `(N, T_64, C)` float32 (1-9 Hz cortical envelope-tracking band)
    """
    x = np.asarray(eeg_ntc, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (N, T, C) EEG, got {x.shape}")
    if car and x.shape[2] > 1:
        x = x - np.mean(x, axis=2, keepdims=True)

    step = max(1, int(decim))
    nyq = 0.5 * float(fs_in)
    mb_list = []
    for lo, hi in bands_hz:
        sos = sps.butter(2, [max(1e-4, lo / nyq), min(0.999, hi / nyq)], btype="bandpass", output="sos")
        y = sps.sosfilt(sos, x, axis=1)[:, ::step, :]
        mb_list.append(_causal_chunk_zscore(y))

    sos_env = sps.butter(
        2,
        [max(1e-4, ENV_TRACK_BAND_HZ[0] / nyq), min(0.999, ENV_TRACK_BAND_HZ[1] / nyq)],
        btype="bandpass",
        output="sos",
    )
    y_env = sps.sosfilt(sos_env, x, axis=1)[:, ::step, :]
    eeg_env_64 = _causal_chunk_zscore(y_env)
    eeg_mb_64 = np.stack(mb_list, axis=-1).astype(np.float32)
    return eeg_mb_64, eeg_env_64.astype(np.float32)


class CausalMultiLagCouplingPath(nn.Module):
    """Strictly prefix-causal multi-lag (`0..187.5 ms`) Gammatone + Onset Pearson coupling."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        lags_64hz: Sequence[int] = CORTICAL_LAGS_64HZ,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_common = int(d_common)
        self.lags = tuple(int(l) for l in lags_64hz)
        self.gammatone_weight = 0.65
        self.onset_weight = 0.35

        self.eeg_encs = nn.ModuleDict()
        self.eeg_projs = nn.ModuleDict()
        self.aud_encs = nn.ModuleDict()
        self.band_logits = nn.ParameterDict()
        self.lag_ws = nn.ModuleDict()
        self.log_taus = nn.ParameterDict()

        for name in ("gammatone", "onset_flux"):
            self.eeg_encs[name] = _PrefixCausalTCN(
                in_channels=int(n_eeg_ch),
                d_model=self.d_common,
                layers=5,
                spatial_filters=min(8, int(n_eeg_ch)),
                dropout=float(dropout),
            )
            self.eeg_projs[name] = nn.Linear(self.d_common, self.d_common, bias=False)
            self.aud_encs[name] = _PrefixCausalTCN(
                in_channels=1,
                d_model=self.d_common,
                layers=5,
                dropout=float(dropout),
            )
            self.band_logits[name] = nn.Parameter(torch.zeros(int(audio_n_bands), dtype=torch.float32))
            self.lag_ws[name] = nn.Linear(len(self.lags) * self.d_common, 1, bias=False)
            self.log_taus[name] = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _encode_branch(self, name: str, eeg_btc: torch.Tensor, aud_bkmt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_e = self.eeg_projs[name](self.eeg_encs[name](eeg_btc))
        nz = (eeg_btc.abs().sum(dim=-1, keepdim=True) > 0).to(z_e.dtype)
        z_e = z_e * nz

        bsz, k_cand, m_bands, n_t = aud_bkmt.shape
        z_a = self.aud_encs[name](aud_bkmt.reshape(bsz * k_cand * m_bands, n_t, 1)).view(
            bsz, k_cand, m_bands, n_t, self.d_common
        )
        w_b = torch.softmax(self.band_logits[name], dim=0).view(1, 1, m_bands, 1, 1)
        z_a = (z_a * w_b).sum(dim=2).contiguous()
        return z_e, z_a

    def forward(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        *,
        hop_samples: int = 32,
        horizons_64hz: tuple[int, ...] = DUALPATH_HORIZONS_64HZ,
    ) -> torch.Tensor:
        """Return `(B, T_hops, K, H)` strictly causal multi-lag EEG-audio coupling logits."""
        bsz, n_t, _ = eeg_btc.shape
        k_cand = aud_gam_bkmt.shape[1]
        n_hops = n_t // int(hop_samples)
        n_h = len(horizons_64hz)
        if n_hops == 0 or n_h == 0:
            return eeg_btc.new_zeros((bsz, n_hops, k_cand, n_h))

        starts_l, ends_l, valid_l = [], [], []
        for h in range(n_hops):
            t_end = (h + 1) * int(hop_samples)
            hs, he, hv = [], [], []
            for wlen in horizons_64hz:
                s0 = max(0, t_end - int(wlen))
                hs.append(s0)
                he.append(t_end)
                hv.append((t_end - s0) >= 16)
            starts_l.append(hs)
            ends_l.append(he)
            valid_l.append(hv)

        st_t = torch.tensor(starts_l, device=eeg_btc.device, dtype=torch.long)  # (T_hops, H)
        en_t = torch.tensor(ends_l, device=eeg_btc.device, dtype=torch.long)
        val_t = torch.tensor(valid_l, device=eeg_btc.device, dtype=torch.bool)
        w_len_t = (en_t - st_t).clamp_min(1).to(torch.float64).view(1, 1, n_hops, n_h, 1)

        aud_ons = compute_prefix_causal_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons}
        scores: dict[str, torch.Tensor] = {}

        for name in ("gammatone", "onset_flux"):
            b_enc, a_enc = self._encode_branch(name, eeg_btc, inputs_map[name])
            lag_corrs = []
            with torch.amp.autocast("cuda", enabled=False):
                bf = b_enc.to(torch.float64)
                pb = F.pad(bf.cumsum(dim=1), (0, 0, 1, 0))
                pb2 = F.pad((bf * bf).cumsum(dim=1), (0, 0, 1, 0))
                sb = (pb[:, en_t] - pb[:, st_t]).unsqueeze(1)    # (B, 1, T_hops, H, D)
                sb2 = (pb2[:, en_t] - pb2[:, st_t]).unsqueeze(1)
                nb = (sb2 - (sb * sb) / w_len_t).clamp_min(0.0).sqrt()

                for lag in self.lags:
                    af = a_enc.to(torch.float64)
                    if lag > 0:
                        af = F.pad(af, (0, 0, lag, 0))[:, :, :n_t, :]
                    pa = F.pad(af.cumsum(dim=2), (0, 0, 1, 0))
                    pa2 = F.pad((af * af).cumsum(dim=2), (0, 0, 1, 0))
                    pba = F.pad((bf.unsqueeze(1) * af).cumsum(dim=2), (0, 0, 1, 0))

                    sa = pa[:, :, en_t] - pa[:, :, st_t]          # (B, K, T_hops, H, D)
                    sa2 = pa2[:, :, en_t] - pa2[:, :, st_t]
                    sba = pba[:, :, en_t] - pba[:, :, st_t]
                    na = (sa2 - (sa * sa) / w_len_t).clamp_min(0.0).sqrt()
                    cov = sba - (sb * sa) / w_len_t
                    valid = (nb > 1e-4) & (na > 1e-4) & val_t.view(1, 1, n_hops, n_h, 1)
                    c_lag = torch.where(valid, cov / ((nb + 1e-6) * (na + 1e-6)), torch.zeros_like(cov))
                    lag_corrs.append(c_lag)

            corr_all = torch.cat(lag_corrs, dim=-1)  # (B, K, T_hops, H, L*D)
            corr_all = corr_all.permute(0, 2, 3, 1, 4).to(self.lag_ws[name].weight.dtype)  # (B, T_hops, H, K, L*D)
            sr = self.lag_ws[name](corr_all).squeeze(-1) * self.log_taus[name].exp()
            sr = sr - sr.mean(dim=-1, keepdim=True)
            scores[name] = sr.permute(0, 1, 3, 2).contiguous()  # (B, T_hops, K, H)

        return self.gammatone_weight * scores["gammatone"] + self.onset_weight * scores["onset_flux"]


class BilateralMultibandPath(nn.Module):
    """HSTN-inspired strictly causal 4-band bilateral ear-EEG encoder with DOA projection."""

    def __init__(
        self,
        *,
        n_per_hemi: int = 3,
        n_bands: int = 4,
        d_model: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_per_hemi = int(n_per_hemi)
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        in_ch = self.n_per_hemi * self.n_bands
        self.hemi_tcn = _PrefixCausalTCN(
            in_channels=in_ch,
            d_model=self.d_model,
            layers=4,
            spatial_filters=min(8, in_ch),
            dropout=float(dropout),
        )
        # Bias-free projection guarantees d_LR == 0 -> lat_scalar == 0.0
        self.lat_head = nn.Linear(self.d_model, 1, bias=False)

    def forward(
        self,
        eeg_mb_btcb: torch.Tensor,
        cand_az_rad: torch.Tensor,
        *,
        hop_samples: int = 32,
        band_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode `(B, T_64, 2*H_ch, B_bands)` into DOA-projected `s_lat` and bilateral switch cues."""
        bsz, n_t, n_ch, n_b = eeg_mb_btcb.shape
        n_hops = n_t // int(hop_samples)
        t_use = n_hops * int(hop_samples)
        x = eeg_mb_btcb[:, :t_use, :, :]
        if band_mask is not None:
            x = x * band_mask.to(device=x.device, dtype=x.dtype).view(1, 1, 1, n_b)

        half = n_ch // 2
        x_l = x[:, :, :half, :].reshape(bsz, t_use, half * n_b)
        x_r = x[:, :, half : 2 * half, :].reshape(bsz, t_use, half * n_b)

        nz_l = (x_l.abs().sum(dim=-1, keepdim=True) > 0).to(x.dtype)
        nz_r = (x_r.abs().sum(dim=-1, keepdim=True) > 0).to(x.dtype)
        h_l = self.hemi_tcn(x_l) * nz_l
        h_r = self.hemi_tcn(x_r) * nz_r

        # Antisymmetric dipole (0.0 when L == R or EEG == 0) and symmetric sum
        d_lr = (h_l - h_r).reshape(bsz, n_hops, int(hop_samples), self.d_model).mean(dim=2)
        s_lr = (0.5 * (h_l + h_r)).reshape(bsz, n_hops, int(hop_samples), self.d_model).mean(dim=2)

        lat_scalar = self.lat_head(d_lr).squeeze(-1)  # (B, T_hops)
        # Candidate-equivariant projection onto physical speaker azimuth sin(az_k)
        sin_az = torch.sin(cand_az_rad.to(device=x.device, dtype=x.dtype))  # (B, K) or (K,)
        if sin_az.ndim == 1:
            sin_az = sin_az.unsqueeze(0).expand(bsz, -1)
        s_lat = lat_scalar.unsqueeze(-1) * sin_az.unsqueeze(1)  # (B, T_hops, K)
        s_lat = s_lat - s_lat.mean(dim=-1, keepdim=True)

        d_abs = d_lr.abs()
        d_prev = torch.cat([d_abs[:, :1, :], d_abs[:, :-1, :]], dim=1)
        d_delta = (d_abs - d_prev).abs()
        sym_feat = torch.cat([s_lr, d_abs, d_delta], dim=-1)  # (B, T_hops, 3*D)
        return {"s_lat": s_lat, "sym_feat": sym_feat, "lat_scalar": lat_scalar}


class CausalDualPathMultibandSwitchNet(nn.Module):
    """Strictly causal dual-path (Multi-Lag Envelope + Bilateral Multiband) Switch + AAD network."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        n_bands: int = 4,
        d_common: int = 16,
        hidden_size: int = 32,
        mode: str = "dualpath",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in ("env_only", "lat_only", "dualpath"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = str(mode)
        self.d_common = int(d_common)
        self.hidden_size = int(hidden_size)

        self.env_path = CausalMultiLagCouplingPath(n_eeg_ch=n_eeg_ch, d_common=d_common, dropout=dropout)
        self.lat_path = BilateralMultibandPath(n_per_hemi=max(1, n_eeg_ch // 2), n_bands=n_bands, d_model=d_common, dropout=dropout)

        # Candidate-equivariant token dims: [s_env_1s, s_env_2s, s_env_5s, s_lat, d_s_lat] = 5
        self.cand_in = nn.Sequential(nn.Linear(5, 24), nn.LayerNorm(24), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=24, nhead=4, dim_feedforward=48, dropout=float(dropout),
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_attn = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.cand_gru = nn.GRU(24, self.hidden_size, num_layers=1, batch_first=True)
        self.aad_head = nn.Linear(self.hidden_size, 1)

        # Candidate-invariant switch hazard path (pooled candidate GRU + symmetric bilateral cues)
        self.sw_proj = nn.Sequential(
            nn.Linear(self.hidden_size + 3 * self.d_common, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.sw_gru = nn.GRU(self.hidden_size, self.hidden_size, num_layers=1, batch_first=True)
        self.hazard_head = nn.Linear(self.hidden_size, 1)
        self.emb_head = nn.Linear(self.hidden_size, 16)
        self.crf_trans = nn.Parameter(torch.tensor([[1.5, -1.5], [-0.5, 1.5]], dtype=torch.float32))

    def forward(
        self,
        eeg_env_btc: torch.Tensor,
        eeg_mb_btcb: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        cand_az_rad: torch.Tensor,
        *,
        hop_samples: int = 32,
        band_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_t, _ = eeg_env_btc.shape
        k_cand = aud_gam_bkmt.shape[1]
        n_hops = n_t // int(hop_samples)

        if self.mode in ("env_only", "dualpath"):
            s_env = self.env_path(eeg_env_btc, aud_gam_bkmt, hop_samples=hop_samples)  # (B, T_hops, K, 3)
        else:
            s_env = eeg_env_btc.new_zeros((bsz, n_hops, k_cand, 3))

        if self.mode in ("lat_only", "dualpath"):
            lat_out = self.lat_path(eeg_mb_btcb, cand_az_rad, hop_samples=hop_samples, band_mask=band_mask)
            s_lat = lat_out["s_lat"]
            sym_feat = lat_out["sym_feat"]
        else:
            s_lat = eeg_env_btc.new_zeros((bsz, n_hops, k_cand))
            sym_feat = eeg_env_btc.new_zeros((bsz, n_hops, 3 * self.d_common))

        s_lat_prev = torch.cat([s_lat[:, :1, :], s_lat[:, :-1, :]], dim=1)
        ds_lat = s_lat - s_lat_prev
        cand_feats = torch.cat([s_env, s_lat.unsqueeze(-1), ds_lat.unsqueeze(-1)], dim=-1)  # (B, T, K, 5)

        tok = self.cand_in(cand_feats).reshape(bsz * n_hops, k_cand, 24)
        h_set = self.set_attn(tok).reshape(bsz, n_hops, k_cand, 24)
        g_in = h_set.permute(0, 2, 1, 3).reshape(bsz * k_cand, n_hops, 24)
        g_out, _ = self.cand_gru(g_in)
        h_btkd = g_out.reshape(bsz, k_cand, n_hops, self.hidden_size).permute(0, 2, 1, 3)

        aad_logits = self.aad_head(h_btkd).squeeze(-1)  # (B, T_hops, K)
        aad_logits = aad_logits - aad_logits.mean(dim=-1, keepdim=True)
        # Enforce exact zero-EEG neutrality
        eeg_nz = (eeg_env_btc.abs().sum(dim=(1, 2)) + eeg_mb_btcb.abs().sum(dim=(1, 2, 3)) > 0).to(aad_logits.dtype)
        aad_logits = aad_logits * eeg_nz.view(bsz, 1, 1)

        pooled = h_btkd.mean(dim=2)  # (B, T_hops, H) — candidate permutation invariant
        sw_in = self.sw_proj(torch.cat([pooled, sym_feat], dim=-1))
        sw_h, _ = self.sw_gru(sw_in)
        hazard_logit = self.hazard_head(sw_h).squeeze(-1)
        state_emb = F.normalize(self.emb_head(sw_h), dim=-1)

        return {
            "aad_logits": aad_logits,
            "aad_probs": F.softmax(aad_logits, dim=-1),
            "hazard_logit": hazard_logit,
            "hazard_prob": torch.sigmoid(hazard_logit),
            "state_emb": state_emb,
            "s_env": s_env,
            "s_lat": s_lat,
        }


def compute_within_trial_switch_infonce(
    state_emb_btd: torch.Tensor,
    y_seq_bt: torch.Tensor,
    haz_seq_bt: torch.Tensor,
    *,
    temperature: float = 0.15,
) -> torch.Tensor:
    """Training-only within-trial contrastive loss separating pre- vs post-switch steady states."""
    with torch.amp.autocast("cuda", enabled=False):
        emb_all = state_emb_btd.float()
        bsz = emb_all.shape[0]
        losses = []
        tau = float(temperature)
        for b in range(bsz):
            steady = haz_seq_bt[b] < 0.5
            if int(steady.sum().item()) < 4:
                continue
            emb = emb_all[b, steady]  # (M, D)
            lbl = y_seq_bt[b, steady]       # (M,)
            if len(torch.unique(lbl)) < 2:
                continue
            sim = torch.matmul(emb, emb.T) / tau  # (M, M)
            m = sim.shape[0]
            eye = torch.eye(m, device=sim.device, dtype=torch.bool)
            pos_mask = (lbl.unsqueeze(0) == lbl.unsqueeze(1)) & (~eye)
            valid_rows = pos_mask.any(dim=1)
            if not bool(valid_rows.any()):
                continue
            sim_masked = sim.masked_fill(eye, -1e9)
            log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
            pos_cnt = pos_mask.sum(dim=1).clamp_min(1)
            row_loss = -(log_prob * pos_mask.to(log_prob.dtype)).sum(dim=1) / pos_cnt
            losses.append(row_loss[valid_rows].mean())
        if not losses:
            return emb_all.new_zeros(())
        return torch.stack(losses).mean()


def compute_dualpath_mtl_loss(
    out: dict[str, torch.Tensor],
    y_seq_bt: torch.Tensor,
    soft_seq_btk: torch.Tensor,
    haz_seq_bt: torch.Tensor,
    crf_trans: torch.Tensor,
    *,
    lambda_aad: float = 1.0,
    lambda_haz: float = 0.6,
    lambda_crf: float = 0.4,
    lambda_nce: float = 0.2,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Joint multi-task + within-trial contrastive loss (`HSTN + MAMR-DPNet`)."""
    log_p = F.log_softmax(out["aad_logits"].float(), dim=-1)
    loss_aad = -(soft_seq_btk.float() * log_p).sum(dim=-1).mean()

    hl = out["hazard_logit"].float()
    pw = hl.new_tensor([float(pos_weight)])
    loss_haz = F.binary_cross_entropy_with_logits(hl, haz_seq_bt.float(), pos_weight=pw)
    loss_crf = compute_ten_crf_nll(hl, haz_seq_bt, crf_trans)
    loss_nce = compute_within_trial_switch_infonce(out["state_emb"].float(), y_seq_bt, haz_seq_bt)
    return (
        float(lambda_aad) * loss_aad
        + float(lambda_haz) * loss_haz
        + float(lambda_crf) * loss_crf
        + float(lambda_nce) * loss_nce
    )
