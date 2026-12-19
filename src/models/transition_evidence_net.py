"""Multi-Timescale Prefix-Causal EEG & Transition Evidence Network (TEN).

Implements the decoupled transition-evidence pipeline:
  1. `stitch_continuous_30s_trials`: reconstructs exact monotonic 30s (`1920` samples @ 64 Hz)
     streams from MAESTRO's 5 overlapping 10s windows (`w0[0:640]` + `w1..w4[320:640]`).
  2. `make_raw_64hz_spliced_trials`: splices raw 64 Hz EEG, Audio, Gaze, and IMU streams at
     sample `h_switch * 32` without synthetic turn injection.
  3. `PrefixCausalMultiScaleEEGNet`: strictly prefix-causal (`direction="past"`, causal
     prefix onset RMS) 6-ch ear-EEG encoder pooling trailing `0.5s, 1.0s, 2.0s, 5.0s, 10.0s`
     windows at every 0.5s hop (`0.00e+00` sample-level future leakage).
  4. `build_ten_features`: candidate-equivariant transition evidence features including
     log-odds margin `m_t`, `dm_t`, 3-hop velocity `v_t`, short-vs-long EEG disagreement `D_t`,
     and head-compensated world gaze (`theta_head + theta_rel_gaze`).
  5. `TransitionEvidenceNet`: candidate Set-Attention + causal GRU predicting separate
     `hazard_logit` (`P(transition at t)`) and `dest_logits` (`P(S_new = k | transition)`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ref_c_aad import SegmentedCouplingHead
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG

EEG_MULTISCALE_HORIZONS_64HZ: tuple[int, ...] = (32, 64, 128, 320, 640)  # 0.5s, 1s, 2s, 5s, 10s
TEN_FEATURE_DIM: int = 16


def stitch_continuous_30s_trials(
    arr: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct continuous `(M, 1920, ...)` 64 Hz streams from 50%-overlapping 10s windows.

    Assumes standard MAESTRO 5 windows per 30s trial (`[0..10], [5..15], [10..20], [15..25], [20..30]`,
    640 samples each at 64 Hz). Falls back gracefully if a trial has fewer/more windows.
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for gidx in np.asarray(indices, dtype=np.int64):
        key = (int(subjects[gidx]), int(trial_ids[gidx]))
        groups.setdefault(key, []).append(int(gidx))

    n_trials = len(groups)
    tail_shape = arr.shape[2:]
    t_win = int(arr.shape[1])
    step = t_win // 2  # 320 samples (5.0 s)
    t_total = 1920
    out = np.zeros((n_trials, t_total, *tail_shape), dtype=arr.dtype)
    subj_out = np.zeros(n_trials, dtype=np.int64)
    tid_out = np.zeros(n_trials, dtype=np.int64)

    for ti, ((subj, tid), w_list) in enumerate(sorted(groups.items())):
        subj_out[ti] = subj
        tid_out[ti] = tid
        w_sorted = sorted(w_list)
        out[ti, :t_win] = arr[w_sorted[0]]
        cursor = t_win
        for wi in w_sorted[1:]:
            if cursor >= t_total:
                break
            take = min(step, t_total - cursor)
            out[ti, cursor : cursor + take] = arr[wi, t_win - step : t_win - step + take]
            cursor += take
    return out, subj_out, tid_out


def make_raw_64hz_spliced_trials(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    h_switch: np.ndarray,
    hop_samples: int = 32,
    time_axis: int = 1,
) -> np.ndarray:
    """Splice raw 64 Hz streams `arr_a` -> `arr_b` at sample `h_switch * hop_samples`."""
    out = np.array(arr_a, copy=True)
    t_total = out.shape[int(time_axis)]
    for i in range(out.shape[0]):
        s_cut = int(np.clip(int(h_switch[i]) * int(hop_samples), 0, t_total))
        if int(time_axis) == 1:
            out[i, s_cut:] = arr_b[i, s_cut:]
        elif int(time_axis) == 3:
            out[i, :, :, s_cut:] = arr_b[i, :, :, s_cut:]
        else:
            sl: list[Any] = [i] + [slice(None)] * (out.ndim - 1)
            sl[int(time_axis)] = slice(s_cut, None)
            out[tuple(sl)] = arr_b[tuple(sl)]
    return out


def compute_prefix_causal_onsets(aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Strictly causal 1-step half-wave onsets normalized by causal prefix RMS `(B, K, M, T)`."""
    d1 = F.relu(aud_bkmt[:, :, :, 1:] - aud_bkmt[:, :, :, :-1])
    d1 = F.pad(d1, (1, 0))
    # Prefix RMS at time t reads only <= t across time (candidate-symmetric mean across K)
    sq_mean_k = d1.pow(2).mean(dim=1, keepdim=True)  # (B, 1, M, T)
    t_idx = torch.arange(1, d1.shape[-1] + 1, device=d1.device, dtype=d1.dtype).view(1, 1, 1, -1)
    prefix_rms = torch.sqrt(torch.cumsum(sq_mean_k, dim=-1) / t_idx + 1e-6)
    return d1 / prefix_rms


class _PrefixCausalTCN(nn.Module):
    """Strictly prefix-causal 1D Dilated TCN using per-timestep LayerNorm (zero time-axis pooling)."""

    def __init__(
        self,
        in_channels: int,
        d_model: int = 16,
        layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv1d(int(in_channels), int(d_model), kernel_size=1)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.trims: list[int] = []
        for i in range(int(layers)):
            dil = 2 ** i
            pad = dil * (int(kernel_size) - 1)
            self.convs.append(nn.Conv1d(int(d_model), int(d_model), int(kernel_size), dilation=dil, padding=pad))
            self.norms.append(nn.LayerNorm(int(d_model)))
            self.trims.append(pad)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        x = self.proj(x_btc.transpose(1, 2).contiguous())  # (B, D, T)
        for i, (conv, norm, trim) in enumerate(zip(self.convs, self.norms, self.trims)):
            y = conv(x.contiguous())
            if trim > 0:
                y = y[:, :, :-trim]
            y = norm(y.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            if i < len(self.convs) - 1:
                y = self.drop(F.gelu(y))
            x = y
        return x.transpose(1, 2).contiguous()


class _CausalEEGExpertBranch(nn.Module):
    """Strictly prefix-causal (`_PrefixCausalTCN`) EEG-Audio tracking expert."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        layers: int = 4,
        n_segments: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.audio_n_bands = int(audio_n_bands)
        self.d_common = int(d_common)

        self.eeg_enc = _PrefixCausalTCN(
            in_channels=int(n_eeg_ch),
            d_model=self.d_common,
            layers=int(layers),
            dropout=float(dropout),
        )
        self.eeg_proj = nn.Linear(self.d_common, self.d_common, bias=False)

        self.aud_enc = _PrefixCausalTCN(
            in_channels=self.audio_n_bands,
            d_model=self.d_common,
            layers=int(layers),
            dropout=float(dropout),
        )
        self.head = SegmentedCouplingHead(self.d_common, n_segments=int(n_segments))

    def encode_eeg(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        # Bias-free projection + LayerNorm means exact zero EEG -> zero output when eeg == 0?
        # Explicitly mask zero frames so EEG == 0 guarantees exact 0.0 neutrality
        z = self.eeg_proj(self.eeg_enc(eeg_btc))
        nonzero = (eeg_btc.abs().sum(dim=-1, keepdim=True) > 0).to(z.dtype)
        return z * nonzero

    def encode_audio(self, aud_bkmt: torch.Tensor) -> torch.Tensor:
        bsz, k_cand, m_bands, n_t = aud_bkmt.shape
        z = self.aud_enc(aud_bkmt.permute(0, 1, 3, 2).contiguous().reshape(bsz * k_cand, n_t, m_bands))
        return z.view(bsz, k_cand, n_t, self.d_common).contiguous()

    def score_window(
        self,
        brain_sl: torch.Tensor,
        aud_sl: torch.Tensor,
    ) -> torch.Tensor:
        """Score `(B, K)` zero-mean coupling over trailing aligned slices `[t_end - W : t_end]`."""
        b_segs = torch.tensor_split(brain_sl, self.head.n_segments, dim=1)
        a_segs = torch.tensor_split(aud_sl, self.head.n_segments, dim=2)
        corrs = [self.head.corr(bs[:, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
        sr = self.head.seg_w(torch.cat(corrs, dim=-1)).squeeze(-1) * self.head.log_tau.exp()
        return sr - sr.mean(dim=1, keepdim=True)


class PrefixCausalMultiScaleEEGNet(nn.Module):
    """Prefix-causal multi-scale (`0.5s, 1s, 2s, 5s, 10s`) 6-ch ear-EEG coupling encoder."""

    BRANCH_NAMES: tuple[str, ...] = ("gammatone", "onset_flux")

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        n_segments: int = 5,
        dropout: float = 0.1,
        gammatone_weight: float = 0.65,
    ) -> None:
        super().__init__()
        self.gammatone_weight = float(gammatone_weight)
        self.onset_weight = 1.0 - self.gammatone_weight
        self.branches = nn.ModuleDict(
            {
                name: _CausalEEGExpertBranch(
                    n_eeg_ch=n_eeg_ch,
                    audio_n_bands=audio_n_bands,
                    d_common=d_common,
                    n_segments=n_segments,
                    dropout=dropout,
                )
                for name in self.BRANCH_NAMES
            }
        )

    def forward_all_hops(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        *,
        hop_samples: int = 32,
        horizons_64hz: tuple[int, ...] = EEG_MULTISCALE_HORIZONS_64HZ,
        hops_to_eval: list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Compute `(B, T_sel, K, H)` prefix-causal EEG coupling across selected hops & horizons.

        Strictly causal: output at hop `h` (`t_end = (h + 1) * hop_samples`) depends ONLY on
        EEG and Audio samples `<= t_end`. Exact `EEG == 0 -> 0.0` neutrality holds.
        """
        aud_ons_bkmt = compute_prefix_causal_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons_bkmt}

        b_encs: dict[str, torch.Tensor] = {}
        a_encs: dict[str, torch.Tensor] = {}
        for name in self.BRANCH_NAMES:
            br: _CausalEEGExpertBranch = self.branches[name]  # type: ignore[assignment]
            b_encs[name] = br.encode_eeg(eeg_btc)
            a_encs[name] = br.encode_audio(inputs_map[name])

        bsz, n_t, _ = eeg_btc.shape
        k_cand = aud_gam_bkmt.shape[1]
        n_hops = n_t // int(hop_samples)
        eval_hops = list(range(n_hops)) if hops_to_eval is None else [int(h) for h in hops_to_eval]
        n_h = len(horizons_64hz)
        out = eeg_btc.new_zeros((bsz, len(eval_hops), k_cand, n_h))

        for out_i, h_idx in enumerate(eval_hops):
            t_end = (h_idx + 1) * int(hop_samples)
            for w_i, win_len in enumerate(horizons_64hz):
                s0 = max(0, t_end - int(win_len))
                if t_end - s0 < 10:
                    continue
                br_g: _CausalEEGExpertBranch = self.branches["gammatone"]  # type: ignore[assignment]
                br_o: _CausalEEGExpertBranch = self.branches["onset_flux"]  # type: ignore[assignment]
                sg = br_g.score_window(b_encs["gammatone"][:, s0:t_end], a_encs["gammatone"][:, :, s0:t_end, :])
                so = br_o.score_window(b_encs["onset_flux"][:, s0:t_end], a_encs["onset_flux"][:, :, s0:t_end, :])
                out[:, out_i, :, w_i] = self.gammatone_weight * sg + self.onset_weight * so
        return out


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def build_ten_features(
    p_v3: np.ndarray,
    eeg_mh_scores: np.ndarray,
    gaze_dir_head: np.ndarray,
    gaze_valid: np.ndarray,
    imu_rel_yaw: np.ndarray,
    imu_gyro_yaw: np.ndarray,
    imu_valid: np.ndarray,
    *,
    hop_samples: int = 32,
    cand_az_deg: tuple[float, ...] = MAESTRO_SPEAKER_AZIMUTH_DEG,
) -> np.ndarray:
    """Build candidate-equivariant `(B, T_hops, K, 16)` Transition Evidence Network features.

    Channels (16 dims):
      0..3   : V3 log-odds margin `m_t`, `dm_t`, 3-hop velocity `v_t`, normalized entropy `H(p_v3)`
      4..8   : Multi-scale EEG probs `P_0.5s`, `P_1s`, `P_2s`, `P_5s`, `P_10s`
      9..11  : Short-vs-long EEG disagreement `D_t(0.5s)`, `D_t(1s)`, `D_t(2s)` vs `10s`
      12..15 : Head-compensated world gaze `cos(theta_world - az_k)`, eye angular speed,
               head angular speed `|omega_yaw|`, combined gaze*imu reliability
    """
    bsz, t_hops, k_cand = p_v3.shape
    p_clip = np.clip(p_v3, 1e-7, 1.0)
    log_p = np.log(p_clip)
    # Candidate-symmetric log-odds margin vs top-1 leader at t
    top_log_p = np.max(log_p, axis=-1, keepdims=True)
    m_t = log_p - top_log_p
    m_prev = np.concatenate([m_t[:, :1, :], m_t[:, :-1, :]], axis=1)
    dm_t = m_t - m_prev
    m_prev3 = np.concatenate([np.repeat(m_t[:, :1, :], 3, axis=1), m_t[:, :-3, :]], axis=1)
    v_t = (m_t - m_prev3) / 1.5
    ent = -np.sum(p_clip * log_p, axis=-1, keepdims=True) / math.log(max(2, k_cand))
    ent_k = np.repeat(ent, k_cand, axis=-1)

    # Multi-scale EEG probs (5 scales: 0.5s, 1s, 2s, 5s, 10s) & disagreement vs 10s
    p_eeg = np.stack([_softmax_np(eeg_mh_scores[:, :, :, i]) for i in range(5)], axis=-1)
    d_05 = p_eeg[:, :, :, 0] - p_eeg[:, :, :, 4]
    d_10 = p_eeg[:, :, :, 1] - p_eeg[:, :, :, 4]
    d_20 = p_eeg[:, :, :, 2] - p_eeg[:, :, :, 4]

    # Head-compensated world gaze & angular speeds at each 0.5s hop
    az_rad = np.deg2rad(np.asarray(cand_az_deg[:k_cand], dtype=np.float32)).reshape(1, k_cand)
    world_gaze_cos = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)
    eye_speed = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)
    head_speed = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)
    rel_conf = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)

    prev_eye_az = np.zeros(bsz, dtype=np.float32)
    for h in range(t_hops):
        t0 = h * int(hop_samples)
        t1 = (h + 1) * int(hop_samples)
        gv_h = gaze_valid[:, t0:t1].astype(np.float32)
        iv_h = imu_valid[:, t0:t1].astype(np.float32)
        g_conf_h = np.mean(gv_h, axis=1)
        i_conf_h = np.mean(iv_h, axis=1)

        # Gaze yaw in head frame: atan2(x, z)
        g_mean = np.sum(gaze_dir_head[:, t0:t1] * gv_h[:, :, None], axis=1) / np.maximum(np.sum(gv_h, axis=1, keepdims=True), 1e-6)
        eye_az = np.arctan2(g_mean[:, 0], g_mean[:, 2]) * (g_conf_h > 0.1).astype(np.float32)
        head_yaw = np.mean(imu_rel_yaw[:, t0:t1], axis=1) * (i_conf_h > 0.1).astype(np.float32)
        world_az = head_yaw + eye_az

        cos_err = np.cos(world_az[:, None] - az_rad) * (g_conf_h[:, None] > 0.1).astype(np.float32)
        world_gaze_cos[:, h, :] = cos_err
        if h > 0:
            e_spd = np.abs(np.arctan2(np.sin(eye_az - prev_eye_az), np.cos(eye_az - prev_eye_az))) / 0.5
            eye_speed[:, h, :] = (e_spd * (g_conf_h > 0.1).astype(np.float32))[:, None]
        prev_eye_az = eye_az
        h_spd = np.mean(np.abs(imu_gyro_yaw[:, t0:t1]), axis=1) * (i_conf_h > 0.1).astype(np.float32)
        head_speed[:, h, :] = h_spd[:, None]
        rel_conf[:, h, :] = np.minimum(g_conf_h, np.maximum(i_conf_h, 0.5))[:, None]

    out = np.stack(
        [
            m_t, dm_t, v_t, ent_k,
            p_eeg[:, :, :, 0], p_eeg[:, :, :, 1], p_eeg[:, :, :, 2], p_eeg[:, :, :, 3], p_eeg[:, :, :, 4],
            d_05, d_10, d_20,
            world_gaze_cos, eye_speed, head_speed, rel_conf,
        ],
        axis=-1,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class TransitionEvidenceNet(nn.Module):
    """Candidate-equivariant causal TEN predicting `hazard_logit` and `dest_logits`."""

    def __init__(
        self,
        *,
        in_dim: int = TEN_FEATURE_DIM,
        d_tok: int = 24,
        hidden_size: int = 32,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_tok = int(d_tok)
        self.hidden_size = int(hidden_size)

        self.tok_in = nn.Sequential(
            nn.Linear(self.in_dim, self.d_tok),
            nn.LayerNorm(self.d_tok),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_tok,
            nhead=int(n_heads),
            dim_feedforward=self.d_tok * 2,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_attn = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.gru = nn.GRU(self.d_tok, self.hidden_size, num_layers=1, batch_first=True)
        self.dest_head = nn.Linear(self.hidden_size, 1)
        self.hazard_head = nn.Sequential(
            nn.Linear(self.hidden_size, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, x_bktd: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, t_hops, k_cand, _ = x_bktd.shape
        tok = self.tok_in(x_bktd).reshape(bsz * t_hops, k_cand, self.d_tok)
        h_set = self.set_attn(tok).reshape(bsz, t_hops, k_cand, self.d_tok)
        gru_in = h_set.permute(0, 2, 1, 3).reshape(bsz * k_cand, t_hops, self.d_tok)
        gru_out, _ = self.gru(gru_in)
        h_btkd = gru_out.reshape(bsz, k_cand, t_hops, self.hidden_size).permute(0, 2, 1, 3)

        dest_logits = self.dest_head(h_btkd).squeeze(-1)  # (B, T, K)
        pooled = h_btkd.mean(dim=2)  # (B, T, H) - candidate permutation invariant
        hazard_logit = self.hazard_head(pooled).squeeze(-1)  # (B, T)
        return {
            "hazard_logit": hazard_logit,
            "hazard_prob": torch.sigmoid(hazard_logit),
            "dest_logits": dest_logits,
            "dest_probs": F.softmax(dest_logits, dim=-1),
        }


def compute_ten_loss(
    out: dict[str, torch.Tensor],
    y_dest_bt: torch.Tensor,
    y_hazard_bt: torch.Tensor,
    *,
    lambda_dest: float = 1.0,
    lambda_hazard: float = 1.0,
    lambda_temporal: float = 0.25,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Multi-objective TEN loss: `L_dest + L_hazard + L_temporal`."""
    dest_lg = out["dest_logits"].float()
    loss_dest = F.cross_entropy(dest_lg.reshape(-1, dest_lg.shape[-1]), y_dest_bt.reshape(-1))

    haz_lg = out["hazard_logit"].float()
    pw = haz_lg.new_tensor([float(pos_weight)])
    loss_haz = F.binary_cross_entropy_with_logits(haz_lg, y_hazard_bt.float(), pos_weight=pw)

    # Discourage implausible hop-to-hop oscillation in destination probabilities during steady periods
    dp = out["dest_probs"][:, 1:] - out["dest_probs"][:, :-1]
    steady_w = (1.0 - y_hazard_bt[:, 1:].float()).unsqueeze(-1)
    loss_temp = (dp.pow(2) * steady_w).mean()
    return float(lambda_dest) * loss_dest + float(lambda_hazard) * loss_haz + float(lambda_temporal) * loss_temp
