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
TEN_V2_FEATURE_DIM: int = 18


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
    """Strictly prefix-causal 1D Dilated TCN matching `DilatedEncoder` with per-timestep LayerNorm."""

    def __init__(
        self,
        in_channels: int,
        d_model: int = 16,
        layers: int = 5,
        kernel_size: int = 3,
        spatial_filters: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        first_ch = int(spatial_filters) if spatial_filters is not None else int(in_channels)
        self.proj = nn.Conv1d(int(in_channels), first_ch, kernel_size=1) if (spatial_filters is not None or int(in_channels) != int(d_model)) else nn.Identity()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.trims: list[int] = []
        ch_in = first_ch if not isinstance(self.proj, nn.Identity) else int(in_channels)
        for i in range(int(layers)):
            dil = 2 ** i
            pad = dil * (int(kernel_size) - 1)
            self.convs.append(nn.Conv1d(ch_in, int(d_model), int(kernel_size), dilation=dil, padding=pad))
            self.norms.append(nn.LayerNorm(int(d_model)) if i < int(layers) - 1 else nn.Identity())
            self.trims.append(pad)
            ch_in = int(d_model)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        x = self.proj(x_btc.transpose(1, 2).contiguous())  # (B, C, T)
        for i, (conv, norm, trim) in enumerate(zip(self.convs, self.norms, self.trims)):
            y = conv(x.contiguous())
            if trim > 0:
                y = y[:, :, :-trim]
            if not isinstance(norm, nn.Identity):
                y = norm(y.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            if i < len(self.convs) - 1:
                y = self.drop(F.relu(y))
                if x.shape[1] == y.shape[1]:
                    y = y + 0.5 * x
            x = y
        return x.transpose(1, 2).contiguous()


class _CausalEEGExpertBranch(nn.Module):
    """Strictly prefix-causal (`_PrefixCausalTCN` + shared 1-band ERB encoder) EEG-Audio expert."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        layers: int = 5,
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
            spatial_filters=8,
            dropout=float(dropout),
        )
        self.eeg_proj = nn.Linear(self.d_common, self.d_common, bias=False)

        # Shared 1-band causal encoder + learnable ERB band weights (matches GammatoneOnsetAADNet)
        self.aud_enc = _PrefixCausalTCN(
            in_channels=1,
            d_model=self.d_common,
            layers=int(layers),
            dropout=float(dropout),
        )
        self.band_logits = nn.Parameter(torch.zeros(self.audio_n_bands, dtype=torch.float32))
        self.head = SegmentedCouplingHead(self.d_common, n_segments=int(n_segments))

    def encode_eeg(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        z = self.eeg_proj(self.eeg_enc(eeg_btc))
        nonzero = (eeg_btc.abs().sum(dim=-1, keepdim=True) > 0).to(z.dtype)
        return z * nonzero

    def encode_audio(self, aud_bkmt: torch.Tensor) -> torch.Tensor:
        bsz, k_cand, m_bands, n_t = aud_bkmt.shape
        x_flat = aud_bkmt.reshape(bsz * k_cand * m_bands, n_t, 1)
        z_flat = self.aud_enc(x_flat).view(bsz, k_cand, m_bands, n_t, self.d_common)
        w_band = torch.softmax(self.band_logits, dim=0).view(1, 1, m_bands, 1, 1)
        return (z_flat * w_band).sum(dim=2).contiguous()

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
        if not eval_hops or n_h == 0:
            return eeg_btc.new_zeros((bsz, len(eval_hops), k_cand, n_h))

        # Vectorized prefix-sum segmented Pearson coupling across all (eval_hops x horizons x segments)
        n_seg = int(self.branches[self.BRANCH_NAMES[0]].head.n_segments)  # type: ignore[union-attr]
        starts_l = []
        ends_l = []
        win_valid_l = []
        for h_idx in eval_hops:
            t_end = (h_idx + 1) * int(hop_samples)
            h_st, h_en, h_val = [], [], []
            for win_len in horizons_64hz:
                s0 = max(0, t_end - int(win_len))
                w_eff = t_end - s0
                if w_eff < 10:
                    h_st.append([0] * n_seg)
                    h_en.append([0] * n_seg)
                    h_val.append(False)
                else:
                    q, rem = divmod(w_eff, n_seg)
                    seg_st, seg_en = [], []
                    for j in range(n_seg):
                        lj = q + (1 if j < rem else 0)
                        st_j = s0 + j * q + min(j, rem)
                        seg_st.append(st_j)
                        seg_en.append(st_j + lj)
                    h_st.append(seg_st)
                    h_en.append(seg_en)
                    h_val.append(True)
            starts_l.append(h_st)
            ends_l.append(h_en)
            win_valid_l.append(h_val)

        starts_t = torch.tensor(starts_l, device=eeg_btc.device, dtype=torch.long)  # (T_sel, H, S)
        ends_t = torch.tensor(ends_l, device=eeg_btc.device, dtype=torch.long)      # (T_sel, H, S)
        win_valid_t = torch.tensor(win_valid_l, device=eeg_btc.device, dtype=torch.bool)  # (T_sel, H)
        seg_len = (ends_t - starts_t).clamp_min(1).to(torch.float64).view(1, 1, len(eval_hops), n_h, n_seg, 1)

        # Short windows (<100 samples, i.e., 0.5s & 1.0s) use 1-segment full-window correlation (`head.w`)
        # instead of shattering 32 samples into 6-sample fragments.
        starts_1 = starts_t[:, :, :1]
        ends_1 = ends_t[:, :, -1:]
        win_len_1 = (ends_1 - starts_1).clamp_min(1).to(torch.float64).view(1, 1, len(eval_hops), n_h, 1, 1)
        is_short_t = ((ends_1 - starts_1).squeeze(-1) < 100).view(1, len(eval_hops), n_h, 1)

        def _score_branch_vec(br: _CausalEEGExpertBranch, b_enc: torch.Tensor, a_enc: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                bf = b_enc.to(torch.float64)
                af = a_enc.to(torch.float64)
                pb = F.pad(bf.cumsum(dim=1), (0, 0, 1, 0))
                pb2 = F.pad((bf * bf).cumsum(dim=1), (0, 0, 1, 0))
                pa = F.pad(af.cumsum(dim=2), (0, 0, 1, 0))
                pa2 = F.pad((af * af).cumsum(dim=2), (0, 0, 1, 0))
                pba = F.pad((bf.unsqueeze(1) * af).cumsum(dim=2), (0, 0, 1, 0))

                def _corr_from_bounds(st_t: torch.Tensor, en_t: torch.Tensor, len_t: torch.Tensor) -> torch.Tensor:
                    sb = (pb[:, en_t] - pb[:, st_t]).unsqueeze(1)
                    sb2 = (pb2[:, en_t] - pb2[:, st_t]).unsqueeze(1)
                    sa = pa[:, :, en_t] - pa[:, :, st_t]
                    sa2 = pa2[:, :, en_t] - pa2[:, :, st_t]
                    sba = pba[:, :, en_t] - pba[:, :, st_t]
                    nb = (sb2 - (sb * sb) / len_t).clamp_min(0.0).sqrt()
                    na = (sa2 - (sa * sa) / len_t).clamp_min(0.0).sqrt()
                    cov = sba - (sb * sa) / len_t
                    valid = (nb > br.head.norm_tol) & (na > br.head.norm_tol) & win_valid_t.view(1, 1, len(eval_hops), n_h, 1, 1)
                    return torch.where(valid, cov / ((nb + 1e-6) * (na + 1e-6)), torch.zeros_like(cov))

                corr_seg = _corr_from_bounds(starts_t, ends_t, seg_len)
                corr_1 = _corr_from_bounds(starts_1, ends_1, win_len_1)

            d_c = corr_seg.shape[-1]
            corr_flat_seg = corr_seg.permute(0, 2, 3, 1, 4, 5).reshape(bsz, len(eval_hops), n_h, k_cand, n_seg * d_c)
            corr_flat_1 = corr_1.permute(0, 2, 3, 1, 4, 5).reshape(bsz, len(eval_hops), n_h, k_cand, d_c)
            tau = br.head.log_tau.exp()
            sr_seg = br.head.seg_w(corr_flat_seg.to(dtype=br.head.seg_w.weight.dtype)).squeeze(-1) * tau
            sr_1 = br.head.w(corr_flat_1.to(dtype=br.head.w.weight.dtype)).squeeze(-1) * tau
            sr = torch.where(is_short_t, sr_1, sr_seg)
            sr = sr - sr.mean(dim=-1, keepdim=True)
            return sr.permute(0, 1, 3, 2).contiguous()

        br_g: _CausalEEGExpertBranch = self.branches["gammatone"]  # type: ignore[assignment]
        br_o: _CausalEEGExpertBranch = self.branches["onset_flux"]  # type: ignore[assignment]
        sg = _score_branch_vec(br_g, b_encs["gammatone"], a_encs["gammatone"])
        so = _score_branch_vec(br_o, b_encs["onset_flux"], a_encs["onset_flux"])
        return self.gammatone_weight * sg + self.onset_weight * so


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

        # Gaze yaw in head frame: atan2(x, z) — aligned with headset-frame speaker azimuths
        g_mean = np.sum(gaze_dir_head[:, t0:t1] * gv_h[:, :, None], axis=1) / np.maximum(np.sum(gv_h, axis=1, keepdims=True), 1e-6)
        eye_az = np.arctan2(g_mean[:, 0], g_mean[:, 2]) * (g_conf_h > 0.1).astype(np.float32)

        cos_err = np.cos(eye_az[:, None] - az_rad) * (g_conf_h[:, None] > 0.1).astype(np.float32)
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


def compute_prefix_causal_alpha_change_db(
    eeg_btc: np.ndarray,
    *,
    fs: float = 64.0,
    hop_samples: int = 32,
    win_samples: int = 64,
    tau_sec: float = 5.0,
    alpha_band_hz: tuple[float, float] = (8.0, 12.0),
) -> np.ndarray:
    """Strictly prefix-causal `(B, T_hops)` 8-12 Hz alpha-power change in dB vs preceding EMA.

    Computes `10 * log10((P_alpha[h] + eps) / (baseline[h] + eps))` where `baseline[h]` is
    the causal EMA from hops `< h` (time constant `tau_sec`, `alpha = 1 - exp(-hop_sec / tau_sec)`).
    Output at hop `h` (`t_end = (h + 1) * hop_samples`) depends ONLY on `eeg[:, :t_end, :]`.
    Exact `EEG == 0 -> 0.0` neutrality holds.
    """
    x = np.asarray(eeg_btc, dtype=np.float32)
    bsz, n_t, n_ch = x.shape
    t_hops = n_t // int(hop_samples)
    if bsz == 0 or t_hops == 0:
        return np.zeros((bsz, t_hops), dtype=np.float32)

    w_len = int(win_samples)
    win_hann = np.hanning(w_len).astype(np.float32).reshape(1, 1, w_len, 1)
    freqs = np.fft.rfftfreq(w_len, d=1.0 / float(fs))
    band_mask = (freqs >= float(alpha_band_hz[0])) & (freqs <= float(alpha_band_hz[1]))
    if not np.any(band_mask):
        return np.zeros((bsz, t_hops), dtype=np.float32)

    wins = np.zeros((bsz, t_hops, w_len, n_ch), dtype=np.float32)
    for h in range(t_hops):
        t_end = (h + 1) * int(hop_samples)
        s0 = max(0, t_end - w_len)
        l_eff = t_end - s0
        wins[:, h, w_len - l_eff :, :] = x[:, s0:t_end, :]

    spec = np.fft.rfft(wins * win_hann, axis=2)
    p_alpha = np.mean(np.abs(spec[:, :, band_mask, :]) ** 2, axis=(2, 3))
    nonzero = np.max(np.abs(wins), axis=(2, 3)) > 1e-10

    hop_sec = float(hop_samples) / float(fs)
    a_ema = 1.0 - math.exp(-hop_sec / max(1e-3, float(tau_sec)))
    out = np.zeros((bsz, t_hops), dtype=np.float32)
    ema = p_alpha[:, 0].copy()
    for h in range(t_hops):
        baseline = ema.copy()
        ratio_db = 10.0 * np.log10((p_alpha[:, h] + 1e-8) / (baseline + 1e-8))
        out[:, h] = np.where(nonzero[:, h], ratio_db, 0.0)
        ema = (1.0 - a_ema) * ema + a_ema * p_alpha[:, h]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_ten_features_v2(
    p_v3: np.ndarray,
    eeg_mh_scores: np.ndarray,
    gaze_dir_head: np.ndarray,
    gaze_valid: np.ndarray,
    imu_rel_yaw: np.ndarray,
    imu_gyro_yaw: np.ndarray,
    imu_valid: np.ndarray,
    *,
    eeg_btc: np.ndarray | None = None,
    include_alpha: bool = True,
    include_kl: bool = True,
    hop_samples: int = 32,
    cand_az_deg: tuple[float, ...] = MAESTRO_SPEAKER_AZIMUTH_DEG,
) -> np.ndarray:
    """Build 16/17/18-dim TEN features with optional `alpha_change_db` and `short_long_kl`."""
    base = build_ten_features(
        p_v3, eeg_mh_scores, gaze_dir_head, gaze_valid, imu_rel_yaw, imu_gyro_yaw, imu_valid,
        hop_samples=hop_samples, cand_az_deg=cand_az_deg,
    )
    bsz, t_hops, k_cand, _ = base.shape
    extra: list[np.ndarray] = []
    if include_alpha:
        if eeg_btc is not None:
            alpha_db = compute_prefix_causal_alpha_change_db(eeg_btc, hop_samples=hop_samples)[:, :t_hops]
            alpha_k = np.repeat(alpha_db[:, :, None], k_cand, axis=-1)
        else:
            alpha_k = np.zeros((bsz, t_hops, k_cand), dtype=np.float32)
        extra.append(alpha_k[..., None])
    if include_kl:
        p_1s = np.clip(base[:, :, :, 5], 1e-6, 1.0)
        p_10s = np.clip(base[:, :, :, 8], 1e-6, 1.0)
        kl_1_10 = np.sum(p_1s * np.log(p_1s / p_10s), axis=-1, keepdims=True)
        kl_k = np.repeat(kl_1_10, k_cand, axis=-1)
        extra.append(kl_k[..., None])
    if not extra:
        return base
    out = np.concatenate([base] + extra, axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_three_phase_dest_targets(
    y_pre: np.ndarray,
    y_post: np.ndarray,
    h_switch: np.ndarray,
    *,
    n_hops: int = 60,
    k_cand: int = 4,
    overlap_hops: int = 6,
) -> np.ndarray:
    """Build `(B, T, K)` 3-phase soft dual-encoding targets (Carta et al., PLOS Biology 2026)."""
    bsz = len(y_pre)
    soft = np.zeros((bsz, int(n_hops), int(k_cand)), dtype=np.float32)
    ov = max(1, int(overlap_hops))
    for i in range(bsz):
        h0 = int(np.clip(int(h_switch[i]), 0, int(n_hops)))
        yp0 = int(y_pre[i])
        yp1 = int(y_post[i])
        soft[i, :h0, yp0] = 1.0
        h_end = min(int(n_hops), h0 + ov)
        for t in range(h0, h_end):
            alpha_t = float(t - h0 + 1) / float(ov + 1)
            soft[i, t, yp0] += 1.0 - alpha_t
            soft[i, t, yp1] += alpha_t
        if h_end < int(n_hops):
            soft[i, h_end:, yp1] = 1.0
    return soft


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
        # 2-state linear-chain CRF transition matrix over [STEADY=0, TRANSITION=1]
        self.crf_trans = nn.Parameter(torch.tensor([[1.5, -1.5], [-0.5, 1.5]], dtype=torch.float32))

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


def compute_ten_crf_nll(
    hazard_logit_bt: torch.Tensor,
    y_hazard_bt: torch.Tensor,
    crf_trans: torch.Tensor,
) -> torch.Tensor:
    """Exact 2-state linear-chain CRF negative log-likelihood over `[STEADY=0, TRANSITION=1]`."""
    hl = hazard_logit_bt.float()
    bsz, n_t = hl.shape
    emit = torch.stack([-0.5 * hl, 0.5 * hl], dim=-1)  # (B, T, 2)
    y_seq = (y_hazard_bt > 0.5).long()
    trans = crf_trans.float()

    # Gold sequence score
    gold = torch.gather(emit, 2, y_seq.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    if n_t > 1:
        gold = gold + trans[y_seq[:, :-1], y_seq[:, 1:]].sum(dim=1)

    # Forward partition function log Z
    alpha = emit[:, 0, :]  # (B, 2)
    for t in range(1, n_t):
        alpha = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0), dim=1) + emit[:, t, :]
    log_z = torch.logsumexp(alpha, dim=-1)
    return ((log_z - gold) / float(max(1, n_t))).mean()


def compute_ten_loss_v2(
    out: dict[str, torch.Tensor],
    y_dest_soft_btk: torch.Tensor,
    y_hazard_bt: torch.Tensor,
    crf_trans: torch.Tensor | None = None,
    *,
    use_crf: bool = True,
    lambda_dest: float = 1.0,
    lambda_hazard: float = 0.7,
    lambda_crf: float = 0.5,
    lambda_temporal: float = 0.25,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Soft destination supervision + optional 2-state binary CRF TEN loss."""
    dest_lg = out["dest_logits"].float()
    log_probs = F.log_softmax(dest_lg, dim=-1)
    loss_dest = -(y_dest_soft_btk.float() * log_probs).sum(dim=-1).mean()

    haz_lg = out["hazard_logit"].float()
    pw = haz_lg.new_tensor([float(pos_weight)])
    loss_haz = F.binary_cross_entropy_with_logits(haz_lg, y_hazard_bt.float(), pos_weight=pw)
    loss_crf = compute_ten_crf_nll(haz_lg, y_hazard_bt, crf_trans) if (use_crf and crf_trans is not None) else haz_lg.new_zeros(())

    dp = out["dest_probs"][:, 1:] - out["dest_probs"][:, :-1]
    steady_w = (1.0 - y_hazard_bt[:, 1:].float()).unsqueeze(-1)
    loss_temp = (dp.pow(2) * steady_w).mean()
    return (
        float(lambda_dest) * loss_dest
        + float(lambda_hazard) * loss_haz
        + float(lambda_crf) * loss_crf
        + float(lambda_temporal) * loss_temp
    )
