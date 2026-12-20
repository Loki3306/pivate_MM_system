"""V3 Rich Latent Unified Multimodal Network (`V3RichLatentUnifiedNet`, ~110k params).

Combines richer per-hop (`0.5s`), per-candidate features `(B, T_hops, K, 26)`:
  - Multi-horizon EEG-audio scores + permutation-invariant sharpness:
    `[s_ea_2s, s_ea_5s, s_ea_10s, ea_margin, ea_std]` (5 dims)
  - Full 14-dim headset-frame `CANDIDATE_REL_FEATURE_NAMES` (14 dims, including
    `q_gaze`, `q_doa`, `q_imu`, and `head_motion_toward_cand`)
  - Trailing 8-ch IMU motion & relative-yaw alignment descriptors
    `[imu_yaw_rate_tail, imu_yaw_rate_abs_tail, imu_delta_yaw_proj_tail,
      imu_ry_cos_align_tail, imu_ry_sin_align_tail]` (5 dims)
  - Fast 0.5s gaze & IMU alignment/turn cues `[s_gaze_cue, s_imu_cue]` (2 dims)

Architecture (strictly causal across time, permutation-equivariant across K):
  1. Token encoder: `Linear(26 -> 32) + LayerNorm + GELU` + 2-layer Set-Attention
  2. Strictly causal 2-layer per-candidate `nn.GRU(32 -> 64)`
  3. Post-GRU 2-layer Set-Attention + `logit_head` + `switch_head`

Exposes `forward_sequence(x_bktd, cand_mask=None)` and online streaming
`step(x_bkd, h_prev=None, cand_mask=None)` with exact step-by-step equivalence.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.preprocessing.candidate_relative_geometry import (
    CANDIDATE_REL_FEATURE_NAMES,
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_imu_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS

_G_IDX = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
_S_IDX = {name: i for i, name in enumerate(SLOW_CHANNELS)}
_F_IDX = {name: i for i, name in enumerate(FAST_CHANNELS)}

V3_HOP_FEATURE_NAMES: tuple[str, ...] = (
    "s_ea_2s",
    "s_ea_5s",
    "s_ea_10s",
    "ea_margin",
    "ea_std",
    *CANDIDATE_REL_FEATURE_NAMES,
    "imu_yaw_rate_tail",
    "imu_yaw_rate_abs_tail",
    "imu_delta_yaw_proj_tail",
    "imu_ry_cos_align_tail",
    "imu_ry_sin_align_tail",
    "s_gaze_cue",
    "s_imu_cue",
)
V3_HOP_FEATURE_DIM: int = len(V3_HOP_FEATURE_NAMES)  # 26
assert V3_HOP_FEATURE_DIM == 26

# Modality channel groups for clean modality dropout and interpretability
V3_EEG_FEAT_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4)
V3_GAZE_FEAT_INDICES: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 16, 24)
V3_IMU_FEAT_INDICES: tuple[int, ...] = (13, 14, 15, 18, 19, 20, 21, 22, 23, 25)
V3_GAZE_IMU_FEAT_INDICES: tuple[int, ...] = (11, 12)
V3_DOA_CONF_INDEX: int = 17


def _compute_ea_sharpness(
    s_ea: torch.Tensor,
    cand_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute permutation-invariant `(ea_margin, ea_std)` over active candidates."""
    n_cand = s_ea.shape[-1]
    if cand_mask is None:
        mask = torch.ones_like(s_ea, dtype=torch.bool)
    else:
        mask = cand_mask.to(device=s_ea.device, dtype=torch.bool)
    maskf = mask.to(s_ea.dtype)
    n_act = maskf.sum(dim=-1, keepdim=True).clamp(min=1.0)

    if n_cand >= 2:
        ea_sorted, _ = torch.sort(s_ea.masked_fill(~mask, -1e4), dim=-1, descending=True)
        ea_margin = (ea_sorted[..., 0] - ea_sorted[..., 1]).clamp(min=0.0).unsqueeze(-1).expand_as(s_ea)
    else:
        ea_margin = torch.zeros_like(s_ea)

    ea_mean = (s_ea * maskf).sum(dim=-1, keepdim=True) / n_act
    ea_var = (((s_ea - ea_mean) ** 2) * maskf).sum(dim=-1, keepdim=True) / n_act
    ea_std = torch.sqrt(ea_var + 1e-8).expand_as(s_ea)
    return ea_margin * maskf, ea_std * maskf


def _compute_fast_gaze_imu_cues(
    gaze_dir_head: torch.Tensor,
    gaze_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    *,
    imu_gyro_head: torch.Tensor | None = None,
    imu_valid: torch.Tensor | None = None,
    hop_samples: int = 32,
    cand_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal trailing-hop (`0.5s`) gaze cosine & IMU turn cues `(B, K)`."""
    bsz, t_len, _ = gaze_dir_head.shape
    n_cand = cand_dir_head.shape[1]
    device = gaze_dir_head.device
    dtype = gaze_dir_head.dtype
    s0 = max(0, t_len - max(1, int(hop_samples)))

    g_sl = gaze_dir_head[:, s0:t_len, :]
    gv_sl = gaze_valid[:, s0:t_len].to(dtype)
    if cand_dir_head.ndim == 3:
        d_k = cand_dir_head
    else:
        d_k = cand_dir_head[:, :, -1, :]
    d_unit = d_k / torch.linalg.norm(d_k, dim=-1, keepdim=True).clamp(min=1e-6)

    doa_c = doa_conf.to(dtype).clamp(0.0, 1.0)
    if cand_mask is not None:
        doa_c = doa_c * cand_mask.to(device=device, dtype=dtype)

    cos_t = torch.einsum("btd,bkd->btk", g_sl, d_unit)  # (B, T_hop, K)
    gv_exp = gv_sl.unsqueeze(-1)
    gv_sum = gv_exp.sum(dim=1).clamp(min=1.0)
    q_g = gv_sl.mean(dim=1, keepdim=True).expand(bsz, n_cand)
    gaze_cue = ((cos_t * gv_exp).sum(dim=1) / gv_sum) * (q_g > 0.0).to(dtype) * doa_c

    if imu_gyro_head is not None and imu_valid is not None:
        ig_sl = imu_gyro_head[:, s0:t_len, :]
        iv_sl = imu_valid[:, s0:t_len].to(dtype)
        iv_sum = iv_sl.sum(dim=1, keepdim=True).clamp(min=1.0)
        q_i = iv_sl.mean(dim=1, keepdim=True).expand(bsz, n_cand)
        g_cross_d = torch.linalg.cross(g_sl.unsqueeze(2), d_unit.unsqueeze(1), dim=-1)  # (B, T_hop, K, 3)
        hm_t = (ig_sl.unsqueeze(2) * g_cross_d).sum(dim=-1)  # (B, T_hop, K)
        yaw_hm_t = ig_sl[:, :, 1:2] * d_unit[:, :, 0].unsqueeze(1)
        turn_t = torch.where(gv_sl.unsqueeze(-1) > 0.5, hm_t, yaw_hm_t)
        imu_cue = ((turn_t * iv_sl.unsqueeze(-1)).sum(dim=1) / iv_sum) * (q_i > 0.0).to(dtype) * doa_c
    else:
        imu_cue = torch.zeros((bsz, n_cand), device=device, dtype=dtype)

    if cand_mask is not None:
        m_f = cand_mask.to(device=device, dtype=dtype)
        gaze_cue = gaze_cue * m_f
        imu_cue = imu_cue * m_f
    return (
        torch.nan_to_num(gaze_cue, nan=0.0, posinf=0.0, neginf=0.0),
        torch.nan_to_num(imu_cue, nan=0.0, posinf=0.0, neginf=0.0),
    )


def build_v3_single_hop_features(
    *,
    s_ea_2s: torch.Tensor,
    s_ea_5s: torch.Tensor,
    s_ea_10s: torch.Tensor,
    gaze_dir_head: torch.Tensor,
    gaze_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    imu_gyro_head: torch.Tensor | None = None,
    imu_acc_head: torch.Tensor | None = None,
    imu_valid: torch.Tensor | None = None,
    imu_rel_yaw: torch.Tensor | None = None,
    s_gaze: torch.Tensor | None = None,
    s_imu: torch.Tensor | None = None,
    cand_mask: torch.Tensor | None = None,
    fs: float = 64.0,
    hop_samples: int = 32,
    stride: int = 4,
    validate_linear_acc: bool = True,
) -> torch.Tensor:
    """Build single-hop `(B, K, 26)` feature tensor from causal trailing buffers.

    Inputs:
      - `s_ea_2s, s_ea_5s, s_ea_10s`: `(B, K)` multi-horizon EEG-audio scores
      - `gaze_dir_head`: `(B, T_buf, 3)`, `gaze_valid`: `(B, T_buf)`
      - `cand_dir_head`: `(B, K, 3)`, `doa_conf`: `(B, K)`
      - Optional IMU tensors over `T_buf`: `imu_gyro_head (B, T_buf, 3)` [rad/s],
        `imu_acc_head (B, T_buf, 3)` [gravity-removed m/s^2], `imu_valid (B, T_buf)`,
        `imu_rel_yaw (B, T_buf)` [rad].
    """
    bsz, n_cand = s_ea_10s.shape
    device = s_ea_10s.device
    dtype = torch.float32

    e2 = s_ea_2s.to(dtype)
    e5 = s_ea_5s.to(dtype)
    e10 = s_ea_10s.to(dtype)
    ea_margin, ea_std = _compute_ea_sharpness(e10, cand_mask=cand_mask)

    g_dir = gaze_dir_head.to(device=device, dtype=dtype)
    g_val = gaze_valid.to(device=device, dtype=dtype)
    c_dir = cand_dir_head.to(device=device, dtype=dtype)
    doa_c = doa_conf.to(device=device, dtype=dtype)
    ig = imu_gyro_head.to(device=device, dtype=dtype) if imu_gyro_head is not None else None
    ia = imu_acc_head.to(device=device, dtype=dtype) if imu_acc_head is not None else None
    iv = imu_valid.to(device=device, dtype=dtype) if imu_valid is not None else None
    ry = imu_rel_yaw.to(device=device, dtype=dtype) if imu_rel_yaw is not None else None
    cm = cand_mask.to(device=device, dtype=torch.bool) if cand_mask is not None else None

    rel_14 = compute_candidate_relative_features(
        g_dir,
        g_val,
        c_dir,
        doa_c,
        imu_gyro_head=ig,
        imu_acc_head=ia,
        imu_valid=iv,
        fs=float(fs),
        cand_mask=cm,
        validate_linear_acc=bool(validate_linear_acc),
    )

    if ig is not None and iv is not None:
        ia_in = ia if ia is not None else torch.zeros_like(ig)
        ry_in = ry if ry is not None else torch.zeros_like(iv)
        imu_seq_8 = compute_imu_candidate_relative_sequence(
            ig,
            ia_in,
            iv,
            c_dir,
            doa_c,
            imu_rel_yaw=ry_in,
            fs=float(fs),
            stride=int(stride),
            cand_mask=cm,
        )  # (B, K, 8, T_sub)
        q_tail = max(1, min(int(imu_seq_8.shape[-1]), max(2, int(imu_seq_8.shape[-1]) // 4)))
        imu_tail_8 = imu_seq_8[:, :, :, -q_tail:].mean(dim=-1)  # (B, K, 8)
        imu_desc_5 = imu_tail_8[:, :, [0, 1, 2, 6, 7]]
    else:
        imu_desc_5 = torch.zeros((bsz, n_cand, 5), device=device, dtype=dtype)

    if s_gaze is None or s_imu is None:
        g_cue_auto, i_cue_auto = _compute_fast_gaze_imu_cues(
            g_dir,
            g_val,
            c_dir,
            doa_c,
            imu_gyro_head=ig,
            imu_valid=iv,
            hop_samples=int(hop_samples),
            cand_mask=cm,
        )
        g_cue = g_cue_auto if s_gaze is None else s_gaze.to(device=device, dtype=dtype)
        i_cue = i_cue_auto if s_imu is None else s_imu.to(device=device, dtype=dtype)
    else:
        g_cue = s_gaze.to(device=device, dtype=dtype)
        i_cue = s_imu.to(device=device, dtype=dtype)

    out = torch.cat(
        [
            torch.stack([e2, e5, e10, ea_margin, ea_std], dim=-1),
            rel_14,
            imu_desc_5,
            torch.stack([g_cue, i_cue], dim=-1),
        ],
        dim=-1,
    )
    out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if cm is not None:
        out = out * cm.unsqueeze(-1).to(dtype)
    return out


def build_v3_hop_features_from_cache(
    ea_np: dict[int, np.ndarray],
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    *,
    hop_samples: int = 32,
    trail_samples: int = 128,
    stride: int = 4,
    batch_windows: int = 512,
    validate_linear_acc: bool = True,
) -> np.ndarray:
    """Compute `(N, T_hops, K, 26)` per-hop rich features for cached 10s windows.

    Strictly causal at every hop `h`: features for hop `h` (`t_end = (h + 1) * hop_samples`)
    read only `[max(0, t_end - trail_samples) : t_end]` from gaze and IMU sequences.
    """
    n_win, t_total, _ = seq_c.shape
    n_hops = t_total // int(hop_samples)
    n_cand = int(ea_np[640].shape[1])

    g_unit_np, g_val_np = extract_headset_gaze_unit_vectors(seq_c)
    c_dirs_1 = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], dtype=np.float32))
    ig_np = np.deg2rad(
        imu_f[:, :, [_F_IDX["gx_corr_s"], _F_IDX["gy_corr_s"], _F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    ia_np = (
        imu_f[:, :, [_F_IDX["acc_dyn_x_s"], _F_IDX["acc_dyn_y_s"], _F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    iv_np = ((imu_s[:, :, _S_IDX["sample_valid"]] > 0.5) & has_imu[:, None]).astype(np.float32)
    ry_np = imu_s[:, :, _S_IDX["rel_yaw_rad"]].astype(np.float32)

    out = np.zeros((n_win, n_hops, n_cand, V3_HOP_FEATURE_DIM), dtype=np.float32)
    e2_all = torch.from_numpy(np.asarray(ea_np[128], dtype=np.float32))
    e5_all = torch.from_numpy(np.asarray(ea_np[320], dtype=np.float32))
    e10_all = torch.from_numpy(np.asarray(ea_np[640], dtype=np.float32))
    c_dirs_t = torch.from_numpy(c_dirs_1)

    with torch.no_grad():
        for w0 in range(0, n_win, int(batch_windows)):
            w1 = min(n_win, w0 + int(batch_windows))
            bw = w1 - w0
            g_b = torch.from_numpy(g_unit_np[w0:w1])
            gv_b = torch.from_numpy(g_val_np[w0:w1].astype(np.float32))
            ig_b = torch.from_numpy(ig_np[w0:w1])
            ia_b = torch.from_numpy(ia_np[w0:w1])
            iv_b = torch.from_numpy(iv_np[w0:w1])
            ry_b = torch.from_numpy(ry_np[w0:w1])

            e2_b = e2_all[w0:w1]
            e5_b = e5_all[w0:w1]
            e10_b = e10_all[w0:w1]
            c_b = c_dirs_t.unsqueeze(0).expand(bw, n_cand, 3)
            doa_b = torch.ones((bw, n_cand), dtype=torch.float32)

            for h in range(n_hops):
                t_end = (h + 1) * int(hop_samples)
                s0 = max(0, t_end - int(trail_samples))
                ry_sl = ry_b[:, s0:t_end] - ry_b[:, s0 : s0 + 1]
                feat_h = build_v3_single_hop_features(
                    s_ea_2s=e2_b,
                    s_ea_5s=e5_b,
                    s_ea_10s=e10_b,
                    gaze_dir_head=g_b[:, s0:t_end],
                    gaze_valid=gv_b[:, s0:t_end],
                    cand_dir_head=c_b,
                    doa_conf=doa_b,
                    imu_gyro_head=ig_b[:, s0:t_end],
                    imu_acc_head=ia_b[:, s0:t_end],
                    imu_valid=iv_b[:, s0:t_end],
                    imu_rel_yaw=ry_sl,
                    hop_samples=int(hop_samples),
                    stride=int(stride),
                    validate_linear_acc=bool(validate_linear_acc),
                )
                out[w0:w1, h] = feat_h.numpy()

    return out


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
    pos_weight: float = 8.0,
) -> torch.Tensor:
    """Numerically stable sigmoid focal loss with positive-class weighting."""
    lg = logits.float()
    tgt = targets.float()
    bce = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none")
    p = torch.sigmoid(lg)
    p_t = tgt * p + (1.0 - tgt) * (1.0 - p)
    focal_factor = (1.0 - p_t).clamp(min=0.0) ** float(gamma)
    alpha_t = tgt * float(alpha) + (1.0 - tgt) * (1.0 - float(alpha))
    weight_t = tgt * float(pos_weight) + (1.0 - tgt)
    return (alpha_t * weight_t * focal_factor * bce).mean()


def apply_v3_modality_dropout(
    x_bktd: torch.Tensor,
    p_eeg: float = 0.10,
    p_gaze: float = 0.20,
    p_imu: float = 0.15,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Zero out dropped modalities per sample in `x_bktd` `(B, ..., K, 26)`.

    Never drops all three modalities simultaneously for a sample (unless explicitly
    all three probabilities are >= 1.0 and only one modality exists? Wait: even when
    sampling independently, if all 3 trigger simultaneously, EEG is preserved so the
    sample is never completely empty; when a single modality has p=1.0 and others 0.0,
    that modality is deterministically zeroed and the remaining modalities survive).
    """
    if x_bktd.shape[-1] != V3_HOP_FEATURE_DIM:
        raise ValueError(f"Expected last dim {V3_HOP_FEATURE_DIM}, got {x_bktd.shape[-1]}")

    bsz = x_bktd.shape[0]
    device = x_bktd.device
    out = x_bktd.clone()

    def _draw(prob: float) -> torch.Tensor:
        if prob <= 0.0:
            return torch.zeros((bsz,), device=device, dtype=torch.bool)
        if prob >= 1.0:
            return torch.ones((bsz,), device=device, dtype=torch.bool)
        return torch.rand((bsz,), generator=generator, device=device) < float(prob)

    drop_eeg = _draw(float(p_eeg))
    drop_gaze = _draw(float(p_gaze))
    drop_imu = _draw(float(p_imu))

    # Guard: never blind a sample completely across all three modalities
    all_drop = drop_eeg & drop_gaze & drop_imu
    if bool(all_drop.any()):
        drop_eeg = drop_eeg & (~all_drop)

    view_shape = (bsz,) + (1,) * (out.ndim - 2) + (1,)
    if bool(drop_eeg.any()):
        keep_eeg = (~drop_eeg).to(out.dtype).view(view_shape)
        out[..., list(V3_EEG_FEAT_INDICES)] = out[..., list(V3_EEG_FEAT_INDICES)] * keep_eeg
    if bool(drop_gaze.any()):
        keep_gaze = (~drop_gaze).to(out.dtype).view(view_shape)
        out[..., list(V3_GAZE_FEAT_INDICES)] = out[..., list(V3_GAZE_FEAT_INDICES)] * keep_gaze
    if bool(drop_imu.any()):
        keep_imu = (~drop_imu).to(out.dtype).view(view_shape)
        out[..., list(V3_IMU_FEAT_INDICES)] = out[..., list(V3_IMU_FEAT_INDICES)] * keep_imu

    drop_interaction = drop_gaze | drop_imu
    if bool(drop_interaction.any()):
        keep_inter = (~drop_interaction).to(out.dtype).view(view_shape)
        out[..., list(V3_GAZE_IMU_FEAT_INDICES)] = out[..., list(V3_GAZE_IMU_FEAT_INDICES)] * keep_inter

    return out


class V3RichLatentUnifiedNet(nn.Module):
    """Causal candidate-equivariant SetAttention + 2-layer GRU + SetAttention (~110k params)."""

    def __init__(
        self,
        *,
        in_dim: int = V3_HOP_FEATURE_DIM,
        d_tok: int = 32,
        hidden_size: int = 64,
        gru_layers: int = 2,
        n_heads: int = 4,
        pre_set_layers: int = 2,
        post_set_layers: int = 2,
        dim_feedforward_tok: int = 32,
        dim_feedforward_post: int = 64,
        dropout: float = 0.1,
        use_modality_gate: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_tok = int(d_tok)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(gru_layers)
        self.use_modality_gate = bool(use_modality_gate)

        if self.use_modality_gate:
            self.eeg_idx = list(V3_EEG_FEAT_INDICES) + list(range(V3_HOP_FEATURE_DIM, self.in_dim))
            self.gaze_idx = list(V3_GAZE_FEAT_INDICES) + [V3_DOA_CONF_INDEX]
            self.imu_idx = list(V3_IMU_FEAT_INDICES) + list(V3_GAZE_IMU_FEAT_INDICES)
            self.eeg_in = nn.Sequential(nn.Linear(len(self.eeg_idx), self.d_tok), nn.LayerNorm(self.d_tok), nn.GELU())
            self.gaze_in = nn.Sequential(nn.Linear(len(self.gaze_idx), self.d_tok), nn.LayerNorm(self.d_tok), nn.GELU())
            self.imu_in = nn.Sequential(nn.Linear(len(self.imu_idx), self.d_tok), nn.LayerNorm(self.d_tok), nn.GELU())
            # Permutation-invariant reliability gate over [ea_margin(3), ea_std(4), q_gaze(9), q_imu(13), doa_conf(17)]
            self.rel_idx = [3, 4, 9, 13, 17]
            self.mod_gate = nn.Sequential(
                nn.Linear(len(self.rel_idx) * 2, 16),
                nn.GELU(),
                nn.Linear(16, 3),
            )
            self.tok_in = None
        else:
            self.tok_in = nn.Sequential(
                nn.Linear(self.in_dim, self.d_tok),
                nn.LayerNorm(self.d_tok),
                nn.GELU(),
            )
        pre_layer = nn.TransformerEncoderLayer(
            d_model=self.d_tok,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward_tok),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pre_set_attn = nn.TransformerEncoder(
            pre_layer,
            num_layers=int(pre_set_layers),
            enable_nested_tensor=False,
        )

        self.gru = nn.GRU(
            input_size=self.d_tok,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=(float(dropout) if self.num_layers > 1 else 0.0),
        )

        post_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward_post),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.post_set_attn = nn.TransformerEncoder(
            post_layer,
            num_layers=int(post_set_layers),
            enable_nested_tensor=False,
        )

        self.logit_head = nn.Linear(self.hidden_size, 1)
        self.switch_head = nn.Sequential(
            nn.Linear(self.hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _normalize_cand_mask(
        cand_mask: torch.Tensor | None,
        bsz: int,
        t_hops: int,
        n_cand: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if cand_mask is None:
            return None
        m = cand_mask.to(device=device).bool()
        if m.ndim == 2:
            if tuple(m.shape) != (bsz, n_cand):
                raise ValueError(f"cand_mask must be (B, K)={(bsz, n_cand)}, got {tuple(m.shape)}")
            return m.unsqueeze(1).expand(bsz, t_hops, n_cand)
        if m.ndim == 3:
            if tuple(m.shape) != (bsz, t_hops, n_cand):
                raise ValueError(f"cand_mask must be (B, T, K)={(bsz, t_hops, n_cand)}, got {tuple(m.shape)}")
            return m
        raise ValueError(f"cand_mask must have 2 or 3 dims, got {m.ndim}")

    def _encode_pre_tokens(
        self,
        x_bktd: torch.Tensor,
        mask_btk: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, t_hops, n_cand, _ = x_bktd.shape
        if mask_btk is not None:
            x_clean = torch.where(mask_btk.unsqueeze(-1), x_bktd, torch.zeros_like(x_bktd))
        else:
            x_clean = x_bktd
        if self.use_modality_gate:
            e_eeg = self.eeg_in(x_clean[..., self.eeg_idx])
            e_gaz = self.gaze_in(x_clean[..., self.gaze_idx])
            e_imu = self.imu_in(x_clean[..., self.imu_idx])
            rel = x_clean[..., self.rel_idx]
            if mask_btk is not None:
                m_f = mask_btk.unsqueeze(-1).to(rel.dtype)
                n_act = m_f.sum(dim=2).clamp(min=1.0)
                r_mean = (rel * m_f).sum(dim=2) / n_act
                r_max = rel.masked_fill(~mask_btk.unsqueeze(-1), -1e4).max(dim=2).values
            else:
                r_mean = rel.mean(dim=2)
                r_max = rel.max(dim=2).values
            w_mod = torch.softmax(self.mod_gate(torch.cat([r_mean, r_max], dim=-1)), dim=-1)  # (B, T, 3)
            tok_b = (
                w_mod[:, :, 0:1, None] * e_eeg
                + w_mod[:, :, 1:2, None] * e_gaz
                + w_mod[:, :, 2:3, None] * e_imu
            )
            tok = tok_b.reshape(bsz * t_hops, n_cand, self.d_tok)
        else:
            assert self.tok_in is not None
            tok = self.tok_in(x_clean).reshape(bsz * t_hops, n_cand, self.d_tok)
        if mask_btk is not None:
            m_flat = mask_btk.reshape(bsz * t_hops, n_cand).bool()
            tok = tok * m_flat.unsqueeze(-1).to(tok.dtype)
            h_tok = self.pre_set_attn(tok, src_key_padding_mask=~m_flat)
            h_tok = h_tok * m_flat.unsqueeze(-1).to(h_tok.dtype)
        else:
            h_tok = self.pre_set_attn(tok)
        return h_tok.reshape(bsz, t_hops, n_cand, self.d_tok)

    def _decode_post_tokens(
        self,
        h_btkd: torch.Tensor,
        mask_btk: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        bsz, t_hops, n_cand, d_hid = h_btkd.shape
        tok = h_btkd.reshape(bsz * t_hops, n_cand, d_hid)

        if mask_btk is not None:
            m_flat = mask_btk.reshape(bsz * t_hops, n_cand).bool()
            h_ctx = self.post_set_attn(tok, src_key_padding_mask=~m_flat)
            m_f = m_flat.to(h_ctx.dtype)
            n_act = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (h_ctx * m_f.unsqueeze(-1)).sum(dim=1) / n_act
            logits = self.logit_head(h_ctx).squeeze(-1).masked_fill(~m_flat, -1e4)
            probs = F.softmax(logits, dim=-1) * m_f
        else:
            h_ctx = self.post_set_attn(tok)
            pooled = h_ctx.mean(dim=1)
            logits = self.logit_head(h_ctx).squeeze(-1)
            probs = F.softmax(logits, dim=-1)

        switch_logit = self.switch_head(pooled).squeeze(-1).reshape(bsz, t_hops)
        switch_prob = torch.sigmoid(switch_logit)
        return {
            "logits": logits.reshape(bsz, t_hops, n_cand),
            "probs": probs.reshape(bsz, t_hops, n_cand),
            "switch_logit": switch_logit,
            "switch_prob": switch_prob,
        }

    def forward_sequence(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run strictly causal sequence inference on `(B, T_hops, K, D_in)`."""
        if x_bktd.ndim != 4 or x_bktd.shape[-1] != self.in_dim:
            raise ValueError(f"Expected (B, T_hops, K, {self.in_dim}), got {tuple(x_bktd.shape)}")
        bsz, t_hops, n_cand, _ = x_bktd.shape
        mask_btk = self._normalize_cand_mask(cand_mask, bsz, t_hops, n_cand, x_bktd.device)

        h_pre = self._encode_pre_tokens(x_bktd, mask_btk)
        gru_in = h_pre.permute(0, 2, 1, 3).reshape(bsz * n_cand, t_hops, self.d_tok)
        gru_out, _ = self.gru(gru_in)
        h_btkd = gru_out.reshape(bsz, n_cand, t_hops, self.hidden_size).permute(0, 2, 1, 3)
        return self._decode_post_tokens(h_btkd, mask_btk)

    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Online single-hop step on `(B, K, D_in)` returning `(outputs, h_next)`."""
        if x_bkd.ndim != 3 or x_bkd.shape[-1] != self.in_dim:
            raise ValueError(f"Expected (B, K, {self.in_dim}), got {tuple(x_bkd.shape)}")
        bsz, n_cand, _ = x_bkd.shape
        mask_btk = self._normalize_cand_mask(cand_mask, bsz, 1, n_cand, x_bkd.device)

        h_in: torch.Tensor | None
        if h_prev is None:
            h_in = None
        elif h_prev.ndim == 4:
            h_in = h_prev.reshape(self.num_layers, bsz * n_cand, self.hidden_size)
        elif h_prev.ndim == 3:
            h_in = h_prev
        else:
            raise ValueError(f"h_prev must be 3D or 4D, got {h_prev.ndim}D")

        h_pre = self._encode_pre_tokens(x_bkd.unsqueeze(1), mask_btk)  # (B, 1, K, d_tok)
        gru_in = h_pre.permute(0, 2, 1, 3).reshape(bsz * n_cand, 1, self.d_tok)
        gru_out, h_next_flat = self.gru(gru_in, h_in)
        h_btkd = gru_out.reshape(bsz, n_cand, 1, self.hidden_size).permute(0, 2, 1, 3)
        out_seq = self._decode_post_tokens(h_btkd, mask_btk)
        out = {k: v.squeeze(1) for k, v in out_seq.items()}
        h_next = h_next_flat.reshape(self.num_layers, bsz, n_cand, self.hidden_size)
        return out, h_next

    def forward(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_sequence(x_bktd, cand_mask=cand_mask)


def causal_standardize_v3_trajectories(
    x_btkd: np.ndarray,
    *,
    alpha: float = 0.08,
    eps: float = 1e-4,
) -> np.ndarray:
    """Strictly causal candidate-equivariant running standardization of V3 trajectories.

    Normalizes unbounded continuous EEG & IMU channels (`0, 1, 2, 19, 20, 21` and any
    extra dims `>= 26`) using causal EMA mean/std over `<= t` across candidates `K`.
    Preserves exact `0.0` neutrality and `0.00e+00` future leakage.
    """
    arr = np.asarray(x_btkd, dtype=np.float32)
    out = arr.copy()
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return out
    d_in = arr.shape[-1]
    norm_idx = [0, 1, 2, 19, 20, 21] + list(range(V3_HOP_FEATURE_DIM, d_in))
    sub = arr[..., norm_idx].astype(np.float64)  # (B, T, K, D_sub)
    nonzero = np.max(np.abs(sub), axis=(2, 3), keepdims=True) > 1e-10
    bsz, n_t, _, d_sub = sub.shape
    a = float(alpha)

    mu = np.mean(sub[:, 0, :, :], axis=1, keepdims=True)  # (B, 1, D_sub)
    var = np.var(sub[:, 0, :, :], axis=1, keepdims=True) + float(eps)
    res = np.zeros_like(sub)
    for t in range(n_t):
        x_t = sub[:, t, :, :]  # (B, K, D_sub)
        if t > 0:
            m_t = np.mean(x_t, axis=1, keepdims=True)
            v_t = np.mean((x_t - mu) ** 2, axis=1, keepdims=True)
            mu = (1.0 - a) * mu + a * m_t
            var = (1.0 - a) * var + a * v_t
        z_t = (x_t - mu) / np.sqrt(var + float(eps))
        res[:, t, :, :] = np.where(nonzero[:, t, :, :], np.clip(z_t, -5.0, 5.0), 0.0)
    out[..., norm_idx] = res.astype(np.float32)
    return out
