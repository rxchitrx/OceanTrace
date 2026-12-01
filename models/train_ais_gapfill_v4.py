#!/usr/bin/env python3
"""
OceanTrace Dark-Vessel Gap-Fill Bi-LSTM v4 (TCN + Bi-LSTM + 3-Layer Transformer + Uncertainty Corridor).

Upgrades over v3 (designed to reuse ais-lstm-v2 cleanly with zero dataset rebuild):
  1. Multi-scale 1D Conv (TCN) denoising front-end (kernels 3, 5, 7) before Bi-LSTM.
  2. Global Track Kinematics FiLM conditioning (ocean-agnostic, works identically on 2020 & 2010 SAR).
  3. 2-Layer Bi-LSTM (h=256) + 3-Layer Pre-Norm Transformer Encoder (8 heads + sinusoidal PE).
  4. Calibrated 2D Gaussian Uncertainty Corridor head (mu_x, mu_y, sigma_x, sigma_y, rho) for SAR matching.
  5. Heteroscedastic 2D Gaussian NLL + Huber position loss (with NLL warmup for stability).
  6. Boundary-anchored 1st-order velocity + 2nd-order acceleration physics loss.
  7. BRITS / BF-BiLSTM forward-backward consistency loss on auxiliary forward/backward heads.
  8. SAITS-style auxiliary observed-ping reconstruction + Sparse-Ping 2010 AIS dropout augmentation.
  9. Hard-maneuver per-sample loss weighting (upweights curved/accelerating gaps by Spline error).
 10. 70-epoch Cosine Warmup + EMA weights + CUDA AMP (fp16) for fast, stable Kaggle T4 training.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-v2")
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-runs/run-bilstm-gapfill-v4")
DEFAULT_MLFLOW_URI = "https://dagshub.com/rxchitrx/OceanTrace.mlflow"
SEED = 42
KNOTS_PER_KM_MIN = 60.0 / 1.852


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested != "cpu":
        print(f"Requested device '{requested}' unavailable; falling back to cpu.", flush=True)
    return torch.device("cpu")


def wrap_angle_torch(dtheta: torch.Tensor) -> torch.Tensor:
    return (dtheta + math.pi) % (2.0 * math.pi) - math.pi


def compute_segment_kinematics_torch(
    pos: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized kinematics (vel, speed_kt, turn_rate, acc) for a contiguous segment [B, T, 2]."""
    vel = torch.zeros_like(pos)
    vel[:, 1:, :] = pos[:, 1:, :] - pos[:, :-1, :]
    vel[:, 0, :] = vel[:, 1, :]
    spd = torch.hypot(vel[:, :, 0], vel[:, :, 1]) * KNOTS_PER_KM_MIN
    course = torch.atan2(vel[:, :, 1], vel[:, :, 0])
    turn = torch.zeros(pos.shape[:2], dtype=pos.dtype, device=pos.device)
    turn[:, 1:] = wrap_angle_torch(course[:, 1:] - course[:, :-1])
    turn = torch.where(spd < 0.5, torch.zeros_like(turn), turn)
    acc = torch.zeros_like(vel)
    acc[:, 1:, :] = vel[:, 1:, :] - vel[:, :-1, :]
    acc[:, 0, :] = acc[:, 1, :]
    return vel, spd, turn, acc


def cubic_hermite_prior_torch(
    p0: torch.Tensor,
    v0: torch.Tensor,
    p1: torch.Tensor,
    v1: torch.Tensor,
    t_gap: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Cubic Hermite Spline (pos, vel, acc) across a blackout of length t_gap [B, t_gap, 2]."""
    dur = float(t_gap + 1)
    s = (torch.arange(1, t_gap + 1, dtype=p0.dtype, device=p0.device) / dur)[None, :, None]
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2

    dh00 = (6 * s**2 - 6 * s) / dur
    dh10 = (3 * s**2 - 4 * s + 1) / dur
    dh01 = (-6 * s**2 + 6 * s) / dur
    dh11 = (3 * s**2 - 2 * s) / dur

    d2h00 = (12 * s - 6) / (dur * dur)
    d2h10 = (6 * s - 4) / (dur * dur)
    d2h01 = (-12 * s + 6) / (dur * dur)
    d2h11 = (6 * s - 2) / (dur * dur)

    p0_u, p1_u = p0[:, None, :], p1[:, None, :]
    m0_u, m1_u = dur * v0[:, None, :], dur * v1[:, None, :]

    pos = h00 * p0_u + h10 * m0_u + h01 * p1_u + h11 * m1_u
    vel = dh00 * p0_u + dh10 * m0_u + dh01 * p1_u + dh11 * m1_u
    acc = d2h00 * p0_u + d2h10 * m0_u + d2h01 * p1_u + d2h11 * m1_u
    return pos, vel, acc


def sparse_ping_interpolate_segment(
    seg: torch.Tensor,
    drop_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simulate sparse 2010-era satellite AIS by randomly dropping interior pings in a segment [B, L, 2]
    and linearly re-interpolating between retained pings. Endpoints (0 and L-1) are always kept
    so blackout entry/exit boundaries stay intact.
    Returns (interpolated_seg [B, L, 2], dropped_mask [B, L] bool).
    """
    B, L, _ = seg.shape
    dev = seg.device
    if L <= 2 or drop_prob <= 0.0:
        return seg, torch.zeros((B, L), dtype=torch.bool, device=dev)

    keep = torch.rand((B, L), device=dev) >= drop_prob
    keep[:, 0] = True
    keep[:, -1] = True
    dropped = ~keep
    if not dropped.any():
        return seg, dropped

    idx = torch.arange(L, device=dev)[None, :].expand(B, L)
    # Prev kept index via cummax
    prev_idx = torch.where(keep, idx, torch.zeros_like(idx)).cummax(dim=1).values
    # Next kept index via flipped cummax
    rev_idx = torch.where(keep, L - 1 - idx, torch.zeros_like(idx))
    next_idx = L - 1 - torch.flip(torch.flip(rev_idx, dims=[1]).cummax(dim=1).values, dims=[1])

    p_prev = torch.gather(seg, 1, prev_idx[:, :, None].expand(-1, -1, 2))
    p_next = torch.gather(seg, 1, next_idx[:, :, None].expand(-1, -1, 2))
    denom = (next_idx - prev_idx).clamp(min=1).to(seg.dtype)
    alpha = ((idx - prev_idx).to(seg.dtype) / denom)[:, :, None]
    interp = p_prev + (p_next - p_prev) * alpha
    out = torch.where(keep[:, :, None], seg, interp)
    return out, dropped


class AIS45TrackDataset(Dataset):
    """Lightweight 45-minute track dataset storing only positions pos45 [N, 45, 2]."""

    def __init__(self, npz_path: Path, max_samples: int = 0):
        d = np.load(npz_path)
        X30 = d["X"][:, :, 0:2].astype(np.float32)
        Y15 = d["Y"].astype(np.float32)
        if max_samples > 0:
            X30 = X30[:max_samples]
            Y15 = Y15[:max_samples]
        self.pos45 = torch.from_numpy(np.concatenate([X30, Y15], axis=1))
        self.in_sar_window = d["in_sar_window"][: len(X30)] if "in_sar_window" in d else None

    def __len__(self) -> int:
        return len(self.pos45)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.pos45[idx]


def build_masked_batch_v4(
    pos45: torch.Tensor,
    t_pre: int,
    t_gap: int,
    augment: bool = False,
    mirror_prob: float = 0.5,
    time_reverse_prob: float = 0.5,
    gps_jitter_m: float = 20.0,
    gps_jitter_prob: float = 0.7,
    sparse_ping_prob: float = 0.5,
    sparse_drop_min: float = 0.25,
    sparse_drop_max: float = 0.55,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build masked 45-step input [B, 45, 10], clean gap_true [B, t_gap, 2], linear_bridge [B, t_gap, 2],
    clean_full_pos [B, 45, 2], and aux_obs_mask [B, 45] (bool, True on dropped observed pings for SAITS loss).
    """
    pos = pos45.clone()
    B, T, _ = pos.shape
    dev = pos.device

    if augment:
        if mirror_prob > 0.0:
            m_mask = torch.rand(B, device=dev) < mirror_prob
            if m_mask.any():
                pos[m_mask, :, 1] = -pos[m_mask, :, 1]
        if time_reverse_prob > 0.0:
            r_mask = torch.rand(B, device=dev) < time_reverse_prob
            if r_mask.any():
                pos[r_mask] = torch.flip(pos[r_mask], dims=[1])

    origin = pos[:, t_pre - 1 : t_pre, :].clone()
    pos = pos - origin

    pre_clean = pos[:, :t_pre, :].clone()
    gap_true = pos[:, t_pre : t_pre + t_gap, :].clone()
    post_clean = pos[:, t_pre + t_gap :, :].clone()

    pre_pos = pre_clean.clone()
    post_pos = post_clean.clone()

    # Light GPS jitter on observed positions ONLY
    if augment and gps_jitter_m > 0.0 and gps_jitter_prob > 0.0:
        j_mask = torch.rand(B, device=dev) < gps_jitter_prob
        if j_mask.any():
            sigma_km = gps_jitter_m / 1000.0
            pre_pos[j_mask] = pre_pos[j_mask] + torch.randn_like(pre_pos[j_mask]) * sigma_km
            post_pos[j_mask] = post_pos[j_mask] + torch.randn_like(post_pos[j_mask]) * sigma_km
            shift = pre_pos[j_mask, -1:, :].clone()
            pre_pos[j_mask] = pre_pos[j_mask] - shift
            post_pos[j_mask] = post_pos[j_mask] - shift
            pre_clean[j_mask] = pre_clean[j_mask] - shift
            post_clean[j_mask] = post_clean[j_mask] - shift
            gap_true[j_mask] = gap_true[j_mask] - shift

    t_post = T - t_pre - t_gap
    pre_drop = torch.zeros((B, t_pre), dtype=torch.bool, device=dev)
    post_drop = torch.zeros((B, t_post), dtype=torch.bool, device=dev)

    # Sparse-ping 2010 AIS augmentation + SAITS observed-step masking
    if augment and sparse_ping_prob > 0.0:
        s_mask = torch.rand(B, device=dev) < sparse_ping_prob
        if s_mask.any():
            drop_rate = random.uniform(sparse_drop_min, sparse_drop_max)
            pre_sub, pre_d_sub = sparse_ping_interpolate_segment(pre_pos[s_mask], drop_prob=drop_rate)
            post_sub, post_d_sub = sparse_ping_interpolate_segment(post_pos[s_mask], drop_prob=drop_rate)
            pre_pos[s_mask] = pre_sub
            post_pos[s_mask] = post_sub
            pre_drop[s_mask] = pre_d_sub
            post_drop[s_mask] = post_d_sub

    pre_v, pre_s, pre_t, pre_a = compute_segment_kinematics_torch(pre_pos)
    post_v, post_s, post_t, post_a = compute_segment_kinematics_torch(post_pos)

    pre_obs = (~pre_drop).to(pos.dtype)[:, :, None]
    pre_prog = torch.zeros((B, t_pre, 1), dtype=pos.dtype, device=dev)
    pre_block = torch.cat([pre_pos, pre_v, pre_s[:, :, None], pre_t[:, :, None], pre_a, pre_obs, pre_prog], dim=-1)

    post_obs = (~post_drop).to(pos.dtype)[:, :, None]
    post_prog = torch.zeros((B, t_post, 1), dtype=pos.dtype, device=dev)
    post_block = torch.cat([post_pos, post_v, post_s[:, :, None], post_t[:, :, None], post_a, post_obs, post_prog], dim=-1)

    p_post0 = post_pos[:, 0:1, :]
    alpha = (torch.arange(1, t_gap + 1, dtype=pos.dtype, device=dev) / float(t_gap + 1))[None, :, None]
    bridge_pos = p_post0 * alpha
    bridge_vel = (p_post0 / float(t_gap + 1)).expand(-1, t_gap, -1)
    bridge_spd = torch.hypot(bridge_vel[:, :, 0], bridge_vel[:, :, 1]) * KNOTS_PER_KM_MIN
    bridge_turn = torch.zeros((B, t_gap, 1), dtype=pos.dtype, device=dev)
    bridge_acc = torch.zeros((B, t_gap, 2), dtype=pos.dtype, device=dev)
    gap_obs = torch.zeros((B, t_gap, 1), dtype=pos.dtype, device=dev)
    gap_prog = alpha.expand(B, -1, -1)
    gap_block = torch.cat(
        [bridge_pos, bridge_vel, bridge_spd[:, :, None], bridge_turn, bridge_acc, gap_obs, gap_prog], dim=-1
    )

    seq_in = torch.cat([pre_block, gap_block, post_block], dim=1)
    clean_full_pos = torch.cat([pre_clean, gap_true, post_clean], dim=1)
    aux_obs_mask = torch.cat(
        [pre_drop, torch.zeros((B, t_gap), dtype=torch.bool, device=dev), post_drop], dim=1
    )
    return seq_in, gap_true, bridge_pos, clean_full_pos, aux_obs_mask


def compute_chord_trig(seq_in: torch.Tensor, t_pre: int, t_gap: int) -> Tuple[torch.Tensor, torch.Tensor]:
    chord = seq_in[:, t_pre + t_gap, 0:2]
    chord_len = torch.hypot(chord[:, 0], chord[:, 1])
    moving = chord_len > 1e-6
    safe_len = torch.where(moving, chord_len, torch.ones_like(chord_len))
    cos_t = torch.where(moving, chord[:, 0] / safe_len, torch.ones_like(chord_len))
    sin_t = torch.where(moving, chord[:, 1] / safe_len, torch.zeros_like(chord_len))
    return cos_t, sin_t


def rotate_seq_to_chord_frame(
    seq_in: torch.Tensor,
    t_pre: int,
    t_gap: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rotate (x, y), (vx, vy), (ax, ay) into chord-aligned frame, fill gap with Cubic Hermite Spline,
    and extract 8 scale-invariant global maneuver summary features for FiLM conditioning.
    """
    cos_t, sin_t = compute_chord_trig(seq_in, t_pre=t_pre, t_gap=t_gap)
    c = cos_t[:, None]
    s = sin_t[:, None]

    x, y = seq_in[:, :, 0], seq_in[:, :, 1]
    vx, vy = seq_in[:, :, 2], seq_in[:, :, 3]
    ax, ay = seq_in[:, :, 6], seq_in[:, :, 7]

    seq_rot = torch.stack(
        [
            x * c + y * s,
            -x * s + y * c,
            vx * c + vy * s,
            -vx * s + vy * c,
            seq_in[:, :, 4],
            seq_in[:, :, 5],
            ax * c + ay * s,
            -ax * s + ay * c,
            seq_in[:, :, 8],
            seq_in[:, :, 9],
        ],
        dim=-1,
    )

    p0 = seq_rot[:, t_pre - 1, 0:2]
    v0 = seq_rot[:, t_pre - 1, 2:4]
    p1 = seq_rot[:, t_pre + t_gap, 0:2]
    v1 = seq_rot[:, t_pre + t_gap, 2:4]

    prior_pos, prior_vel, prior_acc = cubic_hermite_prior_torch(p0, v0, p1, v1, t_gap=t_gap)
    prior_spd = torch.hypot(prior_vel[:, :, 0], prior_vel[:, :, 1]) * KNOTS_PER_KM_MIN
    prior_course = torch.atan2(prior_vel[:, :, 1], prior_vel[:, :, 0])
    prior_turn = torch.zeros_like(prior_spd)
    prior_turn[:, 1:] = wrap_angle_torch(prior_course[:, 1:] - prior_course[:, :-1])
    prior_turn = torch.where(prior_spd < 0.5, torch.zeros_like(prior_turn), prior_turn)

    gap_obs = seq_rot[:, t_pre : t_pre + t_gap, 8:9]
    gap_prog = seq_rot[:, t_pre : t_pre + t_gap, 9:10]
    gap_block = torch.cat(
        [prior_pos, prior_vel, prior_spd[:, :, None], prior_turn[:, :, None], prior_acc, gap_obs, gap_prog],
        dim=-1,
    )
    seq_rot = torch.cat([seq_rot[:, :t_pre, :], gap_block, seq_rot[:, t_pre + t_gap :, :]], dim=1)

    # 8 scale-invariant global maneuver summary features for FiLM conditioning
    spd0 = torch.hypot(v0[:, 0], v0[:, 1]) * KNOTS_PER_KM_MIN
    spd1 = torch.hypot(v1[:, 0], v1[:, 1]) * KNOTS_PER_KM_MIN
    chord_spd = (torch.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]) / float(t_gap + 1)) * KNOTS_PER_KM_MIN
    spd_ratio = (spd1 - spd0) / (spd0 + spd1 + 2.0)
    ang0 = torch.atan2(v0[:, 1], v0[:, 0])
    ang1 = torch.atan2(v1[:, 1], v1[:, 0])
    dtheta = wrap_angle_torch(ang1 - ang0)
    pre_turn_mag = seq_rot[:, :t_pre, 5].abs().mean(dim=1)
    post_turn_mag = seq_rot[:, t_pre + t_gap :, 5].abs().mean(dim=1)
    gap_frac = torch.full_like(spd0, float(t_gap) / 25.0)
    global_ctx = torch.stack(
        [
            spd0 / 20.0,
            spd1 / 20.0,
            chord_spd / 20.0,
            spd_ratio,
            torch.cos(dtheta),
            torch.sin(dtheta),
            (pre_turn_mag + post_turn_mag) * 5.0,
            gap_frac,
        ],
        dim=-1,
    )  # [B, 8]

    return seq_rot, prior_pos, cos_t, sin_t, global_ctx


def rotate_xy_to_world(xy_rot: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    c = cos_t[:, None]
    s = sin_t[:, None]
    fwd, lat = xy_rot[:, :, 0], xy_rot[:, :, 1]
    return torch.stack([fwd * c - lat * s, fwd * s + lat * c], dim=-1)


def rotate_xy_to_chord(xy_world: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    c = cos_t[:, None]
    s = sin_t[:, None]
    x, y = xy_world[:, :, 0], xy_world[:, :, 1]
    return torch.stack([x * c + y * s, -x * s + y * c], dim=-1)


@torch.no_grad()
def fit_train_scaler(
    train_pos45: torch.Tensor,
    max_fit_samples: int = 100_000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(train_pos45)
    sub = train_pos45[torch.linspace(0, n - 1, max_fit_samples).long()] if n > max_fit_samples else train_pos45
    seq_in, _, _, _, _ = build_masked_batch_v4(sub, t_pre=15, t_gap=15, augment=False)
    seq_rot, _, _, _, _ = rotate_seq_to_chord_frame(seq_in, t_pre=15, t_gap=15)
    flat = seq_rot.reshape(-1, seq_rot.shape[-1]).to(torch.float64)
    mean = flat.mean(dim=0)
    std = flat.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    mean[8] = 0.0
    std[8] = 1.0
    mean[9] = 0.0
    std[9] = 1.0
    return mean.to(torch.float32), std.to(torch.float32)


class MultiScaleTCNStem(nn.Module):
    """Multi-scale 1D convolutional denoising stem (kernels 3, 5, 7) with residual projection."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        branch_dim = out_dim // 4
        rem_dim = out_dim - branch_dim * 3
        self.proj_in = nn.Linear(in_dim, out_dim)
        self.conv3 = nn.Conv1d(in_dim, branch_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_dim, branch_dim, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(in_dim, branch_dim, kernel_size=7, padding=3)
        self.conv1 = nn.Conv1d(in_dim, rem_dim, kernel_size=1)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        xt = x.transpose(1, 2)
        ms = torch.cat([self.conv1(xt), self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1).transpose(1, 2)
        return self.norm(self.proj_in(x) + self.drop(F.gelu(ms)))


class PreNormTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


def build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe[None, :, :]


class GapFillBiLSTMv4(nn.Module):
    """
    TCN Denoising Stem + Global Kinematics FiLM + 2-Layer Bi-LSTM + 3-Layer Transformer Encoder
    + 2D Gaussian Uncertainty Corridor Head + Auxiliary BRITS Fwd/Bwd & SAITS Obs Heads.
    """

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        input_dim: int = 10,
        stem_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        transformer_layers: int = 3,
        attn_heads: int = 8,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        d_model = hidden_dim * 2
        self.register_buffer("feat_mean", feat_mean.view(1, 1, -1))
        self.register_buffer("feat_std", feat_std.view(1, 1, -1))
        self.register_buffer("sin_pe", build_sinusoidal_pe(64, d_model))

        self.tcn_stem = MultiScaleTCNStem(input_dim, stem_dim, dropout=dropout)

        # Global kinematics FiLM conditioning
        self.film_net = nn.Sequential(
            nn.Linear(8, stem_dim),
            nn.GELU(),
            nn.Linear(stem_dim, stem_dim * 2),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)

        self.bilstm = nn.LSTM(
            input_size=stem_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.transformer = nn.ModuleList(
            [PreNormTransformerBlock(d_model, num_heads=attn_heads, dropout=dropout) for _ in range(transformer_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

        # Main residual mean head -> (dx, dy) in chord frame
        self.mean_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.mean_head[-1].bias)
        nn.init.normal_(self.mean_head[-1].weight, mean=0.0, std=1e-3)

        # Calibrated 2D Gaussian uncertainty head -> (log_sx, log_sy, raw_rho) in chord frame
        self.unc_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )
        nn.init.zeros_(self.unc_head[-1].weight)
        # Initialize sigma ~ 0.08 km (80m), rho ~ 0
        with torch.no_grad():
            self.unc_head[-1].bias.copy_(torch.tensor([-2.5, -2.5, 0.0]))

        # Auxiliary BRITS forward-only and backward-only heads (training-only regularizer)
        self.fwd_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2))
        self.bwd_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2))
        nn.init.zeros_(self.fwd_head[-1].bias)
        nn.init.zeros_(self.bwd_head[-1].bias)

        # Auxiliary SAITS observed-step reconstruction head (training-only regularizer)
        self.obs_head = nn.Sequential(nn.Linear(d_model, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 2))
        nn.init.zeros_(self.obs_head[-1].bias)

    def forward(
        self,
        seq_in: torch.Tensor,
        t_pre: int = 15,
        t_gap: int = 15,
        return_aux: bool = False,
    ):
        seq_rot, prior_pos_rot, cos_t, sin_t, global_ctx = rotate_seq_to_chord_frame(
            seq_in, t_pre=t_pre, t_gap=t_gap
        )
        x_norm = (seq_rot - self.feat_mean) / self.feat_std
        stem = self.tcn_stem(x_norm)

        # FiLM modulation from global maneuver context
        gamma, beta = self.film_net(global_ctx).chunk(2, dim=-1)
        stem = stem * (1.0 + gamma[:, None, :]) + beta[:, None, :]

        h_lstm, _ = self.bilstm(stem)  # [B, T, 2*H]
        h = h_lstm + self.sin_pe[:, : h_lstm.shape[1], :]
        for blk in self.transformer:
            h = blk(h)
        h = self.norm(h)

        gap_h = h[:, t_pre : t_pre + t_gap, :]
        delta_xy = self.mean_head(gap_h)
        pred_rot = prior_pos_rot + delta_xy
        pred_world = rotate_xy_to_world(pred_rot, cos_t, sin_t)

        unc_raw = self.unc_head(gap_h)
        log_sx = unc_raw[:, :, 0].clamp(-4.5, 1.5)  # ~11m to ~4.5km
        log_sy = unc_raw[:, :, 1].clamp(-4.5, 1.5)
        rho = 0.9 * torch.tanh(unc_raw[:, :, 2])

        if not return_aux:
            return pred_world, log_sx, log_sy, rho, cos_t, sin_t

        h_fwd = h_lstm[:, t_pre : t_pre + t_gap, : self.hidden_dim]
        h_bwd = h_lstm[:, t_pre : t_pre + t_gap, self.hidden_dim :]
        pred_fwd = rotate_xy_to_world(prior_pos_rot + self.fwd_head(h_fwd), cos_t, sin_t)
        pred_bwd = rotate_xy_to_world(prior_pos_rot + self.bwd_head(h_bwd), cos_t, sin_t)
        obs_rec = rotate_xy_to_world(seq_rot[:, :, 0:2] + self.obs_head(h), cos_t, sin_t)
        prior_world = rotate_xy_to_world(prior_pos_rot, cos_t, sin_t)

        return {
            "pred": pred_world,
            "pred_rot": pred_rot,
            "prior_world": prior_world,
            "log_sx": log_sx,
            "log_sy": log_sy,
            "rho": rho,
            "cos_t": cos_t,
            "sin_t": sin_t,
            "pred_fwd": pred_fwd,
            "pred_bwd": pred_bwd,
            "obs_rec": obs_rec,
        }


def gaussian_nll_2d(
    pred_rot: torch.Tensor,
    target_rot: torch.Tensor,
    log_sx: torch.Tensor,
    log_sy: torch.Tensor,
    rho: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 2D bivariate Gaussian NLL per sample [B] and Mahalanobis squared distance d^2 [B, T].
    Computed in float32 for numerical stability under AMP.
    """
    dx = (target_rot[:, :, 0] - pred_rot[:, :, 0]).float()
    dy = (target_rot[:, :, 1] - pred_rot[:, :, 1]).float()
    lsx = log_sx.float()
    lsy = log_sy.float()
    r = rho.float()
    sx = torch.exp(lsx)
    sy = torch.exp(lsy)
    zx = dx / sx
    zy = dy / sy
    one_m_r2 = (1.0 - r * r).clamp(min=1e-4)
    mahal_sq = (zx * zx - 2.0 * r * zx * zy + zy * zy) / one_m_r2
    nll = lsx + lsy + 0.5 * torch.log(one_m_r2) + 0.5 * mahal_sq + math.log(2.0 * math.pi)
    return nll.mean(dim=1), mahal_sq


def compute_v4_loss(
    out: dict,
    gap_true: torch.Tensor,
    seq_in: torch.Tensor,
    clean_full_pos: torch.Tensor,
    aux_obs_mask: torch.Tensor,
    t_pre: int,
    t_gap: int,
    huber_beta_km: float,
    vel_weight: float,
    acc_weight: float,
    nll_weight: float,
    brits_weight: float,
    saits_weight: float,
    hard_weight_scale: float,
) -> torch.Tensor:
    pred = out["pred"].float()
    gt = gap_true.float()
    prior_w = out["prior_world"].float()

    # Hard-maneuver per-sample weighting based on Cubic Hermite Spline difficulty
    with torch.no_grad():
        spline_err = torch.hypot(prior_w[:, :, 0] - gt[:, :, 0], prior_w[:, :, 1] - gt[:, :, 1]).mean(dim=1)
        if hard_weight_scale > 0.0:
            w = (1.0 + spline_err / hard_weight_scale).clamp(max=4.0)
            w = w / w.mean()
        else:
            w = torch.ones_like(spline_err)

    # 1. Weighted Position Huber Loss
    pos_l = F.smooth_l1_loss(pred, gt, beta=huber_beta_km, reduction="none").mean(dim=(1, 2))
    loss = (w * pos_l).mean()

    # 2. Boundary-Anchored 1st-Order Velocity + 2nd-Order Acceleration Physics Loss
    if vel_weight > 0.0 or acc_weight > 0.0:
        p_pre2 = seq_in[:, t_pre - 2 : t_pre, 0:2].float()
        p_post2 = seq_in[:, t_pre + t_gap : t_pre + t_gap + 2, 0:2].float()
        pred_full = torch.cat([p_pre2, pred, p_post2], dim=1)
        true_full = torch.cat([p_pre2, gt, p_post2], dim=1)
        pred_vel = pred_full[:, 1:, :] - pred_full[:, :-1, :]
        true_vel = true_full[:, 1:, :] - true_full[:, :-1, :]
        if vel_weight > 0.0:
            v_l = F.smooth_l1_loss(pred_vel[:, 1:-1, :], true_vel[:, 1:-1, :], beta=0.02, reduction="none").mean(dim=(1, 2))
            loss = loss + vel_weight * (w * v_l).mean()
        if acc_weight > 0.0:
            pred_acc = pred_vel[:, 1:, :] - pred_vel[:, :-1, :]
            true_acc = true_vel[:, 1:, :] - true_vel[:, :-1, :]
            a_l = F.smooth_l1_loss(pred_acc, true_acc, beta=0.015, reduction="none").mean(dim=(1, 2))
            loss = loss + acc_weight * (w * a_l).mean()

    # 3. Calibrated 2D Gaussian Uncertainty NLL Loss
    if nll_weight > 0.0:
        target_rot = rotate_xy_to_chord(gt, out["cos_t"].float(), out["sin_t"].float())
        nll_per_sample, _ = gaussian_nll_2d(
            out["pred_rot"].float(), target_rot, out["log_sx"], out["log_sy"], out["rho"]
        )
        loss = loss + nll_weight * nll_per_sample.mean()

    # 4. BRITS / BF-BiLSTM Forward-Backward Consistency Loss
    if brits_weight > 0.0:
        pf = out["pred_fwd"].float()
        pb = out["pred_bwd"].float()
        l_fwd = F.smooth_l1_loss(pf, gt, beta=huber_beta_km)
        l_bwd = F.smooth_l1_loss(pb, gt, beta=huber_beta_km)
        l_cons = F.smooth_l1_loss(pf, pb, beta=huber_beta_km)
        loss = loss + brits_weight * (0.5 * (l_fwd + l_bwd) + 0.5 * l_cons)

    # 5. SAITS-Style Observed-Ping Auxiliary Reconstruction Loss
    if saits_weight > 0.0 and aux_obs_mask.any():
        obs_rec = out["obs_rec"].float()[aux_obs_mask]
        obs_true = clean_full_pos.float()[aux_obs_mask]
        loss = loss + saits_weight * F.smooth_l1_loss(obs_rec, obs_true, beta=huber_beta_km)

    return loss


class ModelEMA:
    """Exponential Moving Average of model parameters for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def compute_gap_metrics(pred_km: np.ndarray, target_km: np.ndarray) -> Dict[str, float]:
    err_m = np.hypot(pred_km[:, :, 0] - target_km[:, :, 0], pred_km[:, :, 1] - target_km[:, :, 1]) * 1000.0
    mid = err_m.shape[1] // 2
    return {
        "ade_m": round(float(np.mean(err_m)), 2),
        "mid_err_m": round(float(np.mean(err_m[:, mid])), 2),
        "median_mid_err_m": round(float(np.median(err_m[:, mid])), 2),
        "p90_mid_err_m": round(float(np.quantile(err_m[:, mid], 0.90)), 2),
        "max_err_m": round(float(np.mean(err_m.max(axis=1))), 2),
    }


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    dataset: AIS45TrackDataset,
    device: torch.device,
    t_gap: int = 15,
    batch_size: int = 512,
    mask: np.ndarray | None = None,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    t_pre = (45 - t_gap) // 2
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds, targets, bridges, hermites = [], [], [], []
    mahal_list, sigma_list, nll_list = [], [], []

    for pos45 in loader:
        pos45 = pos45.to(device)
        seq_in, gap_true, bridge_pos, _, _ = build_masked_batch_v4(pos45, t_pre=t_pre, t_gap=t_gap, augment=False)
        pred, log_sx, log_sy, rho, cos_t, sin_t = model(seq_in, t_pre=t_pre, t_gap=t_gap, return_aux=False)
        h_pos, _, _ = cubic_hermite_prior_torch(
            seq_in[:, t_pre - 1, 0:2],
            seq_in[:, t_pre - 1, 2:4],
            seq_in[:, t_pre + t_gap, 0:2],
            seq_in[:, t_pre + t_gap, 2:4],
            t_gap=t_gap,
        )
        pred_rot = rotate_xy_to_chord(pred, cos_t, sin_t)
        targ_rot = rotate_xy_to_chord(gap_true, cos_t, sin_t)
        nll_b, mahal_sq = gaussian_nll_2d(pred_rot, targ_rot, log_sx, log_sy, rho)
        mean_sig = 0.5 * (torch.exp(log_sx) + torch.exp(log_sy)) * 1000.0

        preds.append(pred.cpu().numpy())
        targets.append(gap_true.cpu().numpy())
        bridges.append(bridge_pos.cpu().numpy())
        hermites.append(h_pos.cpu().numpy())
        mahal_list.append(mahal_sq.cpu().numpy())
        sigma_list.append(mean_sig.cpu().numpy())
        nll_list.append(nll_b.cpu().numpy())

    pred_arr = np.concatenate(preds, axis=0)
    targ_arr = np.concatenate(targets, axis=0)
    bridge_arr = np.concatenate(bridges, axis=0)
    hermite_arr = np.concatenate(hermites, axis=0)
    mahal_arr = np.concatenate(mahal_list, axis=0)
    sigma_arr = np.concatenate(sigma_list, axis=0)
    nll_arr = np.concatenate(nll_list, axis=0)

    if mask is not None:
        pred_arr = pred_arr[mask]
        targ_arr = targ_arr[mask]
        bridge_arr = bridge_arr[mask]
        hermite_arr = hermite_arr[mask]
        mahal_arr = mahal_arr[mask]
        sigma_arr = sigma_arr[mask]
        nll_arr = nll_arr[mask]

    bm = compute_gap_metrics(pred_arr, targ_arr)
    lm = compute_gap_metrics(bridge_arr, targ_arr)
    hm = compute_gap_metrics(hermite_arr, targ_arr)
    bm["ade_gain_vs_linear_pct"] = round(100.0 * (lm["ade_m"] - bm["ade_m"]) / max(lm["ade_m"], 1e-6), 2)
    bm["ade_gain_vs_hermite_pct"] = round(100.0 * (hm["ade_m"] - bm["ade_m"]) / max(hm["ade_m"], 1e-6), 2)
    # Chi-square(df=2) thresholds: 68% -> 2.279, 95% -> 5.991
    bm["nll"] = round(float(np.mean(nll_arr)), 3)
    bm["mean_sigma_m"] = round(float(np.mean(sigma_arr)), 2)
    bm["cov_68_pct"] = round(float(np.mean(mahal_arr <= 2.279) * 100.0), 1)
    bm["cov_95_pct"] = round(float(np.mean(mahal_arr <= 5.991) * 100.0), 1)
    return {"bilstm": bm, "linear_bridge": lm, "cubic_hermite": hm}


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "manifest.json").read_text())
    smoke_limit = args.smoke_steps * args.batch_size if args.smoke_steps > 0 else 0
    epochs = 1 if args.smoke_steps > 0 else args.epochs

    print(
        f"Loading 45-min tracks from {data_dir} ({manifest['dataset_name']}) | "
        f"device={device.type} | v4 TCN+BiLSTM+Transformer({args.transformer_layers}L)+Uncertainty | "
        f"epochs={epochs} | var_gap={args.min_gap}..{args.max_gap}m",
        flush=True,
    )
    train_ds = AIS45TrackDataset(data_dir / "train.npz", max_samples=smoke_limit)
    val_ds = AIS45TrackDataset(data_dir / "val.npz", max_samples=smoke_limit)

    feat_mean, feat_std = fit_train_scaler(train_ds.pos45)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    model = GapFillBiLSTMv4(
        feat_mean=feat_mean,
        feat_std=feat_std,
        input_dim=10,
        stem_dim=args.stem_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        transformer_layers=args.transformer_layers,
        attn_heads=args.attn_heads,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: v4-tcn-bilstm-tx (stem={args.stem_dim}, h={args.hidden_dim}, tx={args.transformer_layers}L) | "
        f"params={n_params:,} | train={len(train_ds):,} | val={len(val_ds):,}",
        flush=True,
    )

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        warmup = min(args.warmup_epochs, max(1, epochs // 10))
        if ep_idx < warmup:
            return float(ep_idx + 1) / float(max(1, warmup))
        prog = float(ep_idx - warmup) / float(max(1, epochs - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "task": "dark_vessel_variable_gap_fill_probabilistic",
        "version": "v4_tcn_bilstm_tx_uncertainty",
        "dataset": manifest["dataset_name"],
        "data_dir": str(data_dir),
        "device": device.type,
        "amp": use_amp,
        "seed": args.seed,
        "epochs": epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "huber_beta_km": args.huber_beta_km,
        "vel_loss_weight": args.vel_loss_weight,
        "acc_loss_weight": args.acc_loss_weight,
        "nll_loss_weight": args.nll_loss_weight,
        "brits_loss_weight": args.brits_loss_weight,
        "saits_loss_weight": args.saits_loss_weight,
        "hard_weight_scale": args.hard_weight_scale,
        "sparse_ping_prob": args.sparse_ping_prob,
        "ema_decay": args.ema_decay,
        "min_gap": args.min_gap,
        "max_gap": args.max_gap,
        "augment": args.augment,
        "gps_jitter_m": args.gps_jitter_m if args.augment else 0.0,
        "input_dim": 10,
        "stem_dim": args.stem_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "transformer_layers": args.transformer_layers,
        "attn_heads": args.attn_heads,
        "dropout": args.dropout,
        "params": n_params,
        "smoke_steps": args.smoke_steps,
    }
    write_json(out_dir / "config.json", config)

    tracker = None
    mlflow_ctx = None
    if args.mlflow and args.smoke_steps == 0:
        import mlflow

        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI)
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("AIS Dark-Vessel Gap-Fill BiLSTM / Northern Gulf 2020")
        run_name = (
            args.run_name
            or f"v4-tcn-bilstm-tx-{manifest['dataset_name']}-h{args.hidden_dim}-tx{args.transformer_layers}-e{epochs}-{device.type}"
        )
        mlflow_ctx = mlflow.start_run(run_name=run_name)
        mlflow_ctx.__enter__()
        mlflow.log_params(config)
        mlflow.log_artifact(str(data_dir / "manifest.json"))
        tracker = mlflow
        print(f"MLflow tracking active: {tracking_uri} (run_name={run_name})", flush=True)

    best_val_ade = math.inf
    stale_epochs = 0
    best_path = out_dir / "best.pt"
    history = []

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            t0 = time.monotonic()
            total_loss = 0.0
            total_n = 0
            n_batches = len(train_loader)
            # Ramp NLL weight in after epoch 2 so mean trajectory stabilizes first
            nll_w = args.nll_loss_weight * min(1.0, max(0.0, (epoch - 1) / 3.0)) if epochs > 1 else args.nll_loss_weight

            for step, pos45 in enumerate(train_loader, 1):
                pos45 = pos45.to(device, non_blocking=(device.type == "cuda"))
                t_gap = random.randint(args.min_gap, args.max_gap)
                t_pre = (45 - t_gap) // 2
                seq_in, gap_true, _, clean_full_pos, aux_obs_mask = build_masked_batch_v4(
                    pos45,
                    t_pre=t_pre,
                    t_gap=t_gap,
                    augment=args.augment,
                    gps_jitter_m=args.gps_jitter_m,
                    sparse_ping_prob=args.sparse_ping_prob,
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(seq_in, t_pre=t_pre, t_gap=t_gap, return_aux=True)
                    loss = compute_v4_loss(
                        out=out,
                        gap_true=gap_true,
                        seq_in=seq_in,
                        clean_full_pos=clean_full_pos,
                        aux_obs_mask=aux_obs_mask,
                        t_pre=t_pre,
                        t_gap=t_gap,
                        huber_beta_km=args.huber_beta_km,
                        vel_weight=args.vel_loss_weight,
                        acc_weight=args.acc_loss_weight,
                        nll_weight=nll_w,
                        brits_weight=args.brits_loss_weight,
                        saits_weight=args.saits_loss_weight,
                        hard_weight_scale=args.hard_weight_scale,
                    )
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {step}")

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                bs = len(pos45)
                total_loss += loss.item() * bs
                total_n += bs
                if step % 250 == 0 or step == n_batches:
                    print(
                        f"  Epoch {epoch:02d}/{epochs:02d} | batch {step:4d}/{n_batches} | "
                        f"loss={total_loss / max(1, total_n):.5f} | {time.monotonic() - t0:.1f}s",
                        flush=True,
                    )

            scheduler.step()
            train_loss = total_loss / max(1, total_n)
            eval_model = ema.ema if (ema is not None and epoch >= 3) else model
            val_res = evaluate_split(eval_model, val_ds, device, t_gap=15, batch_size=max(512, args.batch_size))
            bm = val_res["bilstm"]
            elapsed = time.monotonic() - t0
            lr_now = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "lr": round(lr_now, 7),
                "elapsed_s": round(elapsed, 2),
                **{f"val_{k}": v for k, v in bm.items()},
            }
            history.append(row)

            improved = bm["ade_m"] < best_val_ade
            if improved:
                best_val_ade = bm["ade_m"]
                stale_epochs = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": eval_model.state_dict(),
                        "config": config,
                        "val_metrics": bm,
                    },
                    best_path,
                )
            else:
                stale_epochs += 1

            star = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.5f} | "
                f"val(15m) ADE={bm['ade_m']:6.2f}m ({bm['ade_gain_vs_hermite_pct']:+5.1f}% vs Spline) | "
                f"mid={bm['mid_err_m']:6.2f}m | cov68={bm['cov_68_pct']:4.1f}% cov95={bm['cov_95_pct']:4.1f}% | "
                f"{elapsed:.1f}s{star}",
                flush=True,
            )

            if tracker:
                tracker.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_ade_m": bm["ade_m"],
                        "val_mid_err_m": bm["mid_err_m"],
                        "val_median_mid_err_m": bm["median_mid_err_m"],
                        "val_ade_gain_vs_linear_pct": bm["ade_gain_vs_linear_pct"],
                        "val_ade_gain_vs_hermite_pct": bm["ade_gain_vs_hermite_pct"],
                        "val_nll": bm["nll"],
                        "val_mean_sigma_m": bm["mean_sigma_m"],
                        "val_cov_68_pct": bm["cov_68_pct"],
                        "val_cov_95_pct": bm["cov_95_pct"],
                        "lr": lr_now,
                    },
                    step=epoch,
                )

            if args.patience > 0 and stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} stale epochs.", flush=True)
                break

        write_json(out_dir / "history.json", {"epochs": history})

        if args.smoke_steps > 0:
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            for g_len in (5, 25):
                r_g = evaluate_split(model, val_ds, device, t_gap=g_len, batch_size=max(512, args.batch_size))
                b = r_g["bilstm"]
                print(
                    f"  Smoke check gap={g_len:2d}m -> ADE={b['ade_m']:.2f}m | "
                    f"sigma={b['mean_sigma_m']:.1f}m | cov95={b['cov_95_pct']:.1f}%",
                    flush=True,
                )
            print("Smoke test passed: v4 trained, saved, reloaded, and verified variable gaps + uncertainty.", flush=True)
            return

        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        test_ds = AIS45TrackDataset(data_dir / "test.npz")
        eval2010_ds = AIS45TrackDataset(data_dir / "eval_2010_sar.npz")

        report = {
            "best_epoch": ckpt["epoch"],
            "val_2020": evaluate_split(model, val_ds, device, t_gap=15),
            "test_2020": evaluate_split(model, test_ds, device, t_gap=15),
            "eval_2010_sar_all": evaluate_split(model, eval2010_ds, device, t_gap=15),
            "eval_2010_sar_60m_window": evaluate_split(
                model, eval2010_ds, device, t_gap=15, mask=eval2010_ds.in_sar_window
            ),
            "multi_gap_test_2020": {},
            "multi_gap_eval_2010_sar": {},
        }

        print("\n=== FINAL 15-MIN GAP-FILL EVALUATION (BEST v4 CHECKPOINT) ===")
        for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
            r = report[split_key]
            b, l, h = r["bilstm"], r["linear_bridge"], r["cubic_hermite"]
            print(
                f"  {split_key:26s} | v4 ADE={b['ade_m']:6.2f}m (Line {l['ade_m']:6.2f}m [{b['ade_gain_vs_linear_pct']:+5.1f}%], "
                f"Spline {h['ade_m']:6.2f}m [{b['ade_gain_vs_hermite_pct']:+5.1f}%]) | Mid={b['mid_err_m']:6.2f}m | "
                f"cov68={b['cov_68_pct']:4.1f}% cov95={b['cov_95_pct']:4.1f}%"
            )

        print("\n=== MULTI-GAP BENCHMARK (5m / 10m / 15m / 20m / 25m BLACKOUTS) ===")
        for g_len in (5, 10, 15, 20, 25):
            r20 = evaluate_split(model, test_ds, device, t_gap=g_len)
            r10 = evaluate_split(model, eval2010_ds, device, t_gap=g_len)
            report["multi_gap_test_2020"][f"{g_len}m"] = r20
            report["multi_gap_eval_2010_sar"][f"{g_len}m"] = r10
            print(
                f"  Gap={g_len:2d}m | 2020 Test: {r20['bilstm']['ade_m']:6.2f}m (Spline {r20['cubic_hermite']['ade_m']:6.2f}m, "
                f"{r20['bilstm']['ade_gain_vs_hermite_pct']:+5.1f}%) | "
                f"2010 SAR: {r10['bilstm']['ade_m']:6.2f}m (Spline {r10['cubic_hermite']['ade_m']:6.2f}m, "
                f"{r10['bilstm']['ade_gain_vs_hermite_pct']:+5.1f}%)"
            )

        write_json(out_dir / "eval-metrics.json", report)

        if tracker:
            flat = {}
            for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
                for method in ("bilstm", "linear_bridge", "cubic_hermite"):
                    for k, v in report[split_key][method].items():
                        flat[f"{split_key}_{method}_{k}"] = v
            for g_len in (5, 10, 15, 20, 25):
                flat[f"test_2020_gap{g_len}m_bilstm_ade_m"] = report["multi_gap_test_2020"][f"{g_len}m"]["bilstm"]["ade_m"]
                flat[f"eval_2010_gap{g_len}m_bilstm_ade_m"] = report["multi_gap_eval_2010_sar"][f"{g_len}m"]["bilstm"]["ade_m"]
            tracker.log_metrics(flat)
            tracker.log_artifact(str(out_dir / "config.json"))
            tracker.log_artifact(str(out_dir / "eval-metrics.json"))
            tracker.log_artifact(str(out_dir / "history.json"))
            if best_path.is_file():
                print(f"Uploading {best_path.name} ({best_path.stat().st_size / (1024*1024):.1f} MB) to MLflow...", flush=True)
                tracker.log_artifact(str(best_path))
    finally:
        if mlflow_ctx is not None:
            mlflow_ctx.__exit__(None, None, None)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train OceanTrace Dark-Vessel Gap-Fill Bi-LSTM v4.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="cuda")
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--huber-beta-km", type=float, default=0.05)
    p.add_argument("--vel-loss-weight", type=float, default=0.5)
    p.add_argument("--acc-loss-weight", type=float, default=0.25)
    p.add_argument("--nll-loss-weight", type=float, default=0.04)
    p.add_argument("--brits-loss-weight", type=float, default=0.15)
    p.add_argument("--saits-loss-weight", type=float, default=0.15)
    p.add_argument("--hard-weight-scale", type=float, default=0.15)
    p.add_argument("--sparse-ping-prob", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--min-gap", type=int, default=5)
    p.add_argument("--max-gap", type=int, default=25)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gps-jitter-m", type=float, default=20.0)
    p.add_argument("--stem-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--transformer-layers", type=int, default=3)
    p.add_argument("--attn-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--mlflow", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
