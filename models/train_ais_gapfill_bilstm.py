#!/usr/bin/env python3
"""
Train a physics-guided Bidirectional LSTM (GapFillBiLSTM) to reconstruct
15-minute AIS "dark-vessel" blackouts using 15 min before + 15 min after the gap.

Reuses the exact leak-free, vessel-disjoint 45-minute windows in ais-lstm-v1:
  - t =  0..14 (15 min): Observed BEFORE AIS blackout
  - t = 15..29 (15 min): Hidden AIS blackout gap (target to reconstruct)
  - t = 30..44 (15 min): Observed AFTER AIS turns back on

Architecture (100% ocean-agnostic & self-contained inside forward()):
  1. Shifts every 45-min track so the last pre-gap ping (t=14) sits at (0, 0).
  2. Computes the blackout chord vector from pre-gap (t=14) to post-gap (t=30)
     and rotates the whole track by -theta so the ship always reappears along +x.
  3. Fills the missing 15-min middle input with the Linear Interpolation Bridge
     and marks observed vs. missing steps with a binary is_observed flag (7 features).
  4. Runs a 2-layer Bidirectional LSTM over all 45 steps so every missing minute
     sees full kinematics from both before and after the blackout.
  5. Predicts smooth residual corrections on top of the Linear Bridge and rotates
     the reconstructed gap back by +theta into normal world coordinates.

Baselines reported on 2020 val, 2020 test, and 2010 Deepwater Horizon SAR eval:
  - Linear Bridge (straight line connecting blackout entry and exit)
  - Cubic Hermite Spline (classical curve using entry/exit positions + velocities)
  - GapFillBiLSTM (learned bidirectional reconstruction)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-v2")
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-runs/run-bilstm-gapfill-v3-attn-vargap")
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


def compute_segment_kinematics_torch(pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch kinematics (vel, speed_kt, turn_rate, acc) for a contiguous segment [B, T, 2]."""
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


class AIS45TrackDataset(Dataset):
    """
    Lightweight 45-minute track dataset storing only positions pos45 [N, 45, 2] (~233 MB for 647k windows).
    Masking, kinematics, variable gap lengths (5..25 min), and augmentations are computed cleanly
    per batch on GPU/MPS with zero gap leakage.
    """

    def __init__(self, npz_path: Path, max_samples: int = 0):
        d = np.load(npz_path)
        X30 = d["X"][:, :, 0:2].astype(np.float32)  # [N, 30, 2]
        Y15 = d["Y"].astype(np.float32)             # [N, 15, 2]
        if max_samples > 0:
            X30 = X30[:max_samples]
            Y15 = Y15[:max_samples]
        self.pos45 = torch.from_numpy(np.concatenate([X30, Y15], axis=1))  # [N, 45, 2]
        self.in_sar_window = d["in_sar_window"][: len(X30)] if "in_sar_window" in d else None

    def __len__(self) -> int:
        return len(self.pos45)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.pos45[idx]


def build_masked_batch_from_pos45(
    pos45: torch.Tensor,
    t_pre: int,
    t_gap: int,
    augment: bool = False,
    mirror_prob: float = 0.5,
    time_reverse_prob: float = 0.5,
    gps_jitter_m: float = 20.0,
    gps_jitter_prob: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build a masked 45-step input batch [B, 45, 10] and clean target [B, t_gap, 2] from raw pos45 [B, 45, 2].
    Channels (10):
      0: x_km, 1: y_km, 2: vx, 3: vy, 4: speed_kt, 5: turn_rate, 6: ax, 7: ay,
      8: is_observed (1.0 observed, 0.0 blackout), 9: gap_progress (0.0 observed, 1/(L+1)..L/(L+1) in gap)
    Also returns linear_bridge [B, t_gap, 2] for direct baseline evaluation.
    """
    pos = pos45.clone()
    B, T, _ = pos.shape
    dev = pos.device

    if augment:
        # 1. Mirror flip across x-axis (y -> -y)
        if mirror_prob > 0.0:
            m_mask = torch.rand(B, device=dev) < mirror_prob
            if m_mask.any():
                pos[m_mask, :, 1] = -pos[m_mask, :, 1]

        # 2. Time reversal (t = 44..0)
        if time_reverse_prob > 0.0:
            r_mask = torch.rand(B, device=dev) < time_reverse_prob
            if r_mask.any():
                pos[r_mask] = torch.flip(pos[r_mask], dims=[1])

    # Shift origin so last observed pre-gap point (t = t_pre - 1) sits at (0, 0)
    origin = pos[:, t_pre - 1 : t_pre, :].clone()
    pos = pos - origin

    pre_pos = pos[:, :t_pre, :].clone()
    gap_true = pos[:, t_pre : t_pre + t_gap, :].clone()
    post_pos = pos[:, t_pre + t_gap :, :].clone()

    # 3. Light GPS jitter on observed positions ONLY (target stays 100% clean)
    if augment and gps_jitter_m > 0.0 and gps_jitter_prob > 0.0:
        j_mask = torch.rand(B, device=dev) < gps_jitter_prob
        if j_mask.any():
            sigma_km = gps_jitter_m / 1000.0
            pre_pos[j_mask] = pre_pos[j_mask] + torch.randn_like(pre_pos[j_mask]) * sigma_km
            post_pos[j_mask] = post_pos[j_mask] + torch.randn_like(post_pos[j_mask]) * sigma_km
            # Re-anchor at noisy pre_pos[:, -1] and shift gap_true by the exact same offset
            shift = pre_pos[j_mask, -1:, :].clone()
            pre_pos[j_mask] = pre_pos[j_mask] - shift
            post_pos[j_mask] = post_pos[j_mask] - shift
            gap_true[j_mask] = gap_true[j_mask] - shift

    # Compute observed kinematics strictly within pre-gap and post-gap segments (zero gap leakage)
    pre_v, pre_s, pre_t, pre_a = compute_segment_kinematics_torch(pre_pos)
    post_v, post_s, post_t, post_a = compute_segment_kinematics_torch(post_pos)

    pre_obs = torch.ones((B, t_pre, 1), dtype=pos.dtype, device=dev)
    pre_prog = torch.zeros((B, t_pre, 1), dtype=pos.dtype, device=dev)
    pre_block = torch.cat([pre_pos, pre_v, pre_s[:, :, None], pre_t[:, :, None], pre_a, pre_obs, pre_prog], dim=-1)

    t_post = T - t_pre - t_gap
    post_obs = torch.ones((B, t_post, 1), dtype=pos.dtype, device=dev)
    post_prog = torch.zeros((B, t_post, 1), dtype=pos.dtype, device=dev)
    post_block = torch.cat([post_pos, post_v, post_s[:, :, None], post_t[:, :, None], post_a, post_obs, post_prog], dim=-1)

    # Linear Bridge placeholder for gap steps (forward() fills Cubic Hermite Spline dynamically)
    p_post0 = post_pos[:, 0:1, :]
    alpha = (torch.arange(1, t_gap + 1, dtype=pos.dtype, device=dev) / float(t_gap + 1))[None, :, None]
    bridge_pos = p_post0 * alpha
    bridge_vel = (p_post0 / float(t_gap + 1)).expand(-1, t_gap, -1)
    bridge_spd = torch.hypot(bridge_vel[:, :, 0], bridge_vel[:, :, 1]) * KNOTS_PER_KM_MIN
    bridge_turn = torch.zeros((B, t_gap, 1), dtype=pos.dtype, device=dev)
    bridge_acc = torch.zeros((B, t_gap, 2), dtype=pos.dtype, device=dev)
    gap_obs = torch.zeros((B, t_gap, 1), dtype=pos.dtype, device=dev)
    gap_prog = alpha.expand(B, -1, -1)
    gap_block = torch.cat([bridge_pos, bridge_vel, bridge_spd[:, :, None], bridge_turn, bridge_acc, gap_obs, gap_prog], dim=-1)

    seq_in = torch.cat([pre_block, gap_block, post_block], dim=1)  # [B, 45, 10]
    return seq_in, gap_true, bridge_pos


def compute_chord_trig(seq_in: torch.Tensor, t_pre: int, t_gap: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos_theta, sin_theta) for blackout chord vector from t_pre-1 (0,0) to t_pre+t_gap."""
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
    use_hermite_prior: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rotate (x, y), (vx, vy), and (ax, ay) by -theta so blackout chord points along +x,
    and fill gap steps [t_pre : t_pre + t_gap] with the Cubic Hermite Spline (or Linear Bridge).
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

    if use_hermite_prior:
        prior_pos, prior_vel, prior_acc = cubic_hermite_prior_torch(p0, v0, p1, v1, t_gap=t_gap)
        prior_spd = torch.hypot(prior_vel[:, :, 0], prior_vel[:, :, 1]) * KNOTS_PER_KM_MIN
        prior_course = torch.atan2(prior_vel[:, :, 1], prior_vel[:, :, 0])
        prior_turn = torch.zeros_like(prior_spd)
        prior_turn[:, 1:] = wrap_angle_torch(prior_course[:, 1:] - prior_course[:, :-1])
        prior_turn = torch.where(prior_spd < 0.5, torch.zeros_like(prior_turn), prior_turn)
    else:
        dur = float(t_gap + 1)
        alpha = (torch.arange(1, t_gap + 1, dtype=p0.dtype, device=p0.device) / dur)[None, :, None]
        prior_pos = p0[:, None, :] + (p1 - p0)[:, None, :] * alpha
        prior_vel = ((p1 - p0) / dur)[:, None, :].expand(-1, t_gap, -1)
        prior_spd = torch.hypot(prior_vel[:, :, 0], prior_vel[:, :, 1]) * KNOTS_PER_KM_MIN
        prior_turn = torch.zeros_like(prior_spd)
        prior_acc = torch.zeros_like(prior_vel)

    gap_obs = seq_rot[:, t_pre : t_pre + t_gap, 8:9]
    gap_prog = seq_rot[:, t_pre : t_pre + t_gap, 9:10]
    gap_block = torch.cat(
        [prior_pos, prior_vel, prior_spd[:, :, None], prior_turn[:, :, None], prior_acc, gap_obs, gap_prog],
        dim=-1,
    )
    seq_rot = torch.cat([seq_rot[:, :t_pre, :], gap_block, seq_rot[:, t_pre + t_gap :, :]], dim=1)
    return seq_rot, prior_pos, cos_t, sin_t


def rotate_xy_to_world(xy_rot: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    c = cos_t[:, None]
    s = sin_t[:, None]
    fwd, lat = xy_rot[:, :, 0], xy_rot[:, :, 1]
    return torch.stack([fwd * c - lat * s, fwd * s + lat * c], dim=-1)


@torch.no_grad()
def fit_train_scaler(
    train_pos45: torch.Tensor,
    use_hermite_prior: bool = True,
    max_fit_samples: int = 100_000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit mean/std on train split ONLY in chord-aligned frame (leave is_observed & gap_progress unscaled)."""
    n = len(train_pos45)
    if n > max_fit_samples:
        idx = torch.linspace(0, n - 1, max_fit_samples).long()
        sub = train_pos45[idx]
    else:
        sub = train_pos45
    seq_in, _, _ = build_masked_batch_from_pos45(sub, t_pre=15, t_gap=15, augment=False)
    seq_rot, _, _, _ = rotate_seq_to_chord_frame(seq_in, t_pre=15, t_gap=15, use_hermite_prior=use_hermite_prior)
    flat = seq_rot.reshape(-1, seq_rot.shape[-1]).to(torch.float64)
    mean = flat.mean(dim=0)
    std = flat.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    # Keep binary is_observed (8) and bounded gap_progress (9) unscaled in [0, 1]
    mean[8] = 0.0
    std[8] = 1.0
    mean[9] = 0.0
    std[9] = 1.0
    return mean.to(torch.float32), std.to(torch.float32)


class GapFillBiLSTM(nn.Module):
    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        input_dim: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.15,
        use_hermite_prior: bool = True,
        use_attention: bool = True,
        attn_heads: int = 8,
    ):
        super().__init__()
        self.use_hermite_prior = use_hermite_prior
        self.use_attention = use_attention
        self.register_buffer("feat_mean", feat_mean.view(1, 1, -1))
        self.register_buffer("feat_std", feat_std.view(1, 1, -1))

        d_model = hidden_dim * 2
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        if use_attention:
            self.attn_norm = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=attn_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.ffn_norm = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        # Start near zero residual -> epoch 0 starts cleanly at the Cubic Hermite Spline
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-3)

    def forward(self, seq_in: torch.Tensor, t_pre: int = 15, t_gap: int = 15) -> torch.Tensor:
        seq_rot, prior_pos_rot, cos_t, sin_t = rotate_seq_to_chord_frame(
            seq_in, t_pre=t_pre, t_gap=t_gap, use_hermite_prior=self.use_hermite_prior
        )
        x_norm = (seq_rot - self.feat_mean) / self.feat_std
        h, _ = self.bilstm(x_norm)  # [B, 45, 2*H]

        if self.use_attention:
            h_n = self.attn_norm(h)
            attn_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
            h = h + attn_out
            h = h + self.ffn(self.ffn_norm(h))

        gap_h = self.norm(h[:, t_pre : t_pre + t_gap, :])
        delta_xy = self.head(gap_h)
        pred_rot = prior_pos_rot + delta_xy
        return rotate_xy_to_world(pred_rot, cos_t, sin_t)


def compute_physics_loss(
    pred: torch.Tensor,
    gap_true: torch.Tensor,
    seq_in: torch.Tensor,
    pos_loss_fn: nn.Module,
    vel_loss_fn: nn.Module,
    vel_weight: float,
    t_pre: int,
    t_gap: int,
) -> torch.Tensor:
    """Position Huber loss + boundary-anchored velocity-matching loss across all (t_gap + 1) intervals."""
    pos_loss = pos_loss_fn(pred, gap_true)
    if vel_weight <= 0.0:
        return pos_loss
    p_pre = seq_in[:, t_pre - 1 : t_pre, 0:2]
    p_post = seq_in[:, t_pre + t_gap : t_pre + t_gap + 1, 0:2]
    pred_full = torch.cat([p_pre, pred, p_post], dim=1)
    true_full = torch.cat([p_pre, gap_true, p_post], dim=1)
    pred_vel = pred_full[:, 1:, :] - pred_full[:, :-1, :]
    true_vel = true_full[:, 1:, :] - true_full[:, :-1, :]
    return pos_loss + vel_weight * vel_loss_fn(pred_vel, true_vel)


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
    for pos45 in loader:
        pos45 = pos45.to(device)
        seq_in, gap_true, bridge_pos = build_masked_batch_from_pos45(pos45, t_pre=t_pre, t_gap=t_gap, augment=False)
        pred = model(seq_in, t_pre=t_pre, t_gap=t_gap)
        h_pos, _, _ = cubic_hermite_prior_torch(
            seq_in[:, t_pre - 1, 0:2],
            seq_in[:, t_pre - 1, 2:4],
            seq_in[:, t_pre + t_gap, 0:2],
            seq_in[:, t_pre + t_gap, 2:4],
            t_gap=t_gap,
        )
        preds.append(pred.cpu().numpy())
        targets.append(gap_true.cpu().numpy())
        bridges.append(bridge_pos.cpu().numpy())
        hermites.append(h_pos.cpu().numpy())

    pred_arr = np.concatenate(preds, axis=0)
    targ_arr = np.concatenate(targets, axis=0)
    bridge_arr = np.concatenate(bridges, axis=0)
    hermite_arr = np.concatenate(hermites, axis=0)

    if mask is not None:
        pred_arr = pred_arr[mask]
        targ_arr = targ_arr[mask]
        bridge_arr = bridge_arr[mask]
        hermite_arr = hermite_arr[mask]

    bm = compute_gap_metrics(pred_arr, targ_arr)
    lm = compute_gap_metrics(bridge_arr, targ_arr)
    hm = compute_gap_metrics(hermite_arr, targ_arr)
    bm["ade_gain_vs_linear_pct"] = round(100.0 * (lm["ade_m"] - bm["ade_m"]) / max(lm["ade_m"], 1e-6), 2)
    bm["ade_gain_vs_hermite_pct"] = round(100.0 * (hm["ade_m"] - bm["ade_m"]) / max(hm["ade_m"], 1e-6), 2)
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
        f"device={device.type} | attention={args.attention} | var_gap={args.min_gap}..{args.max_gap}m",
        flush=True,
    )
    train_ds = AIS45TrackDataset(data_dir / "train.npz", max_samples=smoke_limit)
    val_ds = AIS45TrackDataset(data_dir / "val.npz", max_samples=smoke_limit)

    feat_mean, feat_std = fit_train_scaler(train_ds.pos45, use_hermite_prior=args.hermite_prior)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model = GapFillBiLSTM(
        feat_mean=feat_mean,
        feat_std=feat_std,
        input_dim=10,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_hermite_prior=args.hermite_prior,
        use_attention=args.attention,
        attn_heads=args.attn_heads,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    arch_label = "bilstm-attn" if args.attention else "bilstm"
    print(
        f"Model: {arch_label} (h={args.hidden_dim}, features=10) | params={n_params:,} | "
        f"train={len(train_ds):,} | val={len(val_ds):,}",
        flush=True,
    )

    pos_loss_fn = nn.SmoothL1Loss(beta=args.huber_beta_km)
    vel_loss_fn = nn.SmoothL1Loss(beta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=args.lr * 0.05)

    config = {
        "task": "dark_vessel_variable_gap_fill",
        "version": "v3_attn_vargap",
        "dataset": manifest["dataset_name"],
        "data_dir": str(data_dir),
        "device": device.type,
        "seed": args.seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "huber_beta_km": args.huber_beta_km,
        "vel_loss_weight": args.vel_loss_weight,
        "hermite_prior": args.hermite_prior,
        "attention": args.attention,
        "attn_heads": args.attn_heads,
        "min_gap": args.min_gap,
        "max_gap": args.max_gap,
        "augment": args.augment,
        "gps_jitter_m": args.gps_jitter_m if args.augment else 0.0,
        "input_dim": 10,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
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
            or f"v3-{arch_label}-{manifest['dataset_name']}-h{args.hidden_dim}-g{args.min_gap}_{args.max_gap}-e{epochs}-{device.type}"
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
            for step, pos45 in enumerate(train_loader, 1):
                pos45 = pos45.to(device, non_blocking=(device.type == "cuda"))
                t_gap = random.randint(args.min_gap, args.max_gap)
                t_pre = (45 - t_gap) // 2
                seq_in, gap_true, _ = build_masked_batch_from_pos45(
                    pos45,
                    t_pre=t_pre,
                    t_gap=t_gap,
                    augment=args.augment,
                    gps_jitter_m=args.gps_jitter_m,
                )
                optimizer.zero_grad(set_to_none=True)
                pred = model(seq_in, t_pre=t_pre, t_gap=t_gap)
                loss = compute_physics_loss(
                    pred, gap_true, seq_in, pos_loss_fn, vel_loss_fn, args.vel_loss_weight, t_pre=t_pre, t_gap=t_gap
                )
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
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
            # Always validate on the exact standard 15-min blackout for apples-to-apples tracking vs v1/v2
            val_res = evaluate_split(model, val_ds, device, t_gap=15, batch_size=max(512, args.batch_size))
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
                        "model_state_dict": model.state_dict(),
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
                f"val(15m) ADE={bm['ade_m']:6.2f}m ({bm['ade_gain_vs_linear_pct']:+5.1f}% vs Line, "
                f"{bm['ade_gain_vs_hermite_pct']:+5.1f}% vs Spline) | mid={bm['mid_err_m']:6.2f}m | {elapsed:.1f}s{star}",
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
            # Also verify variable gap inference (5m and 25m) works cleanly
            for g_len in (5, 25):
                r_g = evaluate_split(model, val_ds, device, t_gap=g_len, batch_size=max(512, args.batch_size))
                print(f"  Smoke check gap={g_len:2d}m -> ADE={r_g['bilstm']['ade_m']:.2f}m", flush=True)
            print("Smoke test passed: trained, saved, reloaded, and verified variable gaps.", flush=True)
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

        print("\n=== FINAL 15-MIN GAP-FILL EVALUATION (BEST CHECKPOINT) ===")
        for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
            r = report[split_key]
            b, l, h = r["bilstm"], r["linear_bridge"], r["cubic_hermite"]
            print(
                f"  {split_key:26s} | BiLSTM ADE={b['ade_m']:6.2f}m (Line {l['ade_m']:6.2f}m [{b['ade_gain_vs_linear_pct']:+5.1f}%], "
                f"Spline {h['ade_m']:6.2f}m [{b['ade_gain_vs_hermite_pct']:+5.1f}%]) | Mid={b['mid_err_m']:6.2f}m"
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
    p = argparse.ArgumentParser(description="Train OceanTrace Dark-Vessel Gap-Fill BiLSTM + Attention (v3).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--huber-beta-km", type=float, default=0.05)
    p.add_argument("--vel-loss-weight", type=float, default=0.5, help="Weight on boundary-anchored velocity loss.")
    p.add_argument(
        "--hermite-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Predict residuals on top of Cubic Hermite Spline instead of Linear Bridge (default: True).",
    )
    p.add_argument(
        "--attention",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add Pre-Norm Multi-Head Self-Attention + FFN layer on top of the Bi-LSTM (default: True).",
    )
    p.add_argument("--attn-heads", type=int, default=8)
    p.add_argument("--min-gap", type=int, default=5, help="Minimum blackout gap length in minutes during training.")
    p.add_argument("--max-gap", type=int, default=25, help="Maximum blackout gap length in minutes during training.")
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mirror-flip, time-reversal, and GPS jitter augmentation during training (default: True).",
    )
    p.add_argument("--gps-jitter-m", type=float, default=20.0, help="Stddev (meters) of observed GPS jitter noise.")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--run-name", type=str, default="", help="Optional custom MLflow run name.")
    p.add_argument("--smoke-steps", type=int, default=0, help="Run a 1-epoch local smoke test on N batches.")
    p.add_argument("--mlflow", action="store_true", help="Log run metrics & artifacts to DagsHub MLflow.")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
