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

DEFAULT_DATA_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-v1")
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-runs/run-bilstm-gapfill-v1")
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


def wrap_angle_np(dtheta: np.ndarray) -> np.ndarray:
    return (dtheta + np.pi) % (2.0 * np.pi) - np.pi


def build_45min_gap_tensors(
    npz_path: Path,
    t_pre: int = 15,
    t_gap: int = 15,
    t_post: int = 15,
    max_samples: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Reconstruct full 45-step [x, y, vx, vy, speed_kt, turn_rate] from ais-lstm-v1 (X:30, Y:15),
    then mask t_pre .. t_pre+t_gap-1 with the Linear Interpolation Bridge + is_observed flag.

    Returns:
      seq_in:   [N, 45, 7] float32 (physical units, shifted so t=t_pre-1 is at (0, 0))
      gap_true: [N, 15, 2] float32 (true (x_km, y_km) during the blackout, shifted by same origin)
      in_sar:   optional bool mask [N] for 2010 SAR ±60m window
    """
    d = np.load(npz_path)
    X30 = d["X"].astype(np.float32)  # [N, 30, 6]
    Y15 = d["Y"].astype(np.float32)  # [N, 15, 2]
    if max_samples > 0:
        X30 = X30[:max_samples]
        Y15 = Y15[:max_samples]
    in_sar = d["in_sar_window"][: len(X30)] if "in_sar_window" in d else None

    assert X30.shape[1] == t_pre + t_gap and Y15.shape[1] == t_post, (
        f"Expected 30+15=45 steps, got X={X30.shape}, Y={Y15.shape}"
    )

    n = len(X30)
    # Full 45-step positions in original window coordinates
    pos45 = np.concatenate([X30[:, :, 0:2], Y15], axis=1)  # [N, 45, 2]

    # Shift origin to last pre-gap observed point (t = t_pre - 1 = 14)
    origin = pos45[:, t_pre - 1 : t_pre, :]  # [N, 1, 2]
    pos45 = pos45 - origin

    # Pre-gap features (t = 0..14): already clean in X30, just with shifted (x, y)
    pre_feats = X30[:, :t_pre, :].copy()
    pre_feats[:, :, 0:2] = pos45[:, :t_pre, :]

    # Post-gap features (t = 30..44): compute velocities strictly from post-gap points (no leakage from gap!)
    post_pos = pos45[:, t_pre + t_gap :, :]  # [N, 15, 2]
    post_vel = np.zeros_like(post_pos)
    post_vel[:, 1:, :] = post_pos[:, 1:, :] - post_pos[:, :-1, :]  # dt = 1 min
    post_vel[:, 0, :] = post_vel[:, 1, :]  # extrapolate first post-gap velocity from first observed post-gap step
    post_spd = np.hypot(post_vel[:, :, 0], post_vel[:, :, 1]) * KNOTS_PER_KM_MIN
    post_course = np.arctan2(post_vel[:, :, 1], post_vel[:, :, 0])
    post_turn = np.zeros((n, t_post), dtype=np.float32)
    post_turn[:, 1:] = wrap_angle_np(np.diff(post_course, axis=1))
    post_turn = np.where(post_spd < 0.5, 0.0, post_turn).astype(np.float32)
    post_feats = np.concatenate(
        [post_pos, post_vel, post_spd[:, :, None], post_turn[:, :, None]],
        axis=-1,
    )

    # Linear Interpolation Bridge across the missing 15-min gap (t = 15..29)
    # Connects p_pre = (0, 0) at t=14 to p_post = post_pos[:, 0, :] at t=30 (16 intervals)
    p_post0 = post_pos[:, 0:1, :]  # [N, 1, 2]
    alpha = (np.arange(1, t_gap + 1, dtype=np.float32) / float(t_gap + 1))[None, :, None]  # [1, 15, 1]
    bridge_pos = p_post0 * alpha  # [N, 15, 2]
    bridge_vel = np.broadcast_to(p_post0 / float(t_gap + 1), (n, t_gap, 2)).copy()
    bridge_spd = np.hypot(bridge_vel[:, :, 0], bridge_vel[:, :, 1]) * KNOTS_PER_KM_MIN
    bridge_turn = np.zeros((n, t_gap), dtype=np.float32)
    gap_feats = np.concatenate(
        [bridge_pos, bridge_vel, bridge_spd[:, :, None], bridge_turn[:, :, None]],
        axis=-1,
    )

    # Assemble 45-step input + binary is_observed channel
    obs_flag = np.zeros((n, t_pre + t_gap + t_post, 1), dtype=np.float32)
    obs_flag[:, :t_pre, 0] = 1.0
    obs_flag[:, t_pre + t_gap :, 0] = 1.0

    seq_in = np.concatenate(
        [np.concatenate([pre_feats, gap_feats, post_feats], axis=1), obs_flag],
        axis=-1,
    ).astype(np.float32)
    gap_true = pos45[:, t_pre : t_pre + t_gap, :].astype(np.float32)
    return seq_in, gap_true, in_sar


class AISGapFillDataset(Dataset):
    def __init__(self, npz_path: Path, max_samples: int = 0):
        seq_in, gap_true, in_sar = build_45min_gap_tensors(npz_path, max_samples=max_samples)
        self.seq_in = torch.from_numpy(seq_in)      # [N, 45, 7]
        self.gap_true = torch.from_numpy(gap_true)  # [N, 15, 2]
        self.in_sar_window = in_sar

    def __len__(self) -> int:
        return len(self.gap_true)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.seq_in[idx], self.gap_true[idx]


def compute_chord_trig(seq_in: torch.Tensor, t_pre: int = 15, t_gap: int = 15) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos_theta, sin_theta) for blackout chord vector from t=14 (0,0) to t=30."""
    chord = seq_in[:, t_pre + t_gap, 0:2]  # [B, 2]
    chord_len = torch.hypot(chord[:, 0], chord[:, 1])
    moving = chord_len > 1e-6
    safe_len = torch.where(moving, chord_len, torch.ones_like(chord_len))
    cos_t = torch.where(moving, chord[:, 0] / safe_len, torch.ones_like(chord_len))
    sin_t = torch.where(moving, chord[:, 1] / safe_len, torch.zeros_like(chord_len))
    return cos_t, sin_t


def rotate_seq_to_chord_frame(
    seq_in: torch.Tensor, t_pre: int = 15, t_gap: int = 15
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate (x, y) and (vx, vy) by -theta so blackout chord points along +x."""
    cos_t, sin_t = compute_chord_trig(seq_in, t_pre=t_pre, t_gap=t_gap)
    c = cos_t[:, None]
    s = sin_t[:, None]

    x, y = seq_in[:, :, 0], seq_in[:, :, 1]
    vx, vy = seq_in[:, :, 2], seq_in[:, :, 3]

    x_rot = x * c + y * s
    y_rot = -x * s + y * c
    vx_rot = vx * c + vy * s
    vy_rot = -vx * s + vy * c

    seq_rot = torch.stack(
        [x_rot, y_rot, vx_rot, vy_rot, seq_in[:, :, 4], seq_in[:, :, 5], seq_in[:, :, 6]],
        dim=-1,
    )
    return seq_rot, cos_t, sin_t


def rotate_xy_to_world(xy_rot: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    c = cos_t[:, None]
    s = sin_t[:, None]
    fwd, lat = xy_rot[:, :, 0], xy_rot[:, :, 1]
    wx = fwd * c - lat * s
    wy = fwd * s + lat * c
    return torch.stack([wx, wy], dim=-1)


def fit_train_scaler(train_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit mean/std on train split ONLY in chord-aligned frame (leave is_observed unscaled)."""
    seq_rot, _, _ = rotate_seq_to_chord_frame(train_seq)
    flat = seq_rot.reshape(-1, seq_rot.shape[-1]).to(torch.float64)
    mean = flat.mean(dim=0)
    std = flat.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    # Keep binary is_observed channel (index 6) as 0 / 1
    mean[6] = 0.0
    std[6] = 1.0
    return mean.to(torch.float32), std.to(torch.float32)


class GapFillBiLSTM(nn.Module):
    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        input_dim: int = 7,
        hidden_dim: int = 128,
        num_layers: int = 2,
        t_pre: int = 15,
        t_gap: int = 15,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.t_pre = t_pre
        self.t_gap = t_gap
        self.register_buffer("feat_mean", feat_mean.view(1, 1, -1))
        self.register_buffer("feat_std", feat_std.view(1, 1, -1))

        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        # Start near zero residual -> epoch 0 starts cleanly at the Linear Interpolation Bridge
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-3)

    def forward(self, seq_in: torch.Tensor) -> torch.Tensor:
        # seq_in: [B, 45, 7] in physical world units (shifted so t=14 is at (0,0))
        seq_rot, cos_t, sin_t = rotate_seq_to_chord_frame(seq_in, self.t_pre, self.t_gap)
        x_norm = (seq_rot - self.feat_mean) / self.feat_std
        h, _ = self.bilstm(x_norm)  # [B, 45, 2*H]
        gap_h = self.norm(h[:, self.t_pre : self.t_pre + self.t_gap, :])  # [B, 15, 2*H]
        delta_xy = self.head(gap_h)  # [B, 15, 2] in chord frame

        # Add learned residual to the Linear Bridge already stored in seq_rot[:, 15:30, 0:2]
        bridge_rot = seq_rot[:, self.t_pre : self.t_pre + self.t_gap, 0:2]
        pred_rot = bridge_rot + delta_xy
        return rotate_xy_to_world(pred_rot, cos_t, sin_t)


def cubic_hermite_baseline(seq_in: np.ndarray, t_pre: int = 15, t_gap: int = 15) -> np.ndarray:
    """Classical Cubic Hermite Spline using entry/exit positions and velocities."""
    p0 = seq_in[:, t_pre - 1, 0:2]            # [N, 2] (0, 0)
    v0 = seq_in[:, t_pre - 1, 2:4]            # [N, 2] km/min
    p1 = seq_in[:, t_pre + t_gap, 0:2]        # [N, 2]
    v1 = seq_in[:, t_pre + t_gap, 2:4]        # [N, 2] km/min
    dur = float(t_gap + 1)                    # 16 minutes
    s = (np.arange(1, t_gap + 1, dtype=np.float32) / dur)[None, :, None]  # [1, 15, 1]
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return (
        h00 * p0[:, None, :]
        + h10 * (dur * v0[:, None, :])
        + h01 * p1[:, None, :]
        + h11 * (dur * v1[:, None, :])
    )


def compute_gap_metrics(pred_km: np.ndarray, target_km: np.ndarray) -> Dict[str, float]:
    err_m = np.hypot(pred_km[:, :, 0] - target_km[:, :, 0], pred_km[:, :, 1] - target_km[:, :, 1]) * 1000.0
    mid = err_m.shape[1] // 2  # minute 8 of 15 (deepest part of blackout)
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
    dataset: AISGapFillDataset,
    device: torch.device,
    batch_size: int = 512,
    mask: np.ndarray | None = None,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds, targets, bridges, seqs = [], [], [], []
    for seq_in, gap_true in loader:
        pred = model(seq_in.to(device)).cpu()
        preds.append(pred.numpy())
        targets.append(gap_true.numpy())
        bridges.append(seq_in[:, 15:30, 0:2].numpy())
        seqs.append(seq_in.numpy())

    pred_arr = np.concatenate(preds, axis=0)
    targ_arr = np.concatenate(targets, axis=0)
    bridge_arr = np.concatenate(bridges, axis=0)
    seq_arr = np.concatenate(seqs, axis=0)
    hermite_arr = cubic_hermite_baseline(seq_arr)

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

    print(f"Loading 45-min blackout windows from {data_dir} (device={device.type})...", flush=True)
    train_ds = AISGapFillDataset(data_dir / "train.npz", max_samples=smoke_limit)
    val_ds = AISGapFillDataset(data_dir / "val.npz", max_samples=smoke_limit)

    feat_mean, feat_std = fit_train_scaler(train_ds.seq_in)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = GapFillBiLSTM(
        feat_mean=feat_mean,
        feat_std=feat_std,
        input_dim=7,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: GapFillBiLSTM | params={n_params:,} | train={len(train_ds):,} | val={len(val_ds):,}", flush=True)

    loss_fn = nn.SmoothL1Loss(beta=args.huber_beta_km)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=args.lr * 0.05)

    config = {
        "task": "dark_vessel_15m_gap_fill",
        "dataset": manifest["dataset_name"],
        "data_dir": str(data_dir),
        "device": device.type,
        "seed": args.seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "huber_beta_km": args.huber_beta_km,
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
        run_name = args.run_name or f"bilstm-gapfill-h{args.hidden_dim}-e{epochs}-{device.type}"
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
            for seq_in, gap_true in train_loader:
                optimizer.zero_grad(set_to_none=True)
                pred = model(seq_in.to(device))
                loss = loss_fn(pred, gap_true.to(device))
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                bs = len(gap_true)
                total_loss += loss.item() * bs
                total_n += bs

            scheduler.step()
            train_loss = total_loss / max(1, total_n)
            val_res = evaluate_split(model, val_ds, device, batch_size=max(512, args.batch_size))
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
                f"val ADE={bm['ade_m']:6.2f}m ({bm['ade_gain_vs_linear_pct']:+5.1f}% vs Line, "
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
            print("Smoke test passed: trained, saved, and reloaded best.pt.", flush=True)
            return

        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        test_ds = AISGapFillDataset(data_dir / "test.npz")
        eval2010_ds = AISGapFillDataset(data_dir / "eval_2010_sar.npz")

        report = {
            "best_epoch": ckpt["epoch"],
            "val_2020": evaluate_split(model, val_ds, device),
            "test_2020": evaluate_split(model, test_ds, device),
            "eval_2010_sar_all": evaluate_split(model, eval2010_ds, device),
            "eval_2010_sar_60m_window": evaluate_split(model, eval2010_ds, device, mask=eval2010_ds.in_sar_window),
        }
        write_json(out_dir / "eval-metrics.json", report)

        print("\n=== FINAL GAP-FILL EVALUATION (BEST CHECKPOINT) ===")
        for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
            r = report[split_key]
            b, l, h = r["bilstm"], r["linear_bridge"], r["cubic_hermite"]
            print(
                f"  {split_key:26s} | BiLSTM ADE={b['ade_m']:6.2f}m (Line {l['ade_m']:6.2f}m [{b['ade_gain_vs_linear_pct']:+5.1f}%], "
                f"Spline {h['ade_m']:6.2f}m [{b['ade_gain_vs_hermite_pct']:+5.1f}%]) | Mid={b['mid_err_m']:6.2f}m"
            )

        if tracker:
            flat = {}
            for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
                for method in ("bilstm", "linear_bridge", "cubic_hermite"):
                    for k, v in report[split_key][method].items():
                        flat[f"{split_key}_{method}_{k}"] = v
            tracker.log_metrics(flat)
            tracker.log_artifact(str(out_dir / "eval-metrics.json"))
            tracker.log_artifact(str(out_dir / "history.json"))
    finally:
        if mlflow_ctx is not None:
            mlflow_ctx.__exit__(None, None, None)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train OceanTrace Dark-Vessel Gap-Fill BiLSTM.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--huber-beta-km", type=float, default=0.05)
    p.add_argument("--hidden-dim", type=int, default=128)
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
