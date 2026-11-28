#!/usr/bin/env python3
"""
Train a physics-guided Residual LSTM for OceanTrace AIS vessel trajectory forecasting.

Task:
  Given 30 minutes of 1-min resampled kinematic history:
    X: [B, 30, 6] -> (x_km, y_km, vx_km_min, vy_km_min, speed_knots, turn_rate_rad_min)
  Predict the next 15 minutes of relative displacement:
    Y: [B, 15, 2] -> (future_x_km, future_y_km) anchored at (0, 0) on t = 29.

Architecture:
  - 2-layer LSTM encoder over standardized history features.
  - Lightweight MLP + step-wise velocity-residual decoder that predicts per-minute
    velocity corrections on top of the last observed velocity (vx_last, vy_last),
    then integrates them via cumsum. This guarantees smooth trajectories and starts
    near the Constant-Velocity (CV) dead-reckoning prior so training focuses on
    learning turns, decelerations, and channel curvature.

Evaluation:
  Reports ADE (m), FDE @ +15m (m), Median FDE (m), and horizon errors (+5m/+10m/+15m)
  against the Constant-Velocity baseline on:
    - 2020 val (199 unseen vessels)
    - 2020 test (200 unseen vessels)
    - 2010 Deepwater Horizon SAR-matched zero-shot eval (297 vessels, 9 scenes)
    - 2010 SAR ±60m overpass subset (1,507 windows)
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
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-runs/run-lstm-v2-heading")
DEFAULT_MLFLOW_URI = "https://dagshub.com/rxchitrx/OceanTrace.mlflow"
SEED = 42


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


def compute_heading_trig(v_last: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos_theta, sin_theta) for heading angle theta = atan2(vy, vx), safe at 0 speed."""
    speed = torch.hypot(v_last[:, 0], v_last[:, 1])
    moving = speed > 1e-6
    safe_speed = torch.where(moving, speed, torch.ones_like(speed))
    cos_t = torch.where(moving, v_last[:, 0] / safe_speed, torch.ones_like(speed))
    sin_t = torch.where(moving, v_last[:, 1] / safe_speed, torch.zeros_like(speed))
    return cos_t, sin_t


def rotate_features_to_heading_frame(x_phys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate (x, y) and (vx, vy) by -theta so v_last aligns with +x (forward)."""
    v_last = x_phys[:, -1, 2:4]
    cos_t, sin_t = compute_heading_trig(v_last)
    c = cos_t[:, None]
    s = sin_t[:, None]

    x, y = x_phys[:, :, 0], x_phys[:, :, 1]
    vx, vy = x_phys[:, :, 2], x_phys[:, :, 3]

    x_rot = x * c + y * s
    y_rot = -x * s + y * c
    vx_rot = vx * c + vy * s
    vy_rot = -vx * s + vy * c

    x_heading = torch.stack(
        [x_rot, y_rot, vx_rot, vy_rot, x_phys[:, :, 4], x_phys[:, :, 5]],
        dim=-1,
    )
    return x_heading, cos_t, sin_t


def rotate_xy_to_world_frame(xy_heading: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    """Rotate predicted (fwd, lat) trajectory back by +theta into world (x_km, y_km)."""
    c = cos_t[:, None]
    s = sin_t[:, None]
    fwd = xy_heading[:, :, 0]
    lat = xy_heading[:, :, 1]
    wx = fwd * c - lat * s
    wy = fwd * s + lat * c
    return torch.stack([wx, wy], dim=-1)


class AISTrajectoryDataset(Dataset):
    def __init__(self, npz_path: Path, max_samples: int = 0):
        data = np.load(npz_path)
        X_phys = data["X"].astype(np.float32)  # [N, T_in, 6]
        Y_phys = data["Y"].astype(np.float32)  # [N, T_out, 2]
        if max_samples > 0:
            X_phys = X_phys[:max_samples]
            Y_phys = Y_phys[:max_samples]

        self.X = torch.from_numpy(X_phys)
        self.Y = torch.from_numpy(Y_phys)
        self.in_sar_window = data["in_sar_window"][: len(X_phys)] if "in_sar_window" in data else None

    def __len__(self) -> int:
        return len(self.Y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]


def fit_train_scaler(train_X: torch.Tensor, heading_frame: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit feature (mean, std) on the train split ONLY (in heading or world frame)."""
    if heading_frame:
        feats, _, _ = rotate_features_to_heading_frame(train_X)
    else:
        feats = train_X
    flat = feats.reshape(-1, feats.shape[-1]).to(torch.float64)
    mean = flat.mean(dim=0)
    std = flat.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean.to(torch.float32), std.to(torch.float32)


class ResidualTrajectoryLSTM(nn.Module):
    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        input_dim: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 2,
        t_out: int = 15,
        dropout: float = 0.15,
        dt_min: float = 1.0,
        heading_frame: bool = True,
    ):
        super().__init__()
        self.t_out = t_out
        self.dt_min = dt_min
        self.heading_frame = heading_frame

        self.register_buffer("feat_mean", feat_mean.view(1, 1, -1))
        self.register_buffer("feat_std", feat_std.view(1, 1, -1))

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, t_out * 2),
        )
        # Small final-layer init so epoch 0 starts cleanly near the Constant-Velocity prior
        nn.init.zeros_(self.decoder[-1].bias)
        nn.init.normal_(self.decoder[-1].weight, mean=0.0, std=1e-3)

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        # x_phys: [B, T_in, 6] in physical world units (km, km/min, knots, rad/min)
        if self.heading_frame:
            x_work, cos_t, sin_t = rotate_features_to_heading_frame(x_phys)
            v_last_work = x_work[:, -1, 2:4]
        else:
            x_work = x_phys
            v_last_work = x_phys[:, -1, 2:4]

        x_norm = (x_work - self.feat_mean) / self.feat_std
        _, (h_n, _) = self.encoder(x_norm)
        context = self.norm(h_n[-1])
        delta_v = self.decoder(context).view(-1, self.t_out, 2)

        step_vel = v_last_work.unsqueeze(1) + delta_v
        pred_work = torch.cumsum(step_vel * self.dt_min, dim=1)

        if self.heading_frame:
            return rotate_xy_to_world_frame(pred_work, cos_t, sin_t)
        return pred_work


def compute_trajectory_metrics(pred_km: np.ndarray, target_km: np.ndarray) -> Dict[str, float]:
    err_m = np.hypot(pred_km[:, :, 0] - target_km[:, :, 0], pred_km[:, :, 1] - target_km[:, :, 1]) * 1000.0
    metrics = {
        "ade_m": round(float(np.mean(err_m)), 2),
        "fde_m": round(float(np.mean(err_m[:, -1])), 2),
        "median_ade_m": round(float(np.median(err_m.mean(axis=1))), 2),
        "median_fde_m": round(float(np.median(err_m[:, -1])), 2),
        "p90_fde_m": round(float(np.quantile(err_m[:, -1], 0.90)), 2),
    }
    for horizon in (5, 10, 15):
        if horizon <= err_m.shape[1]:
            metrics[f"err_{horizon}m_m"] = round(float(np.mean(err_m[:, horizon - 1])), 2)
    return metrics


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    dataset: AISTrajectoryDataset,
    device: torch.device,
    batch_size: int = 512,
    mask: np.ndarray | None = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds, targets, cv_preds = [], [], []
    t_out = dataset.Y.shape[1]
    steps = torch.arange(1, t_out + 1, dtype=torch.float32)[None, :, None]

    for x_phys, y in loader:
        pred = model(x_phys.to(device)).cpu()
        v_last = x_phys[:, -1, 2:4]
        cv = v_last.unsqueeze(1) * steps
        preds.append(pred.numpy())
        targets.append(y.numpy())
        cv_preds.append(cv.numpy())

    pred_arr = np.concatenate(preds, axis=0)
    targ_arr = np.concatenate(targets, axis=0)
    cv_arr = np.concatenate(cv_preds, axis=0)

    if mask is not None:
        pred_arr = pred_arr[mask]
        targ_arr = targ_arr[mask]
        cv_arr = cv_arr[mask]

    lstm_m = compute_trajectory_metrics(pred_arr, targ_arr)
    cv_m = compute_trajectory_metrics(cv_arr, targ_arr)
    lstm_m["ade_gain_vs_cv_pct"] = round(100.0 * (cv_m["ade_m"] - lstm_m["ade_m"]) / max(cv_m["ade_m"], 1e-6), 2)
    lstm_m["fde_gain_vs_cv_pct"] = round(100.0 * (cv_m["fde_m"] - lstm_m["fde_m"]) / max(cv_m["fde_m"], 1e-6), 2)
    return lstm_m, cv_m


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
        f"Loading dataset from {data_dir} (device={device.type}, heading_frame={args.heading_frame})...",
        flush=True,
    )
    train_ds = AISTrajectoryDataset(data_dir / "train.npz", max_samples=smoke_limit)
    val_ds = AISTrajectoryDataset(data_dir / "val.npz", max_samples=smoke_limit)

    feat_mean, feat_std = fit_train_scaler(train_ds.X, heading_frame=args.heading_frame)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    t_out = train_ds.Y.shape[1]
    input_dim = train_ds.X.shape[2]
    model = ResidualTrajectoryLSTM(
        feat_mean=feat_mean,
        feat_std=feat_std,
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        t_out=t_out,
        dropout=args.dropout,
        dt_min=manifest["config"]["step_sec"] / 60.0,
        heading_frame=args.heading_frame,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    frame_label = "heading-frame" if args.heading_frame else "world-frame"
    print(
        f"Model: ResidualTrajectoryLSTM ({frame_label}) | params={n_params:,} | "
        f"train={len(train_ds):,} | val={len(val_ds):,}",
        flush=True,
    )

    loss_fn = nn.SmoothL1Loss(beta=args.huber_beta_km)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=args.lr * 0.05)

    config = {
        "dataset": manifest["dataset_name"],
        "data_dir": str(data_dir),
        "device": device.type,
        "heading_frame": args.heading_frame,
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
        mlflow.set_experiment("AIS Trajectory LSTM / Northern Gulf 2020")
        run_name = args.run_name or f"residual-lstm-{frame_label}-h{args.hidden_dim}-e{epochs}-{device.type}"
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
            for x_phys, y in train_loader:
                optimizer.zero_grad(set_to_none=True)
                pred = model(x_phys.to(device))
                loss = loss_fn(pred, y.to(device))
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                bs = len(y)
                total_loss += loss.item() * bs
                total_n += bs

            scheduler.step()
            train_loss = total_loss / max(1, total_n)
            val_m, _ = evaluate_split(model, val_ds, device, batch_size=max(512, args.batch_size))
            elapsed = time.monotonic() - t0
            lr_now = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "lr": round(lr_now, 7),
                "elapsed_s": round(elapsed, 2),
                **{f"val_{k}": v for k, v in val_m.items()},
            }
            history.append(row)

            improved = val_m["ade_m"] < best_val_ade
            if improved:
                best_val_ade = val_m["ade_m"]
                stale_epochs = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "val_metrics": val_m,
                    },
                    best_path,
                )
            else:
                stale_epochs += 1

            star = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.5f} | "
                f"val ADE={val_m['ade_m']:6.2f}m ({val_m['ade_gain_vs_cv_pct']:+5.1f}% vs CV) | "
                f"val FDE={val_m['fde_m']:6.2f}m | {elapsed:.1f}s{star}",
                flush=True,
            )

            if tracker:
                tracker.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_ade_m": val_m["ade_m"],
                        "val_fde_m": val_m["fde_m"],
                        "val_median_fde_m": val_m["median_fde_m"],
                        "val_ade_gain_vs_cv_pct": val_m["ade_gain_vs_cv_pct"],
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

        test_ds = AISTrajectoryDataset(data_dir / "test.npz")
        eval2010_ds = AISTrajectoryDataset(data_dir / "eval_2010_sar.npz")

        val_lstm, val_cv = evaluate_split(model, val_ds, device)
        test_lstm, test_cv = evaluate_split(model, test_ds, device)
        sar_all_lstm, sar_all_cv = evaluate_split(model, eval2010_ds, device)
        sar_win_lstm, sar_win_cv = evaluate_split(model, eval2010_ds, device, mask=eval2010_ds.in_sar_window)

        report = {
            "best_epoch": ckpt["epoch"],
            "heading_frame": args.heading_frame,
            "val_2020": {"lstm": val_lstm, "constant_velocity": val_cv},
            "test_2020": {"lstm": test_lstm, "constant_velocity": test_cv},
            "eval_2010_sar_all": {"lstm": sar_all_lstm, "constant_velocity": sar_all_cv},
            "eval_2010_sar_60m_window": {"lstm": sar_win_lstm, "constant_velocity": sar_win_cv},
        }
        write_json(out_dir / "eval-metrics.json", report)

        print("\n=== FINAL EVALUATION (BEST CHECKPOINT) ===")
        for split_key, res in report.items():
            if split_key in ("best_epoch", "heading_frame"):
                continue
            lm, cm = res["lstm"], res["constant_velocity"]
            print(
                f"  {split_key:26s} | LSTM ADE={lm['ade_m']:6.2f}m (CV {cm['ade_m']:6.2f}m, {lm['ade_gain_vs_cv_pct']:+5.1f}%) | "
                f"LSTM FDE={lm['fde_m']:6.2f}m (CV {cm['fde_m']:6.2f}m, {lm['fde_gain_vs_cv_pct']:+5.1f}%)"
            )

        if tracker:
            flat = {}
            for split_key in ("val_2020", "test_2020", "eval_2010_sar_all", "eval_2010_sar_60m_window"):
                for k, v in report[split_key]["lstm"].items():
                    flat[f"{split_key}_lstm_{k}"] = v
                for k, v in report[split_key]["constant_velocity"].items():
                    flat[f"{split_key}_cv_{k}"] = v
            tracker.log_metrics(flat)
            tracker.log_artifact(str(out_dir / "eval-metrics.json"))
            tracker.log_artifact(str(out_dir / "history.json"))
    finally:
        if mlflow_ctx is not None:
            mlflow_ctx.__exit__(None, None, None)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train OceanTrace AIS Residual Trajectory LSTM.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--huber-beta-km", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--heading-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically rotate each window into heading-up frame inside forward() and rotate back (default: True).",
    )
    p.add_argument("--run-name", type=str, default="", help="Optional custom MLflow run name.")
    p.add_argument("--smoke-steps", type=int, default=0, help="Run a 1-epoch local smoke test on N batches.")
    p.add_argument("--mlflow", action="store_true", help="Log run metrics & artifacts to DagsHub MLflow.")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
