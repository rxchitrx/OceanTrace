#!/usr/bin/env python3
"""
End-to-End Geo-Referenced Dark-Vessel Attribution Simulation (OceanTrace).

Pipeline:
  1. Runs DeepLabv3+ (run-deeplab-scene-disjoint/best.pt) with 8x TTA on matched SAR patches.
  2. Projects predicted oil-slick pixels into WGS84 (lat, lon) via georeferenced_matches.csv bboxes.
  3. Extracts target + distractor 45-min vessel tracks from ais-lstm-v1/eval_2010_sar.npz
     (with automatic fallback to ais-raw-v1/scene-day-positions.csv for any MMSI outside stride grid).
  4. Masks a 15-min transponder blackout (t = 15..29) and runs GapFillBiLSTMv4 (best.pt)
     alongside Linear Bridge and Cubic Hermite Spline baselines.
  5. Ranks all candidate vessels by minimum Mahalanobis distance & 2D Gaussian likelihood to the
     CNN-segmented oil slick, exports summary metrics, and saves 68%/95% corridor overlay figures.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

from train_ais_gapfill_v4 import (
    GapFillBiLSTMv4,
    build_masked_batch_v4,
    cubic_hermite_prior_torch,
)

ROOT = Path(__file__).resolve().parent.parent / "models"
SCENE_DISJOINT_DIR = ROOT / "scene-disjoint"
GEOREF_CSV = ROOT.parent / "scene_matching" / "outputs" / "georeferenced_matches.csv"
AIS_NPZ = ROOT / "ais-lstm-v1" / "eval_2010_sar.npz"
AIS_RAW_CSV = ROOT / "ais-raw-v1" / "scene-day-positions.csv"
DEEPLAB_CKPT = ROOT / "run-deeplab-scene-disjoint" / "best.pt"
V4_CKPT = ROOT / "run-bilstm-gapfill-v4" / "best.pt"
OUT_DIR = ROOT / "simulation_outputs"

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320

CASES = [
    {"name": "Case1_BusySea_palsar_516", "patch_id": "palsar_516", "target_mmsi": 366239093},
    {"name": "Case2_SharpCurve_sentinel_1909", "patch_id": "sentinel_1909", "target_mmsi": 366010028},
    {"name": "Case3_FastBullseye_sentinel_3173", "patch_id": "sentinel_3173", "target_mmsi": 305000041},
    {"name": "Case4_ZeroShotVal_palsar_2999", "patch_id": "palsar_2999", "target_mmsi": 366021094},
    {"name": "Case5_HeavySlick_sentinel_3174", "patch_id": "sentinel_3174", "target_mmsi": 477003114},
]


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_deeplab(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt.get("state_dict") or ckpt
    has_sigmoid = any("segmentation_head.2" in k for k in state.keys())
    model = smp.DeepLabV3Plus(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None if has_sigmoid else "sigmoid",
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict_slick_mask(model: torch.nn.Module, img_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(img_bgr.transpose(2, 0, 1).copy()).to(device, torch.float32)
    x = x / 255.0 * 3.2 - 1.6
    views = [(k, dims) for k in (0, 1) for dims in ((), (-2,), (-1,), (-2, -1))]
    stacked = torch.stack([x.rot90(k, (-2, -1)).flip(dims) for k, dims in views])
    out = model(stacked)
    if out.min() < 0.0 or out.max() > 1.0:
        out = torch.sigmoid(out)
    prob = torch.stack(
        [y.flip(dims).rot90(-k, (-2, -1)) for y, (k, dims) in zip(out.cpu(), views)]
    ).mean(0)[0]
    return prob.numpy() > 0.5


def load_v4_model(ckpt_path: Path, device: torch.device) -> GapFillBiLSTMv4:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = GapFillBiLSTMv4(
        feat_mean=torch.zeros(cfg.get("input_dim", 10)),
        feat_std=torch.ones(cfg.get("input_dim", 10)),
        input_dim=cfg.get("input_dim", 10),
        stem_dim=cfg.get("stem_dim", 128),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_layers=cfg.get("num_layers", 2),
        transformer_layers=cfg.get("transformer_layers", 3),
        attn_heads=cfg.get("attn_heads", 8),
        dropout=cfg.get("dropout", 0.15),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def km_to_latlon(dx_km: np.ndarray, dy_km: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    lat = lat0 + dy_km / KM_PER_DEG_LAT
    lon = lon0 + dx_km / (KM_PER_DEG_LON_EQ * math.cos(math.radians(lat0)))
    return lat, lon


def latlon_to_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    dy_km = (lat - lat0) * KM_PER_DEG_LAT
    dx_km = (lon - lon0) * KM_PER_DEG_LON_EQ * math.cos(math.radians(lat0))
    return dx_km, dy_km


def build_raw_fallback_track(
    raw_df: pd.DataFrame, scene_id: str, mmsi: int, acq_utc: str, center_lat: float, center_lon: float
) -> Tuple[np.ndarray, np.ndarray, float] | None:
    """Extract a 45-min track centered on the ship's closest approach to the SAR patch."""
    sub = raw_df[(raw_df["scene_id"] == scene_id) & (raw_df["MMSI"] == mmsi)].copy()
    if len(sub) < 5:
        return None
    sub["ts"] = pd.to_datetime(sub["BaseDateTime"], utc=True)
    sub = sub.sort_values("ts").drop_duplicates("ts")
    acq_ts = pd.to_datetime(acq_utc, utc=True)
    sub = sub[(sub["ts"] >= acq_ts - pd.Timedelta(minutes=180)) & (sub["ts"] <= acq_ts + pd.Timedelta(minutes=30))]
    if len(sub) < 5:
        return None

    dx_all, dy_all = latlon_to_km(sub["LAT"].to_numpy(), sub["LON"].to_numpy(), center_lat, center_lon)
    closest_idx = int(np.argmin(np.hypot(dx_all, dy_all)))
    t_center = sub.iloc[closest_idx]["ts"]
    t_start = t_center - pd.Timedelta(minutes=22)
    t_end = t_start + pd.Timedelta(minutes=44)
    if t_start < sub["ts"].min():
        t_start = sub["ts"].min()
        t_end = t_start + pd.Timedelta(minutes=44)
    if t_end > sub["ts"].max():
        t_end = sub["ts"].max()
        t_start = t_end - pd.Timedelta(minutes=44)

    grid = pd.date_range(t_start, t_end, freq="1min")
    s_ts = sub["ts"].astype("int64").to_numpy() / 1e9
    g_ts = grid.astype("int64").to_numpy() / 1e9
    if len(grid) < 45 or g_ts[0] < s_ts[0] or g_ts[-1] > s_ts[-1]:
        return None

    lats = np.interp(g_ts, s_ts, sub["LAT"].to_numpy())
    lons = np.interp(g_ts, s_ts, sub["LON"].to_numpy())
    anchor = np.array([lats[29], lons[29]], dtype=np.float64)
    dx, dy = latlon_to_km(lats, lons, anchor[0], anchor[1])
    pos45 = np.stack([dx, dy], axis=-1).astype(np.float32)
    dt_min = float((pd.Timestamp(grid[29]) - acq_ts).total_seconds() / 60.0)
    return pos45, anchor, dt_min


def collect_scene_candidates(
    npz_data: dict,
    raw_df: pd.DataFrame,
    scene_id: str,
    acq_utc: str,
    target_mmsi: int,
    center_lat: float,
    center_lon: float,
) -> List[dict]:
    """Select each vessel's 45-min window whose blackout midpoint (t=22) passes closest to the patch."""
    acq_epoch = datetime.fromisoformat(acq_utc.replace("Z", "+00:00")).timestamp()
    idxs = np.where(npz_data["scene_id"] == scene_id)[0]

    by_mmsi: Dict[int, List[int]] = {}
    for i in idxs:
        m = int(npz_data["mmsi"][i])
        dt_min = (float(npz_data["anchor_time"][i]) - acq_epoch) / 60.0
        if -180.0 <= dt_min <= 30.0:
            by_mmsi.setdefault(m, []).append(i)

    def mid_dist_km(idx: int) -> float:
        anc_lat, anc_lon = npz_data["anchor_latlon"][idx]
        mid_xy = npz_data["Y"][idx, 7]  # t=22 is index 7 of Y (t=15..29)
        mlat, mlon = km_to_latlon(np.array([mid_xy[0]]), np.array([mid_xy[1]]), float(anc_lat), float(anc_lon))
        px, py = latlon_to_km(mlat, mlon, center_lat, center_lon)
        return float(np.hypot(px[0], py[0]))

    candidates = []
    seen_mmsis = set()
    for m, m_idxs in by_mmsi.items():
        best_i = min(m_idxs, key=mid_dist_km)
        pos45 = np.concatenate([npz_data["X"][best_i, :, 0:2], npz_data["Y"][best_i]], axis=0).astype(np.float32)
        anchor = npz_data["anchor_latlon"][best_i].astype(np.float64)
        dt_min = (float(npz_data["anchor_time"][best_i]) - acq_epoch) / 60.0
        candidates.append({"mmsi": m, "pos45": pos45, "anchor": anchor, "dt_min": dt_min})
        seen_mmsis.add(m)

    # Pull any additional active vessels (including target or distractors) from scene-day-positions.csv
    scene_mmsis = raw_df[raw_df["scene_id"] == scene_id]["MMSI"].dropna().astype(int).unique()
    for m in scene_mmsis:
        if int(m) in seen_mmsis:
            continue
        fb = build_raw_fallback_track(raw_df, scene_id, int(m), acq_utc, center_lat, center_lon)
        if fb is not None:
            candidates.append({"mmsi": int(m), "pos45": fb[0], "anchor": fb[1], "dt_min": fb[2]})
            seen_mmsis.add(int(m))

    return candidates


def score_candidate(
    slick_xy_km: np.ndarray,
    pred_xy_km: np.ndarray,
    log_sx: np.ndarray,
    log_sy: np.ndarray,
    rho: np.ndarray,
    cos_t: float,
    sin_t: float,
) -> Tuple[float, float]:
    """
    Compute minimum Mahalanobis distance d_M and peak Gaussian density between a 15-step
    predicted blackout corridor [15, 2] and all CNN slick pixels [M, 2] in local km.
    """
    if len(slick_xy_km) == 0:
        return float("inf"), 0.0
    # Subsample slick pixels if very dense for fast vectorized distance
    if len(slick_xy_km) > 2500:
        step = len(slick_xy_km) // 2500
        slick_xy_km = slick_xy_km[::step]

    # Rotate differences into chord frame where covariance is parameterized by (sx, sy, rho)
    diff = slick_xy_km[None, :, :] - pred_xy_km[:, None, :]  # [15, M, 2]
    dx_c = diff[:, :, 0] * cos_t + diff[:, :, 1] * sin_t
    dy_c = -diff[:, :, 0] * sin_t + diff[:, :, 1] * cos_t

    sx = np.exp(log_sx)[:, None]
    sy = np.exp(log_sy)[:, None]
    r = rho[:, None]
    zx = dx_c / sx
    zy = dy_c / sy
    denom = np.clip(1.0 - r * r, 1e-4, 1.0)
    mahal_sq = (zx * zx - 2.0 * r * zx * zy + zy * zy) / denom
    min_mahal = float(np.sqrt(np.min(mahal_sq)))
    min_euclid_km = float(np.min(np.hypot(diff[:, :, 0], diff[:, :, 1])))
    return min_mahal, min_euclid_km


def confidence_ellipse_points(
    mu_lat: float,
    mu_lon: float,
    sx_km: float,
    sy_km: float,
    rho: float,
    cos_t: float,
    sin_t: float,
    chi2_val: float,
    n_pts: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (lon, lat) polygon vertices for a 2D Gaussian confidence ellipse."""
    cov_chord = np.array(
        [[sx_km**2, rho * sx_km * sy_km], [rho * sx_km * sy_km, sy_km**2]], dtype=np.float64
    )
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    cov_world = rot @ cov_chord @ rot.T
    eigvals, eigvecs = np.linalg.eigh(cov_world)
    eigvals = np.clip(eigvals, 1e-10, None)
    angles = np.linspace(0, 2 * np.pi, n_pts)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=0) * math.sqrt(chi2_val)
    pts_km = (eigvecs @ np.diag(np.sqrt(eigvals)) @ circle).T  # [n_pts, 2]
    lats, lons = km_to_latlon(pts_km[:, 0], pts_km[:, 1], mu_lat, mu_lon)
    return lons, lats


@torch.inference_mode()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    print(f"Running OceanTrace Geo-Referenced Attribution Simulation on {device}...", flush=True)

    deeplab = load_deeplab(DEEPLAB_CKPT, device)
    v4_model = load_v4_model(V4_CKPT, device)

    meta_df = pd.read_csv(SCENE_DISJOINT_DIR / "metadata.csv")
    meta_df["patch_id"] = meta_df["path"].apply(lambda p: Path(p).stem.split("_", 1)[1])
    georef_df = pd.read_csv(GEOREF_CSV).set_index("id")
    npz_raw = np.load(AIS_NPZ, allow_pickle=True)
    npz_data = {k: npz_raw[k] for k in npz_raw.files}
    raw_df = pd.read_csv(AIS_RAW_CSV, usecols=["scene_id", "MMSI", "BaseDateTime", "LAT", "LON"])

    summary_rows = []

    for case in CASES:
        pid = case["patch_id"]
        target_mmsi = case["target_mmsi"]
        mrow = meta_df[meta_df["patch_id"] == pid].iloc[0]
        grow = georef_df.loc[[pid]].iloc[0]

        img_path = SCENE_DISJOINT_DIR / mrow["path"]
        img_bgr = cv2.imread(str(img_path))
        pred_mask = predict_slick_mask(deeplab, img_bgr, device)
        H, W = pred_mask.shape

        # Project CNN oil-slick pixels -> WGS84 (lat, lon)
        rows_idx, cols_idx = np.where(pred_mask)
        lat_grid = np.linspace(grow["bbox_max_lat"], grow["bbox_min_lat"], H)
        lon_grid = np.linspace(grow["bbox_min_lon"], grow["bbox_max_lon"], W)
        slick_lats = lat_grid[rows_idx]
        slick_lons = lon_grid[cols_idx]

        c_lat = float(grow["center_lat"])
        c_lon = float(grow["center_lon"])
        slick_x_km, slick_y_km = latlon_to_km(slick_lats, slick_lons, c_lat, c_lon)
        slick_xy_km = np.stack([slick_x_km, slick_y_km], axis=-1)

        candidates = collect_scene_candidates(
            npz_data, raw_df, mrow["scene"], mrow["acq_utc"], target_mmsi, c_lat, c_lon
            )
        pos45_batch = torch.from_numpy(np.stack([c["pos45"] for c in candidates], axis=0)).to(device)

        # Mask 15-min blackout t=15..29 (origin shifted to t=14 inside build_masked_batch_v4)
        seq_in, _, bridge_pos, _, _ = build_masked_batch_v4(pos45_batch, t_pre=15, t_gap=15, augment=False)
        pred_v4, log_sx, log_sy, rho, cos_t, sin_t = v4_model(seq_in, t_pre=15, t_gap=15, return_aux=False)
        hermite_pos, _, _ = cubic_hermite_prior_torch(
            seq_in[:, 14, 0:2], seq_in[:, 14, 2:4], seq_in[:, 30, 0:2], seq_in[:, 30, 2:4], t_gap=15
        )

        # Shift predictions back to eval_2010_sar anchor (t=29) by adding pos45[:, 14, :]
        offset_t14 = pos45_batch[:, 14:15, :]
        pred_v4_anc = (pred_v4 + offset_t14).cpu().numpy()
        bridge_anc = (bridge_pos + offset_t14).cpu().numpy()
        hermite_anc = (hermite_pos + offset_t14).cpu().numpy()
        log_sx_np = log_sx.cpu().numpy()
        log_sy_np = log_sy.cpu().numpy()
        rho_np = rho.cpu().numpy()
        cos_np = cos_t.cpu().numpy()
        sin_np = sin_t.cpu().numpy()

        scored = []
        for idx, cand in enumerate(candidates):
            anc_lat, anc_lon = cand["anchor"]
            # Convert candidate predicted gap (km relative to anchor) -> patch-centered km
            for method_key, traj_anc in [
                ("v4", pred_v4_anc[idx]),
                ("linear", bridge_anc[idx]),
                ("hermite", hermite_anc[idx]),
            ]:
                glat, glon = km_to_latlon(traj_anc[:, 0], traj_anc[:, 1], anc_lat, anc_lon)
                gx, gy = latlon_to_km(glat, glon, c_lat, c_lon)
                gxy = np.stack([gx, gy], axis=-1)
                if method_key == "v4":
                    d_mahal, d_km_v4 = score_candidate(
                        slick_xy_km, gxy, log_sx_np[idx], log_sy_np[idx], rho_np[idx], float(cos_np[idx]), float(sin_np[idx])
                    )
                    v4_latlon = (glat, glon)
                elif method_key == "linear":
                    _, d_km_lin = score_candidate(
                        slick_xy_km, gxy, np.full(15, -2.5), np.full(15, -2.5), np.zeros(15), 1.0, 0.0
                    )
                else:
                    _, d_km_her = score_candidate(
                        slick_xy_km, gxy, np.full(15, -2.5), np.full(15, -2.5), np.zeros(15), 1.0, 0.0
                    )

            # Ground-truth hidden gap (t=15..29) in lat/lon
            gt_anc = cand["pos45"][15:30]
            gt_lat, gt_lon = km_to_latlon(gt_anc[:, 0], gt_anc[:, 1], anc_lat, anc_lon)
            pre_lat, pre_lon = km_to_latlon(cand["pos45"][:15, 0], cand["pos45"][:15, 1], anc_lat, anc_lon)
            post_lat, post_lon = km_to_latlon(cand["pos45"][30:, 0], cand["pos45"][30:, 1], anc_lat, anc_lon)

            scored.append(
                {
                    "mmsi": cand["mmsi"],
                    "is_target": cand["mmsi"] == target_mmsi,
                    "mahal_v4": d_mahal,
                    "dist_km_v4": d_km_v4,
                    "dist_km_linear": d_km_lin,
                    "dist_km_hermite": d_km_her,
                    "v4_latlon": v4_latlon,
                    "gt_latlon": (gt_lat, gt_lon),
                    "pre_latlon": (pre_lat, pre_lon),
                    "post_latlon": (post_lat, post_lon),
                    "log_sx": log_sx_np[idx],
                    "log_sy": log_sy_np[idx],
                    "rho": rho_np[idx],
                    "cos_t": float(cos_np[idx]),
                    "sin_t": float(sin_np[idx]),
                }
            )

        ranked_v4 = sorted(scored, key=lambda r: r["mahal_v4"])
        ranked_lin = sorted(scored, key=lambda r: r["dist_km_linear"])
        ranked_her = sorted(scored, key=lambda r: r["dist_km_hermite"])

        rank_v4 = next(i + 1 for i, r in enumerate(ranked_v4) if r["is_target"])
        rank_lin = next(i + 1 for i, r in enumerate(ranked_lin) if r["is_target"])
        rank_her = next(i + 1 for i, r in enumerate(ranked_her) if r["is_target"])

        row_summary = {
            "case": case["name"],
            "patch_id": pid,
            "split": mrow["split"],
            "scene": mrow["scene"],
            "target_mmsi": target_mmsi,
            "num_candidates": len(scored),
            "rank_v4_mahal": rank_v4,
            "rank_linear": rank_lin,
            "rank_hermite": rank_her,
            "target_mahal_v4": round(ranked_v4[rank_v4 - 1]["mahal_v4"], 3),
            "target_min_dist_km_v4": round(ranked_v4[rank_v4 - 1]["dist_km_v4"], 3),
        }
        summary_rows.append(row_summary)
        print(
            f"{case['name']:34s} | split={mrow['split']:5s} | ships={len(scored):3d} | "
            f"Rank: v4=#{rank_v4} (d_M={row_summary['target_mahal_v4']:.2f}), "
            f"Hermite=#{rank_her}, Linear=#{rank_lin}",
            flush=True,
        )

        # Render SAR + CNN Slick + 68%/95% Confidence Corridor Overlay
        fig, ax = plt.subplots(figsize=(8, 8), dpi=180)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        extent = [grow["bbox_min_lon"], grow["bbox_max_lon"], grow["bbox_min_lat"], grow["bbox_max_lat"]]
        ax.imshow(img_rgb, extent=extent, aspect="auto", alpha=0.88)
        mask_rgba = np.zeros((H, W, 4), dtype=np.float32)
        mask_rgba[pred_mask] = [1.0, 0.25, 0.1, 0.42]
        ax.imshow(mask_rgba, extent=extent, aspect="auto")

        # Plot distractor vessels in scene
        for cand in scored:
            if cand["is_target"]:
                continue
            glat, glon = cand["v4_latlon"]
            ax.plot(glon, glat, color="#94a3b8", lw=1.0, alpha=0.55)

        # Plot target vessel observed + hidden ground truth + v4 uncertainty ellipses
        tgt = ranked_v4[rank_v4 - 1]
        ax.plot(tgt["pre_latlon"][1], tgt["pre_latlon"][0], color="#38bdf8", lw=2.2, label="Observed Pre-Blackout AIS")
        ax.plot(tgt["post_latlon"][1], tgt["post_latlon"][0], color="#38bdf8", lw=2.2, ls="-.")
        ax.plot(tgt["gt_latlon"][1], tgt["gt_latlon"][0], color="#facc15", lw=2.2, ls="--", label="Hidden Ground-Truth Path")
        ax.plot(tgt["v4_latlon"][1], tgt["v4_latlon"][0], color="#22c55e", lw=2.4, label="GapFillBiLSTMv4 Mean Path")

        for t_step in range(0, 15, 2):
            sx_k = math.exp(float(tgt["log_sx"][t_step]))
            sy_k = math.exp(float(tgt["log_sy"][t_step]))
            r_val = float(tgt["rho"][t_step])
            mu_la = float(tgt["v4_latlon"][0][t_step])
            mu_lo = float(tgt["v4_latlon"][1][t_step])
            for chi2_v, alpha_e in [(2.279, 0.22), (5.991, 0.11)]:
                elon, elat = confidence_ellipse_points(
                    mu_la, mu_lo, sx_k, sy_k, r_val, tgt["cos_t"], tgt["sin_t"], chi2_v
                )
                ax.fill(elon, elat, color="#22c55e", alpha=alpha_e, edgecolor="#22c55e", lw=0.6)

        # Zoom tightly around the SAR patch + target vessel corridor
        all_lons = np.concatenate([[grow["bbox_min_lon"], grow["bbox_max_lon"]], tgt["v4_latlon"][1], tgt["gt_latlon"][1]])
        all_lats = np.concatenate([[grow["bbox_min_lat"], grow["bbox_max_lat"]], tgt["v4_latlon"][0], tgt["gt_latlon"][0]])
        pad_lon = max(0.015, (all_lons.max() - all_lons.min()) * 0.2)
        pad_lat = max(0.015, (all_lats.max() - all_lats.min()) * 0.2)
        ax.set_xlim(all_lons.min() - pad_lon, all_lons.max() + pad_lon)
        ax.set_ylim(all_lats.min() - pad_lat, all_lats.max() + pad_lat)

        slick_patch = mpatches.Patch(color=(1.0, 0.25, 0.1, 0.5), label="DeepLabv3+ Oil Slick Mask")
        corr_patch = mpatches.Patch(color="#22c55e", alpha=0.3, label="v4 68% / 95% Uncertainty Corridor")
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles + [slick_patch, corr_patch], loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_title(
            f"{case['name']} ({mrow['scene']})\n"
            f"Culprit MMSI {target_mmsi} | v4 Rank #{rank_v4}/{len(scored)} (Min Mahalanobis d_M = {row_summary['target_mahal_v4']:.2f})",
            fontsize=10,
        )
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°N)")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{case['name']}.png")
        plt.close(fig)

    (OUT_DIR / "simulation_results.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
    print(f"\nSaved {len(summary_rows)} overlay plots and simulation_results.json to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
