#!/usr/bin/env python3
"""
OceanTrace Geospatial Forensics Console — Backend API (Starlette + Uvicorn)
Reads models and datasets from /Volumes/APFS/Scratch/oceantrace-publish without
modifying any files in the repository.
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import torch
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

REPO_ROOT = Path(os.environ.get("OCEANTRACE_REPO_ROOT", str(Path(__file__).resolve().parents[3])))
MODELS_DIR = REPO_ROOT / "models"
SCENE_MATCH_DIR = REPO_ROOT / "scene_matching"

for p in (str(MODELS_DIR), str(SCENE_MATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from simulate_dark_vessel_attribution import (
    AIS_NPZ,
    AIS_RAW_CSV,
    CASES as REPO_CASES,
    DEEPLAB_CKPT,
    GEOREF_CSV,
    SCENE_DISJOINT_DIR,
    V4_CKPT,
    collect_scene_candidates,
    confidence_ellipse_points,
    km_to_latlon,
    latlon_to_km,
    load_deeplab,
    load_v4_model,
    resolve_device,
    score_candidate,
)
from train_ais_gapfill_v4 import build_masked_batch_v4, cubic_hermite_prior_torch

CONSOLE_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = CONSOLE_ROOT / "frontend" / "dist"

# Curated real SAR+AIS cases (including the 147.7-deg real hairpin turn on palsar_3037)
CONSOLE_CASES: List[Dict[str, Any]] = [
    {
        "name": "Case6_HairpinTurn_palsar_3037",
        "patch_id": "palsar_3037",
        "target_mmsi": 366203070,
        "title": "Hairpin Turn (148°)",
        "short_title": "148° Turn",
        "subtitle": "Real 147.7° course reversal during AIS blackout",
        "sensor": "ALOS PALSAR",
    },
    {
        "name": "Case4_ZeroShotVal_palsar_2999",
        "patch_id": "palsar_2999",
        "target_mmsi": 366021094,
        "title": "Zero-Shot Validation",
        "short_title": "Zero-Shot Val",
        "subtitle": "Held-out validation scene · 11 m bullseye",
        "sensor": "ALOS PALSAR",
    },
    {
        "name": "Case1_BusySea_palsar_516",
        "patch_id": "palsar_516",
        "target_mmsi": 366239093,
        "title": "91-Ship Stress Test",
        "short_title": "91 Ships",
        "subtitle": "High-density Gulf shipping lane · 91 candidates",
        "sensor": "ALOS PALSAR",
    },
    {
        "name": "Case3_FastBullseye_sentinel_3173",
        "patch_id": "sentinel_3173",
        "target_mmsi": 305000041,
        "title": "Fast Transit (17 kt)",
        "short_title": "Fast 17 kt",
        "subtitle": "High-speed vessel crossing oil slick",
        "sensor": "SENTINEL-1",
    },
    {
        "name": "Case5_HeavySlick_sentinel_3174",
        "patch_id": "sentinel_3174",
        "target_mmsi": 477003114,
        "title": "Heavy Oil Slick",
        "short_title": "Heavy Slick",
        "subtitle": "Dense multi-lobe slick plume",
        "sensor": "SENTINEL-1",
    },
]

# Keep any repo cases accessible by name too
_CASE_BY_NAME: Dict[str, Dict[str, Any]] = {c["name"]: c for c in CONSOLE_CASES}
for rc in REPO_CASES:
    if rc["name"] not in _CASE_BY_NAME:
        _CASE_BY_NAME[rc["name"]] = {
            **rc,
            "title": rc["name"],
            "short_title": rc["patch_id"],
            "subtitle": "",
            "sensor": "SAR",
        }


def _arr_to_png_b64(arr: np.ndarray) -> str:
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@lru_cache(maxsize=1)
def load_pipeline_assets():
    device = resolve_device()
    deeplab = load_deeplab(DEEPLAB_CKPT, device)
    v4_model = load_v4_model(V4_CKPT, device)
    meta_df = pd.read_csv(SCENE_DISJOINT_DIR / "metadata.csv")
    meta_df["patch_id"] = meta_df["path"].apply(lambda p: Path(p).stem.split("_", 1)[1])
    georef_df = pd.read_csv(GEOREF_CSV).set_index("id")
    npz_raw = np.load(AIS_NPZ, allow_pickle=True)
    npz_data = {k: npz_raw[k] for k in npz_raw.files}
    raw_df = pd.read_csv(AIS_RAW_CSV, usecols=["scene_id", "MMSI", "BaseDateTime", "LAT", "LON"])
    return device, deeplab, v4_model, meta_df, georef_df, npz_data, raw_df


@lru_cache(maxsize=1)
def _load_scenes_index() -> Dict[str, Any]:
    scenes_path = REPO_ROOT / "datasets" / "SOS" / "metadata" / "scenes.json"
    if not scenes_path.exists():
        return {}
    import json
    items = json.loads(scenes_path.read_text())
    return {item.get("published_id", ""): item for item in items}


@lru_cache(maxsize=16)
def get_full_scene_overlay(scene_id: str) -> Dict[str, Any] | None:
    """Load the pixel-locked native GeoTIFF full-scene PNG (fitted directly to georeferenced_matches.csv)."""
    import json
    cache_png = CONSOLE_ROOT / "cache" / "scenes" / f"{scene_id}.png"
    cache_json = CONSOLE_ROOT / "cache" / "scenes" / f"{scene_id}.json"
    if cache_png.exists() and cache_json.exists():
        meta = json.loads(cache_json.read_text())
        b64 = "data:image/png;base64," + base64.b64encode(cache_png.read_bytes()).decode("ascii")
        return {
            "scene_id": scene_id,
            "scene_bbox": meta["scene_bbox"],
            "footprint": meta["footprint"],
            "scene_png_b64": b64,
        }
    return None


@lru_cache(maxsize=16)
def _get_scene_affine(scene_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit exact native (x, y) -> (lat, lon) linear mapping from georeferenced_matches.csv."""
    _, _, _, _, georef_df, _, _ = load_pipeline_assets()
    sub = georef_df[georef_df["scene"] == scene_id]
    if len(sub) < 3:
        return None
    cx = sub["x"].to_numpy(dtype=np.float64) + sub["footprint"].to_numpy(dtype=np.float64) * 0.5
    cy = sub["y"].to_numpy(dtype=np.float64) + sub["footprint"].to_numpy(dtype=np.float64) * 0.5
    A = np.column_stack([cx, cy, np.ones_like(cx)])
    coef_lat, *_ = np.linalg.lstsq(A, sub["center_lat"].to_numpy(dtype=np.float64), rcond=None)
    coef_lon, *_ = np.linalg.lstsq(A, sub["center_lon"].to_numpy(dtype=np.float64), rcond=None)
    return coef_lat, coef_lon


def _warp_patch_to_wgs84(arr: np.ndarray, grow: dict, scene_id: str, is_mask: bool = False) -> np.ndarray:
    """Warp a 256x256 north-up patch/mask by the exact ~11-deg native scene tilt so it locks pixel-for-pixel onto the full satellite scene."""
    aff = _get_scene_affine(scene_id)
    if aff is None:
        return arr
    coef_lat, coef_lon = aff
    x0, y0, fp = float(grow["x"]), float(grow["y"]), float(grow["footprint"])
    H, W = arr.shape[:2]
    bmin_la, bmax_la = float(grow["bbox_min_lat"]), float(grow["bbox_max_lat"])
    bmin_lo, bmax_lo = float(grow["bbox_min_lon"]), float(grow["bbox_max_lon"])

    def nat_to_out(nx: float, ny: float) -> list[float]:
        la = float(coef_lat[0] * nx + coef_lat[1] * ny + coef_lat[2])
        lo = float(coef_lon[0] * nx + coef_lon[1] * ny + coef_lon[2])
        ox = (lo - bmin_lo) / max(bmax_lo - bmin_lo, 1e-9) * (W - 1)
        oy = (bmax_la - la) / max(bmax_la - bmin_la, 1e-9) * (H - 1)
        return [ox, oy]

    src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    dst = np.array([
        nat_to_out(x0, y0),
        nat_to_out(x0 + fp, y0),
        nat_to_out(x0 + fp, y0 + fp),
        nat_to_out(x0, y0 + fp),
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.warpPerspective(arr, M, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@lru_cache(maxsize=16)
@torch.inference_mode()
def get_patch_sar_and_prob(patch_id: str) -> Dict[str, Any]:
    """Cache DeepLabv3+ 8x TTA inference per patch so slider tweaks are instantaneous."""
    device, deeplab, _, meta_df, georef_df, _, _ = load_pipeline_assets()
    # When both train_<id> and val_<id> exist (e.g. palsar_516), pick val_<id> which matches the native GeoTIFF coordinates
    m_matches = meta_df[meta_df["patch_id"] == patch_id]
    mrow = m_matches.iloc[-1] if len(m_matches) > 1 else m_matches.iloc[0]
    g_matches = georef_df.loc[[patch_id]]
    grow = g_matches.iloc[-1] if len(g_matches) > 1 else g_matches.iloc[0]

    img_bgr = cv2.imread(str(SCENE_DISJOINT_DIR / mrow["path"]))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    x = torch.from_numpy(img_bgr.transpose(2, 0, 1).copy()).to(device, torch.float32)
    x = x / 255.0 * 3.2 - 1.6
    views = [(k, dims) for k in (0, 1) for dims in ((), (-2,), (-1,), (-2, -1))]
    stacked = torch.stack([x.rot90(k, (-2, -1)).flip(dims) for k, dims in views])
    out = deeplab(stacked)
    if out.min() < 0.0 or out.max() > 1.0:
        out = torch.sigmoid(out)
    prob_map = (
        torch.stack([y.flip(dims).rot90(-k, (-2, -1)) for y, (k, dims) in zip(out.cpu(), views)])
        .mean(0)[0]
        .numpy()
    )

    # Align patch and probability map into the native north-up satellite scene orientation
    orient_map = {"rot0": 0, "rot90": 1, "rot180": 2, "rot270": 3}
    rot_k = orient_map.get(str(grow.get("orient", "rot0")), 0)
    if rot_k:
        img_rgb = np.ascontiguousarray(np.rot90(img_rgb, rot_k))
        prob_map = np.ascontiguousarray(np.rot90(prob_map, rot_k))

    heatmap_rgba = (cm.inferno(np.clip(prob_map, 0.0, 1.0)) * 255).astype(np.uint8)
    heatmap_rgb = heatmap_rgba[:, :, :3]

    return {
        "img_rgb": img_rgb,
        "prob_map": prob_map,
        "raw_png_b64": _arr_to_png_b64(img_rgb),
        "heatmap_png_b64": _arr_to_png_b64(heatmap_rgb),
        "mrow": mrow.to_dict(),
        "grow": grow.to_dict(),
    }


def _extract_post_follow_track(
    raw_df: pd.DataFrame,
    scene_id: str,
    mmsi: int,
    acq_utc: str,
    dt_min: float,
    extra_minutes: int = 35,
) -> List[List[float]]:
    """Pull real post-blackout AIS follow-through (+extra_minutes after t=44) from scene-day-positions.csv."""
    sub = raw_df[(raw_df["scene_id"] == scene_id) & (raw_df["MMSI"] == mmsi)]
    if len(sub) < 2:
        return []
    ts = pd.to_datetime(sub["BaseDateTime"], utc=True)
    acq_ts = pd.to_datetime(acq_utc, utc=True)
    # anchor_time is t=29 (end of blackout); t=44 is +15 min after anchor
    t_post_end = acq_ts + pd.Timedelta(minutes=dt_min + 15.0)
    t_follow_end = t_post_end + pd.Timedelta(minutes=extra_minutes)
    mask = (ts >= t_post_end) & (ts <= t_follow_end)
    follow = sub.loc[mask].assign(_ts=ts[mask]).sort_values("_ts").drop_duplicates("_ts")
    if len(follow) == 0:
        return []
    return [
        [round(float(la), 6), round(float(lo), 6)]
        for la, lo in zip(follow["LAT"].to_numpy(), follow["LON"].to_numpy())
    ]


@torch.inference_mode()
def compute_attribution(case_name: str, t_gap: int, mask_thresh: float) -> Dict[str, Any]:
    case = _CASE_BY_NAME.get(case_name)
    if case is None:
        raise ValueError(f"Unknown case_name: {case_name}")

    t_gap = max(8, min(20, int(t_gap)))
    mask_thresh = max(0.25, min(0.80, float(mask_thresh)))

    device, _, v4_model, _, _, npz_data, raw_df = load_pipeline_assets()
    pid = case["patch_id"]
    target_mmsi = int(case["target_mmsi"])

    sar = get_patch_sar_and_prob(pid)
    img_rgb = sar["img_rgb"]
    prob_map = sar["prob_map"]
    mrow = sar["mrow"]
    grow = sar["grow"]

    scene_id_str = str(mrow["scene"])
    pred_mask_raw = prob_map > mask_thresh
    H, W = pred_mask_raw.shape

    # Composite SAR + orange oil-slick overlay for the square forensics tab
    overlay_rgb = img_rgb.copy()
    overlay_rgb[pred_mask_raw] = (
        overlay_rgb[pred_mask_raw].astype(np.float32) * 0.45 + np.array([255, 107, 53], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    # Warp patch & orange mask by the exact native scene tilt so they lock pixel-for-pixel onto the full satellite scene on Leaflet
    pred_mask = _warp_patch_to_wgs84(pred_mask_raw.astype(np.uint8), grow, scene_id_str, is_mask=True) > 0
    img_rgba_map = np.dstack([img_rgb, np.full((H, W), 255, dtype=np.uint8)])
    warped_patch_rgba = _warp_patch_to_wgs84(img_rgba_map, grow, scene_id_str, is_mask=False)
    mask_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    mask_rgba[pred_mask] = [255, 107, 53, 180]

    rows_idx, cols_idx = np.where(pred_mask)
    lat_grid = np.linspace(float(grow["bbox_max_lat"]), float(grow["bbox_min_lat"]), H)
    lon_grid = np.linspace(float(grow["bbox_min_lon"]), float(grow["bbox_max_lon"]), W)
    slick_lats = lat_grid[rows_idx]
    slick_lons = lon_grid[cols_idx]

    c_lat = float(grow["center_lat"])
    c_lon = float(grow["center_lon"])
    slick_x_km, slick_y_km = latlon_to_km(slick_lats, slick_lons, c_lat, c_lon)
    slick_xy_km = np.stack([slick_x_km, slick_y_km], axis=-1) if len(slick_x_km) else np.zeros((0, 2))
    if len(slick_lats) > 0:
        slick_centroid = [round(float(np.mean(slick_lats)), 6), round(float(np.mean(slick_lons)), 6)]
        slick_latlon_sub = np.stack([slick_lats, slick_lons], axis=-1)
        if len(slick_xy_km) > 2500:
            step_s = len(slick_xy_km) // 2500
            slick_xy_sub = slick_xy_km[::step_s]
            slick_latlon_sub = slick_latlon_sub[::step_s]
        else:
            slick_xy_sub = slick_xy_km
        centered = slick_xy_sub - np.mean(slick_xy_sub, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis_dx, axis_dy = float(vt[0, 0]), float(vt[0, 1])
        slick_bearing_deg = round((math.degrees(math.atan2(axis_dx, axis_dy)) + 180.0) % 180.0, 1)
    else:
        slick_centroid = [round(c_lat, 6), round(c_lon, 6)]
        slick_xy_sub = np.zeros((0, 2))
        slick_latlon_sub = np.zeros((0, 2))
        slick_bearing_deg = 0.0

    candidates = collect_scene_candidates(
        npz_data, raw_df, str(mrow["scene"]), str(mrow["acq_utc"]), target_mmsi, c_lat, c_lon
    )
    pos45_batch = torch.from_numpy(np.stack([c["pos45"] for c in candidates], axis=0)).to(device)

    t_pre = 30 - t_gap
    seq_in, _, bridge_pos, _, _ = build_masked_batch_v4(pos45_batch, t_pre=t_pre, t_gap=t_gap, augment=False)
    pred_v4, log_sx, log_sy, rho, cos_t, sin_t = v4_model(seq_in, t_pre=t_pre, t_gap=t_gap, return_aux=False)
    hermite_pos, _, _ = cubic_hermite_prior_torch(
        seq_in[:, t_pre - 1, 0:2],
        seq_in[:, t_pre - 1, 2:4],
        seq_in[:, 30, 0:2],
        seq_in[:, 30, 2:4],
        t_gap=t_gap,
    )

    offset_anchor = pos45_batch[:, t_pre - 1 : t_pre, :]
    pred_v4_anc = (pred_v4 + offset_anchor).cpu().numpy()
    bridge_anc = (bridge_pos + offset_anchor).cpu().numpy()
    hermite_anc = (hermite_pos + offset_anchor).cpu().numpy()

    log_sx_np = log_sx.cpu().numpy()
    log_sy_np = log_sy.cpu().numpy()
    rho_np = rho.cpu().numpy()
    cos_np = cos_t.cpu().numpy()
    sin_np = sin_t.cpu().numpy()

    def _to_pairs(lats: np.ndarray, lons: np.ndarray) -> List[List[float]]:
        return [[round(float(la), 6), round(float(lo), 6)] for la, lo in zip(lats, lons)]

    scored: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        anc_lat, anc_lon = float(cand["anchor"][0]), float(cand["anchor"][1])
        pos45 = cand["pos45"]
        gt_gap = pos45[t_pre:30]

        # Compute actual heading change across the blackout window
        pre_i0 = max(0, t_pre - 5)
        v_pre = pos45[t_pre - 1] - pos45[pre_i0]
        v_post = pos45[min(44, 34)] - pos45[30]
        n_pre = float(np.linalg.norm(v_pre))
        n_post = float(np.linalg.norm(v_post))
        if n_pre > 1e-4 and n_post > 1e-4:
            cos_a = float(np.clip(np.dot(v_pre, v_post) / (n_pre * n_post), -1.0, 1.0))
            turn_deg = float(math.degrees(math.acos(cos_a)))
        else:
            turn_deg = 0.0

        # Trajectory reconstruction errors vs hidden ground truth (meters)
        err_v4_m = np.linalg.norm(pred_v4_anc[idx] - gt_gap, axis=-1) * 1000.0
        err_her_m = np.linalg.norm(hermite_anc[idx] - gt_gap, axis=-1) * 1000.0
        err_lin_m = np.linalg.norm(bridge_anc[idx] - gt_gap, axis=-1) * 1000.0

        v4_lat, v4_lon = km_to_latlon(pred_v4_anc[idx, :, 0], pred_v4_anc[idx, :, 1], anc_lat, anc_lon)
        vx, vy = latlon_to_km(v4_lat, v4_lon, c_lat, c_lon)
        d_mahal, d_km_v4 = score_candidate(
            slick_xy_km,
            np.stack([vx, vy], axis=-1),
            log_sx_np[idx],
            log_sy_np[idx],
            rho_np[idx],
            float(cos_np[idx]),
            float(sin_np[idx]),
        )

        llat, llon = km_to_latlon(bridge_anc[idx, :, 0], bridge_anc[idx, :, 1], anc_lat, anc_lon)
        lx, ly = latlon_to_km(llat, llon, c_lat, c_lon)
        _, d_km_lin = score_candidate(
            slick_xy_km,
            np.stack([lx, ly], axis=-1),
            np.full(t_gap, -2.5),
            np.full(t_gap, -2.5),
            np.zeros(t_gap),
            1.0,
            0.0,
        )

        hlat, hlon = km_to_latlon(hermite_anc[idx, :, 0], hermite_anc[idx, :, 1], anc_lat, anc_lon)
        hx, hy = latlon_to_km(hlat, hlon, c_lat, c_lon)
        _, d_km_her = score_candidate(
            slick_xy_km,
            np.stack([hx, hy], axis=-1),
            np.full(t_gap, -2.5),
            np.full(t_gap, -2.5),
            np.zeros(t_gap),
            1.0,
            0.0,
        )

        if len(slick_xy_sub) > 0:
            v_xy = np.stack([vx, vy], axis=-1)
            d_mat = np.hypot(slick_xy_sub[None, :, 0] - v_xy[:, None, 0], slick_xy_sub[None, :, 1] - v_xy[:, None, 1])
            flat_i = int(np.argmin(d_mat))
            cpa_step, cpa_sidx = divmod(flat_i, d_mat.shape[1])
            cpa_vessel = [round(float(v4_lat[cpa_step]), 6), round(float(v4_lon[cpa_step]), 6)]
            cpa_slick = [round(float(slick_latlon_sub[cpa_sidx, 0]), 6), round(float(slick_latlon_sub[cpa_sidx, 1]), 6)]
            cpa_t_min = int(t_pre + cpa_step)
            cpa_rel_sar_min = round(float(cand["dt_min"]) - (29 - cpa_t_min), 1)
        else:
            cpa_vessel = [round(float(v4_lat[0]), 6), round(float(v4_lon[0]), 6)]
            cpa_slick = slick_centroid
            cpa_t_min = int(t_pre)
            cpa_rel_sar_min = round(float(cand["dt_min"]), 1)

        gt_lat, gt_lon = km_to_latlon(gt_gap[:, 0], gt_gap[:, 1], anc_lat, anc_lon)
        pre_lat, pre_lon = km_to_latlon(pos45[:t_pre, 0], pos45[:t_pre, 1], anc_lat, anc_lon)
        post_lat, post_lon = km_to_latlon(pos45[30:, 0], pos45[30:, 1], anc_lat, anc_lon)

        scored.append(
            {
                "mmsi": int(cand["mmsi"]),
                "is_target": int(cand["mmsi"]) == target_mmsi,
                "mahal_v4": float(d_mahal) if math.isfinite(d_mahal) else 999.0,
                "dist_km_v4": float(d_km_v4),
                "dist_km_hermite": float(d_km_her),
                "dist_km_linear": float(d_km_lin),
                "turn_deg": round(turn_deg, 1),
                "ade_m_v4": round(float(np.mean(err_v4_m)), 1),
                "ade_m_hermite": round(float(np.mean(err_her_m)), 1),
                "ade_m_linear": round(float(np.mean(err_lin_m)), 1),
                "max_err_m_v4": round(float(np.max(err_v4_m)), 1),
                "max_err_m_hermite": round(float(np.max(err_her_m)), 1),
                "max_err_m_linear": round(float(np.max(err_lin_m)), 1),
                "cpa_vessel": cpa_vessel,
                "cpa_slick": cpa_slick,
                "cpa_t_min": cpa_t_min,
                "cpa_rel_sar_min": cpa_rel_sar_min,
                "pre_track": _to_pairs(pre_lat, pre_lon),
                "post_track": _to_pairs(post_lat, post_lon),
                "gt_track": _to_pairs(gt_lat, gt_lon),
                "v4_track": _to_pairs(v4_lat, v4_lon),
                "hermite_track": _to_pairs(hlat, hlon),
                "linear_track": _to_pairs(llat, llon),
                "_dt_min": float(cand["dt_min"]),
                "_idx": idx,
                "_v4_lat": v4_lat,
                "_v4_lon": v4_lon,
            }
        )

    ranked_v4 = sorted(scored, key=lambda r: r["mahal_v4"])
    ranked_her = sorted(scored, key=lambda r: r["dist_km_hermite"])
    ranked_lin = sorted(scored, key=lambda r: r["dist_km_linear"])

    her_rank_map = {r["mmsi"]: i + 1 for i, r in enumerate(ranked_her)}
    lin_rank_map = {r["mmsi"]: i + 1 for i, r in enumerate(ranked_lin)}

    # Calibrated open-world Student-t attribution likelihood (accounts for drift/georef uncertainty
    # + an explicit unattributed/background hypothesis so distant vessels never claim 100%)
    sigma_m, sigma_km, nu, bg_z = 3.5, 0.35, 3.0, 2.8
    log_w = []
    for r in ranked_v4:
        z_m = r["mahal_v4"] / sigma_m
        z_d = r["dist_km_v4"] / sigma_km
        z2 = 0.5 * (z_m * z_m + z_d * z_d)
        log_w.append(-0.5 * (nu + 2.0) * math.log1p(z2 / nu))
    log_bg = -0.5 * (nu + 2.0) * math.log1p((bg_z * bg_z) / nu)
    all_lw = np.array(log_w + [log_bg], dtype=np.float64)
    all_lw -= np.max(all_lw)
    w = np.exp(all_lw)
    all_probs = w / np.sum(w)
    probs = all_probs[:-1]
    unattributed_prob = float(all_probs[-1])

    vessels_out: List[Dict[str, Any]] = []
    for rank_i, (r, prob) in enumerate(zip(ranked_v4, probs), start=1):
        idx = r["_idx"]
        include_ellipses = rank_i <= 10 or r["is_target"]
        ellipses_68: List[List[List[float]]] = []
        ellipses_95: List[List[List[float]]] = []
        if include_ellipses:
            for t_step in range(t_gap):
                sx_k = math.exp(float(log_sx_np[idx, t_step]))
                sy_k = math.exp(float(log_sy_np[idx, t_step]))
                r_val = float(rho_np[idx, t_step])
                mu_la = float(r["_v4_lat"][t_step])
                mu_lo = float(r["_v4_lon"][t_step])
                c_val = float(cos_np[idx])
                s_val = float(sin_np[idx])
                e68_lon, e68_lat = confidence_ellipse_points(
                    mu_la, mu_lo, sx_k, sy_k, r_val, c_val, s_val, 2.279, n_pts=32
                )
                e95_lon, e95_lat = confidence_ellipse_points(
                    mu_la, mu_lo, sx_k, sy_k, r_val, c_val, s_val, 5.991, n_pts=32
                )
                ellipses_68.append(_to_pairs(e68_lat, e68_lon))
                ellipses_95.append(_to_pairs(e95_lat, e95_lon))

        vessels_out.append(
            {
                "rank": rank_i,
                "rank_hermite": her_rank_map[r["mmsi"]],
                "rank_linear": lin_rank_map[r["mmsi"]],
                "mmsi": r["mmsi"],
                "is_target": r["is_target"],
                "mahal_v4": round(r["mahal_v4"], 3),
                "dist_km_v4": round(r["dist_km_v4"], 4),
                "dist_km_hermite": round(r["dist_km_hermite"], 4),
                "dist_km_linear": round(r["dist_km_linear"], 4),
                "turn_deg": r["turn_deg"],
                "ade_m_v4": r["ade_m_v4"],
                "ade_m_hermite": r["ade_m_hermite"],
                "ade_m_linear": r["ade_m_linear"],
                "max_err_m_v4": r["max_err_m_v4"],
                "max_err_m_hermite": r["max_err_m_hermite"],
                "max_err_m_linear": r["max_err_m_linear"],
                "attribution_prob": round(float(prob), 5),
                "cpa_vessel": r["cpa_vessel"],
                "cpa_slick": r["cpa_slick"],
                "cpa_t_min": r["cpa_t_min"],
                "cpa_rel_sar_min": r["cpa_rel_sar_min"],
                "pre_track": r["pre_track"],
                "post_track": r["post_track"],
                "post_follow_track": (
                    _extract_post_follow_track(
                        raw_df, str(mrow["scene"]), r["mmsi"], str(mrow["acq_utc"]), r["_dt_min"], extra_minutes=35
                    )
                    if include_ellipses
                    else []
                ),
                "gt_track": r["gt_track"],
                "v4_track": r["v4_track"],
                "hermite_track": r["hermite_track"],
                "linear_track": r["linear_track"],
                "ellipses_68": ellipses_68,
                "ellipses_95": ellipses_95,
            }
        )

    tgt = next(v for v in vessels_out if v["is_target"])

    return {
        "case": {
            "name": case_name,
            "patch_id": pid,
            "title": case.get("title", case_name),
            "short_title": case.get("short_title", pid),
            "subtitle": case.get("subtitle", ""),
            "sensor": case.get("sensor", "SAR"),
            "split": str(mrow["split"]).upper(),
            "scene": str(mrow["scene"]),
            "acq_utc": str(mrow["acq_utc"]),
            "geoloc_method": str(grow["geoloc_method"]),
            "device": str(device).upper(),
        },
        "bbox": [
            float(grow["bbox_min_lat"]),
            float(grow["bbox_min_lon"]),
            float(grow["bbox_max_lat"]),
            float(grow["bbox_max_lon"]),
        ],
        "full_scene": get_full_scene_overlay(str(mrow["scene"])),
        "center": [c_lat, c_lon],
        "params": {
            "t_pre": t_pre,
            "t_gap": t_gap,
            "t_post": 15,
            "total_steps": 45,
            "mask_thresh": mask_thresh,
        },
        "slick": {
            "area_pct": round(float(pred_mask.mean() * 100.0), 2),
            "pixel_count": int(pred_mask.sum()),
            "centroid": slick_centroid,
            "bearing_deg": slick_bearing_deg,
            "raw_png_b64": _arr_to_png_b64(warped_patch_rgba),
            "heatmap_png_b64": sar["heatmap_png_b64"],
            "mask_rgba_png_b64": _arr_to_png_b64(mask_rgba),
            "overlay_png_b64": _arr_to_png_b64(overlay_rgb),
        },
        "summary": {
            "num_candidates": len(vessels_out),
            "target_mmsi": target_mmsi,
            "target_rank_v4": tgt["rank"],
            "target_rank_hermite": tgt["rank_hermite"],
            "target_rank_linear": tgt["rank_linear"],
            "target_mahal_v4": tgt["mahal_v4"],
            "target_dist_m_v4": round(tgt["dist_km_v4"] * 1000.0, 1),
            "target_turn_deg": tgt["turn_deg"],
            "target_ade_m_v4": tgt["ade_m_v4"],
            "target_ade_m_hermite": tgt["ade_m_hermite"],
            "target_ade_m_linear": tgt["ade_m_linear"],
            "target_attribution_prob": tgt["attribution_prob"],
            "unattributed_prob": round(unattributed_prob, 5),
        },
        "vessels": vessels_out,
    }


async def api_health(request: Request) -> Response:
    return JSONResponse({"status": "ok"})


async def api_cases(request: Request) -> Response:
    return JSONResponse({"cases": CONSOLE_CASES})


async def api_attribution(request: Request) -> Response:
    case_name = request.query_params.get("case_name", CONSOLE_CASES[0]["name"])
    t_gap = int(request.query_params.get("t_gap", "15"))
    mask_thresh = float(request.query_params.get("mask_thresh", "0.5"))
    try:
        data = compute_attribution(case_name, t_gap, mask_thresh)
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def spa_index(request: Request) -> Response:
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"message": "Build frontend/dist first."})


routes = [
    Route("/api/health", api_health),
    Route("/api/cases", api_cases),
    Route("/api/attribution", api_attribution),
]

if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    routes.append(Mount("/assets", app=StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets"))

routes.append(Route("/", spa_index))
routes.append(Route("/{path:path}", spa_index))

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
