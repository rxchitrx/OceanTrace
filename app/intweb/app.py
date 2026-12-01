#!/usr/bin/env python3
"""
OceanTrace Live Evaluator Demo (app/intweb/app.py)
Interactive 4-stage dark-vessel culprit attribution walkthrough:
  1. SAR Patch Selection & Live DeepLabv3+ (8x TTA) Oil-Slick Segmentation
  2. JAXA KML WGS84 Geo-Referencing & Simulated Transponder Blackout
  3. GapFillBiLSTMv4 Path Reconstruction & 68%/95% Confidence Corridors
  4. Probabilistic Culprit Ranking Leaderboard (Mahalanobis Distance & Likelihood)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
SCENE_MATCH_DIR = REPO_ROOT / "scene_matching"

for p in (str(MODELS_DIR), str(SCENE_MATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from simulate_dark_vessel_attribution import (
    AIS_NPZ,
    AIS_RAW_CSV,
    CASES,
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

st.set_page_config(page_title="OceanTrace — Dark-Vessel Attribution", layout="wide")


@st.cache_resource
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


@torch.inference_mode()
def run_deeplab_prob(model: torch.nn.Module, img_bgr: np.ndarray, device: torch.device) -> np.ndarray:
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
    return prob.numpy()


@torch.inference_mode()
def run_attribution(
    case: dict,
    t_gap: int,
    mask_thresh: float,
    device: torch.device,
    deeplab: torch.nn.Module,
    v4_model: torch.nn.Module,
    meta_df: pd.DataFrame,
    georef_df: pd.DataFrame,
    npz_data: dict,
    raw_df: pd.DataFrame,
):
    pid = case["patch_id"]
    target_mmsi = case["target_mmsi"]
    mrow = meta_df[meta_df["patch_id"] == pid].iloc[0]
    grow = georef_df.loc[[pid]].iloc[0]

    img_bgr = cv2.imread(str(SCENE_DISJOINT_DIR / mrow["path"]))
    prob_map = run_deeplab_prob(deeplab, img_bgr, device)
    pred_mask = prob_map > mask_thresh
    H, W = pred_mask.shape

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

    scored = []
    for idx, cand in enumerate(candidates):
        anc_lat, anc_lon = cand["anchor"]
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
            slick_xy_km, np.stack([lx, ly], axis=-1), np.full(t_gap, -2.5), np.full(t_gap, -2.5), np.zeros(t_gap), 1.0, 0.0
        )

        hlat, hlon = km_to_latlon(hermite_anc[idx, :, 0], hermite_anc[idx, :, 1], anc_lat, anc_lon)
        hx, hy = latlon_to_km(hlat, hlon, c_lat, c_lon)
        _, d_km_her = score_candidate(
            slick_xy_km, np.stack([hx, hy], axis=-1), np.full(t_gap, -2.5), np.full(t_gap, -2.5), np.zeros(t_gap), 1.0, 0.0
        )

        gt_lat, gt_lon = km_to_latlon(cand["pos45"][t_pre:30, 0], cand["pos45"][t_pre:30, 1], anc_lat, anc_lon)
        pre_lat, pre_lon = km_to_latlon(cand["pos45"][:t_pre, 0], cand["pos45"][:t_pre, 1], anc_lat, anc_lon)
        post_lat, post_lon = km_to_latlon(cand["pos45"][30:, 0], cand["pos45"][30:, 1], anc_lat, anc_lon)

        scored.append(
            {
                "mmsi": cand["mmsi"],
                "is_target": cand["mmsi"] == target_mmsi,
                "mahal_v4": d_mahal,
                "dist_km_v4": d_km_v4,
                "dist_km_hermite": d_km_her,
                "dist_km_linear": d_km_lin,
                "v4_latlon": (v4_lat, v4_lon),
                "hermite_latlon": (hlat, hlon),
                "linear_latlon": (llat, llon),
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
    # Softmax likelihood over negative squared Mahalanobis distance (temperature scaled for readability)
    scores = np.array([-0.5 * min(r["mahal_v4"], 50.0) ** 2 for r in ranked_v4], dtype=np.float64)
    scores -= np.max(scores)
    probs = np.exp(scores) / np.sum(np.exp(scores))
    for r, p in zip(ranked_v4, probs):
        r["attribution_prob"] = float(p)

    return img_bgr, prob_map, pred_mask, mrow, grow, ranked_v4


def main():
    st.title("OceanTrace: Multi-Modal Dark-Vessel Oil Spill Attribution")
    st.caption(
        "End-to-End Pipeline: DeepLabv3+ SAR Segmentation (78.66% Oil IoU) → JAXA KML WGS84 Geo-Referencing → "
        "GapFillBiLSTMv4 Anisotropic Uncertainty Corridor Reconstruction (43.23 m ADE)"
    )

    device, deeplab, v4_model, meta_df, georef_df, npz_data, raw_df = load_pipeline_assets()

    with st.sidebar:
        st.header("Simulation Controls")
        case_labels = {
            "Case4_ZeroShotVal_palsar_2999": "Case 4: Held-Out Zero-Shot Val (palsar_2999)",
            "Case1_BusySea_palsar_516": "Case 1: 91-Ship Stress Test (palsar_516)",
            "Case3_FastBullseye_sentinel_3173": "Case 3: Fast Bullseye 17 kt (sentinel_3173)",
            "Case5_HeavySlick_sentinel_3174": "Case 5: Heavy Slick 69% Oil (sentinel_3174)",
            "Case2_SharpCurve_sentinel_1909": "Case 2: Sharp Turn Maneuver (sentinel_1909)",
        }
        selected_name = st.selectbox(
            "Select SAR + AIS Incident Case",
            options=[c["name"] for c in CASES],
            format_func=lambda k: case_labels.get(k, k),
        )
        case = next(c for c in CASES if c["name"] == selected_name)
        t_gap = st.slider("Simulated AIS Blackout Duration (min)", min_value=8, max_value=20, value=15, step=1)
        mask_thresh = st.slider("DeepLabv3+ Slick Threshold", min_value=0.30, max_value=0.70, value=0.50, step=0.05)
        show_baselines = st.checkbox("Show Hermite & Linear Baselines on Map", value=True)
        st.info(f"Running live PyTorch inference on **{str(device).upper()}**")

    img_bgr, prob_map, pred_mask, mrow, grow, ranked_v4 = run_attribution(
        case, t_gap, mask_thresh, device, deeplab, v4_model, meta_df, georef_df, npz_data, raw_df
    )

    target_rank = next(i + 1 for i, r in enumerate(ranked_v4) if r["is_target"])
    tgt = ranked_v4[target_rank - 1]
    ranked_her = sorted(ranked_v4, key=lambda r: r["dist_km_hermite"])
    ranked_lin = sorted(ranked_v4, key=lambda r: r["dist_km_linear"])
    her_rank = next(i + 1 for i, r in enumerate(ranked_her) if r["is_target"])
    lin_rank = next(i + 1 for i, r in enumerate(ranked_lin) if r["is_target"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Split & Scene", f"{mrow['split'].upper()} | {mrow['scene']}")
    m2.metric("Candidate Ships in Scene", f"{len(ranked_v4)} vessels")
    m3.metric("GapFillBiLSTMv4 Culprit Rank", f"#{target_rank} / {len(ranked_v4)}", f"d_M = {tgt['mahal_v4']:.2f}")
    m4.metric("Baseline Ranks (Hermite / Linear)", f"#{her_rank} / #{lin_rank}", f"Min dist = {tgt['dist_km_v4']*1000:.0f} m")

    st.divider()

    # Stage 1: SAR Segmentation
    st.subheader("Stage 1: SAR Oil-Slick Segmentation (DeepLabv3+ MobileNetV2, 8x TTA)")
    c1, c2, c3 = st.columns(3)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    c1.image(img_rgb, caption=f"Raw 256x256 SAR Patch ({case['patch_id']})", use_container_width=True)

    fig_prob, ax_p = plt.subplots(figsize=(4, 4), dpi=140)
    im = ax_p.imshow(prob_map, cmap="inferno", vmin=0.0, vmax=1.0)
    ax_p.axis("off")
    plt.colorbar(im, ax=ax_p, fraction=0.046, pad=0.04)
    c2.pyplot(fig_prob, use_container_width=True)
    plt.close(fig_prob)
    c2.caption("DeepLabv3+ Pixel Probability Heatmap")

    overlay_rgb = img_rgb.copy()
    overlay_rgb[pred_mask] = (overlay_rgb[pred_mask] * 0.45 + np.array([255, 65, 30]) * 0.55).astype(np.uint8)
    c3.image(overlay_rgb, caption=f"Segmented Oil Slick ({pred_mask.mean()*100:.1f}% area)", use_container_width=True)

    st.divider()

    # Stage 2 & 3: Geo-Referenced Reconstruction & Uncertainty Corridor
    col_map, col_tbl = st.columns([1.35, 1.0])

    with col_map:
        st.subheader("Stage 2 & 3: Geo-Referenced Blackout Reconstruction")
        fig, ax = plt.subplots(figsize=(7.5, 7.0), dpi=160)
        extent = [grow["bbox_min_lon"], grow["bbox_max_lon"], grow["bbox_min_lat"], grow["bbox_max_lat"]]
        ax.imshow(img_rgb, extent=extent, aspect="auto", alpha=0.88)
        mask_rgba = np.zeros((*pred_mask.shape, 4), dtype=np.float32)
        mask_rgba[pred_mask] = [1.0, 0.25, 0.1, 0.42]
        ax.imshow(mask_rgba, extent=extent, aspect="auto")

        for cand in ranked_v4:
            if cand["is_target"]:
                continue
            ax.plot(cand["v4_latlon"][1], cand["v4_latlon"][0], color="#94a3b8", lw=0.9, alpha=0.5)

        ax.plot(tgt["pre_latlon"][1], tgt["pre_latlon"][0], color="#38bdf8", lw=2.3, label="Observed Pre-Blackout AIS")
        ax.plot(tgt["post_latlon"][1], tgt["post_latlon"][0], color="#38bdf8", lw=2.3, ls="-.")
        ax.plot(tgt["gt_latlon"][1], tgt["gt_latlon"][0], color="#facc15", lw=2.2, ls="--", label="Hidden Ground-Truth Track")
        ax.plot(tgt["v4_latlon"][1], tgt["v4_latlon"][0], color="#22c55e", lw=2.6, label="GapFillBiLSTMv4 Mean Path")

        if show_baselines:
            ax.plot(tgt["hermite_latlon"][1], tgt["hermite_latlon"][0], color="#f97316", lw=1.7, ls=":", label="Cubic Hermite Baseline")
            ax.plot(tgt["linear_latlon"][1], tgt["linear_latlon"][0], color="#e879f9", lw=1.5, ls=":", label="Linear Bridge Baseline")

        for t_step in range(0, t_gap, 2):
            sx_k = math.exp(float(tgt["log_sx"][t_step]))
            sy_k = math.exp(float(tgt["log_sy"][t_step]))
            r_val = float(tgt["rho"][t_step])
            mu_la = float(tgt["v4_latlon"][0][t_step])
            mu_lo = float(tgt["v4_latlon"][1][t_step])
            for chi2_v, alpha_e in [(2.279, 0.24), (5.991, 0.12)]:
                elon, elat = confidence_ellipse_points(
                    mu_la, mu_lo, sx_k, sy_k, r_val, tgt["cos_t"], tgt["sin_t"], chi2_v
                )
                ax.fill(elon, elat, color="#22c55e", alpha=alpha_e, edgecolor="#22c55e", lw=0.6)

        all_lons = np.concatenate([[grow["bbox_min_lon"], grow["bbox_max_lon"]], tgt["v4_latlon"][1], tgt["gt_latlon"][1]])
        all_lats = np.concatenate([[grow["bbox_min_lat"], grow["bbox_max_lat"]], tgt["v4_latlon"][0], tgt["gt_latlon"][0]])
        pad_lon = max(0.015, (all_lons.max() - all_lons.min()) * 0.22)
        pad_lat = max(0.015, (all_lats.max() - all_lats.min()) * 0.22)
        ax.set_xlim(all_lons.min() - pad_lon, all_lons.max() + pad_lon)
        ax.set_ylim(all_lats.min() - pad_lat, all_lats.max() + pad_lat)

        slick_patch = mpatches.Patch(color=(1.0, 0.25, 0.1, 0.5), label="DeepLabv3+ Oil Slick")
        corr_patch = mpatches.Patch(color="#22c55e", alpha=0.3, label="v4 68% / 95% Corridor")
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles + [slick_patch, corr_patch], loc="upper right", fontsize=7.5, framealpha=0.92)
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°N)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_tbl:
        st.subheader("Stage 4: Culprit Probability Ranking")
        st.markdown(
            f"Candidate vessels ranked by **Minimum Mahalanobis Distance ($d_M$)** between their reconstructed "
            f"{t_gap}-minute blackout corridor and the DeepLabv3+ oil-slick mask:"
        )
        rows = []
        for rank_idx, r in enumerate(ranked_v4[:15], 1):
            rows.append(
                {
                    "Rank": f"#{rank_idx}",
                    "MMSI": str(r["mmsi"]) + ("  [TRUE CULPRIT]" if r["is_target"] else ""),
                    "Mahalanobis d_M": round(r["mahal_v4"], 2),
                    "Min Dist (km)": round(r["dist_km_v4"], 3),
                    "Attribution Prob": f"{r['attribution_prob']*100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown(
            f"**WGS84 Patch Footprint:** `{grow['bbox_min_lat']:.4f}°N` to `{grow['bbox_max_lat']:.4f}°N`, "
            f"`{grow['bbox_min_lon']:.4f}°W` to `{grow['bbox_max_lon']:.4f}°W` (`{grow['geoloc_method']}`)"
        )


if __name__ == "__main__":
    main()