#!/usr/bin/env python3
"""
Prepare the leak-free, vessel-disjoint AIS trajectory dataset (ais-lstm-v1)
for OceanTrace LSTM training and 2010 SAR-matched zero-shot evaluation.

Pipeline:
1. Reads raw 2020 Northern Gulf clean AIS CSV (training/val/test source) and
   2010 SAR-matched AIS CSV (zero-shot out-of-distribution eval source).
2. Deduplicates conflicting timestamps, computes geodesic speeds, and splits
   tracks on reception gaps (> max_gap_sec) or implausible jumps (> max_speed_knots).
3. Filters out stationary/anchored/moored segments (requires duration >= window_len,
   bounding-box diagonal >= min_diag_m, median reported SOG >= min_median_sog_knots).
4. Resamples each continuous moving segment onto a uniform 1-minute grid via linear
   interpolation, then computes translation-invariant local-tangent-plane kinematic
   features (relative x_km, y_km, vx, vy, kinematic speed_knots, turn_rate_rad_min).
   Sensor Heading (52%+ unavailable sentinel 511) and raw COG sentinels are excluded
   so 2020 and 2010 share an identical, sensor-consistent kinematic feature space.
5. Splits 2020 tracks strictly vessel-disjoint by MMSI (70% train / 15% val / 15% test)
   with hard zero-overlap assertions.
6. Fits input feature normalization statistics (mean/std) on the train split ONLY
   and saves them to scaler.json (arrays are stored in physical float32 units so
   downstream PyTorch datasets can inspect physical quantities and standardize cleanly).
7. Computes a Constant-Velocity (CV) dead-reckoning baseline (ADE/FDE in meters) on
   val, test, and 2010 eval splits as a sanity floor for the LSTM.

Outputs (written to --output-dir, default /Volumes/APFS/Scratch/ais-lstm-v1):
- train.npz, val.npz, test.npz, eval_2010_sar.npz
- scaler.json
- manifest.json
- README.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DEFAULT_AIS_2020 = Path("/Volumes/APFS/Scratch/oceantrace-publish/datasets/AIS/northern-gulf-2020-07-01-clean.csv")
DEFAULT_AIS_2010 = Path("/Volumes/APFS/Scratch/oceantrace-publish/datasets/AIS/scene-matched/scene-day-positions.csv")
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/ais-lstm-v1")

FEATURE_NAMES = [
    "x_km",
    "y_km",
    "vx_km_min",
    "vy_km_min",
    "speed_knots",
    "turn_rate_rad_min",
]
TARGET_NAMES = ["future_x_km", "future_y_km"]

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320
KNOTS_PER_KM_MIN = 60.0 / 1.852
KNOTS_PER_M_SEC = 1.9438444924406


def haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def wrap_angle_rad(dtheta: np.ndarray) -> np.ndarray:
    return (dtheta + np.pi) % (2.0 * np.pi) - np.pi


def resample_and_extract_windows(
    ts: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    mmsi: int,
    step_sec: int,
    t_in: int,
    t_out: int,
    stride_steps: int,
    max_kinematic_knots: float,
    extra_meta: Tuple[str, float] | None = None,
) -> Dict[str, List]:
    """Resample one clean continuous segment to a uniform grid and slice sliding windows."""
    # Align grid to the ceiling step_sec from start up to floor step_sec at end
    t_start = math.ceil(ts[0] / step_sec) * step_sec
    t_end = math.floor(ts[-1] / step_sec) * step_sec
    total_steps = t_in + t_out
    if t_end <= t_start:
        return {}

    grid_t = np.arange(t_start, t_end + 1, step_sec, dtype=np.float64)
    if len(grid_t) < total_steps + 1:
        # Need +1 step so finite-difference velocity at step 0 is well-defined
        return {}

    grid_lat = np.interp(grid_t, ts, lat)
    grid_lon = np.interp(grid_t, ts, lon)

    # Local velocity at each grid point using backward finite difference
    # Use mean segment latitude for smooth velocity scale, then exact anchor for window positions
    cos_lat = np.cos(np.radians(0.5 * (grid_lat[:-1] + grid_lat[1:])))
    dx_km = (grid_lon[1:] - grid_lon[:-1]) * KM_PER_DEG_LON_EQ * cos_lat
    dy_km = (grid_lat[1:] - grid_lat[:-1]) * KM_PER_DEG_LAT
    dt_min = step_sec / 60.0
    vx = dx_km / dt_min
    vy = dy_km / dt_min
    speed_kt = np.hypot(vx, vy) * KNOTS_PER_KM_MIN

    # Guard against any interpolation artifact exceeding physical speed bound
    if np.any(speed_kt > max_kinematic_knots):
        return {}

    course = np.arctan2(vy, vx)
    turn_rate = np.zeros_like(course)
    turn_rate[1:] = wrap_angle_rad(np.diff(course)) / dt_min
    # Zero out noisy turn rates when vessel is nearly stopped (< 0.5 kt)
    turn_rate = np.where(speed_kt < 0.5, 0.0, turn_rate)

    # Shift arrays to align with velocity-defined indices [1 .. len(grid_t)-1]
    t_aligned = grid_t[1:]
    lat_aligned = grid_lat[1:]
    lon_aligned = grid_lon[1:]
    n = len(t_aligned)
    if n < total_steps:
        return {}

    out = defaultdict(list)
    for i in range(0, n - total_steps + 1, stride_steps):
        anchor_idx = i + t_in - 1
        anchor_lat = lat_aligned[anchor_idx]
        anchor_lon = lon_aligned[anchor_idx]
        anchor_cos = math.cos(math.radians(anchor_lat))

        win_lat = lat_aligned[i : i + total_steps]
        win_lon = lon_aligned[i : i + total_steps]
        rel_x = (win_lon - anchor_lon) * KM_PER_DEG_LON_EQ * anchor_cos
        rel_y = (win_lat - anchor_lat) * KM_PER_DEG_LAT

        # Filter out windows where vessel stopped moving during the window itself
        hist_disp_km = float(np.hypot(rel_x[0], rel_y[0]))
        fut_disp_km = float(np.hypot(rel_x[-1], rel_y[-1]))
        if hist_disp_km < 0.15 and fut_disp_km < 0.15:
            continue

        x_seq = np.stack(
            [
                rel_x[:t_in],
                rel_y[:t_in],
                vx[i : i + t_in],
                vy[i : i + t_in],
                speed_kt[i : i + t_in],
                turn_rate[i : i + t_in],
            ],
            axis=-1,
        ).astype(np.float32)

        y_seq = np.stack([rel_x[t_in:], rel_y[t_in:]], axis=-1).astype(np.float32)

        out["X"].append(x_seq)
        out["Y"].append(y_seq)
        out["mmsi"].append(mmsi)
        out["anchor_latlon"].append((float(anchor_lat), float(anchor_lon)))
        out["anchor_time"].append(int(t_aligned[anchor_idx]))
        if extra_meta is not None:
            scene_id, scene_start_ts = extra_meta
            out["scene_id"].append(scene_id)
            out["seconds_from_scene_start"].append(float(t_aligned[anchor_idx] - scene_start_ts))

    return out


def extract_clean_segments_for_vessel(
    pts: List[Tuple[float, float, float, float]],
    max_gap_sec: float,
    max_speed_knots: float,
    min_dur_min: float,
    min_diag_m: float,
    min_med_sog_knots: float,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, int]]:
    """Deduplicate conflicting timestamps, split on gaps/jumps, and filter moving segments."""
    stats = {"conflicting_ts_dropped": 0, "gaps_split": 0, "jumps_split": 0, "raw_segs": 0, "moving_segs": 0}
    by_t: Dict[float, List[Tuple[float, float, float, float]]] = defaultdict(list)
    for p in pts:
        by_t[p[0]].append(p)

    clean_pts = []
    for t in sorted(by_t.keys()):
        group = by_t[t]
        if len(group) == 1:
            clean_pts.append(group[0])
        else:
            coords = {(round(x[1], 5), round(x[2], 5)) for x in group}
            if len(coords) == 1:
                clean_pts.append(group[0])
            else:
                stats["conflicting_ts_dropped"] += len(group)

    if len(clean_pts) < 10:
        return [], stats

    arr = np.array(clean_pts, dtype=np.float64)
    ts, lat, lon, sog = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    dt = np.diff(ts)
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    spd = np.where(dt > 0, (dist / np.where(dt > 0, dt, 1.0)) * KNOTS_PER_M_SEC, 0.0)

    gap_mask = dt > max_gap_sec
    jump_mask = spd > max_speed_knots
    stats["gaps_split"] += int(np.sum(gap_mask))
    stats["jumps_split"] += int(np.sum(jump_mask))

    breaks = np.where(gap_mask | jump_mask)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(arr)]))

    segments = []
    for s, e in zip(starts, ends):
        if e - s < 10:
            continue
        stats["raw_segs"] += 1
        dur_min = (ts[e - 1] - ts[s]) / 60.0
        if dur_min < min_dur_min:
            continue
        diag_m = float(haversine_m(lat[s:e].min(), lon[s:e].min(), lat[s:e].max(), lon[s:e].max()))
        if diag_m < min_diag_m:
            continue
        med_sog = float(np.nanmedian(sog[s:e]))
        if math.isnan(med_sog) or med_sog < min_med_sog_knots:
            continue
        stats["moving_segs"] += 1
        segments.append((ts[s:e], lat[s:e], lon[s:e]))

    return segments, stats


def eval_constant_velocity_baseline(X: np.ndarray, Y: np.ndarray, step_sec: int) -> Dict[str, float]:
    """Evaluate zero-parameter Constant-Velocity dead-reckoning baseline (ADE & FDE in meters)."""
    if len(X) == 0:
        return {"ade_m": float("nan"), "fde_m": float("nan")}
    # Last observed velocity (vx, vy) in km/min at t = T_in - 1
    vx_last = X[:, -1, 2:3]  # [N, 1]
    vy_last = X[:, -1, 3:4]  # [N, 1]
    t_out = Y.shape[1]
    dt_min = step_sec / 60.0
    steps = (np.arange(1, t_out + 1, dtype=np.float32) * dt_min)[None, :]  # [1, T_out]
    pred_x = vx_last * steps
    pred_y = vy_last * steps
    pred = np.stack([pred_x, pred_y], axis=-1)
    err_m = np.hypot(pred[:, :, 0] - Y[:, :, 0], pred[:, :, 1] - Y[:, :, 1]) * 1000.0
    return {
        "ade_m": round(float(np.mean(err_m)), 2),
        "fde_m": round(float(np.mean(err_m[:, -1])), 2),
        "median_fde_m": round(float(np.median(err_m[:, -1])), 2),
    }


def save_split_npz(path: Path, data: Dict[str, List], is_2010: bool = False) -> Dict[str, object]:
    if not data or len(data["X"]) == 0:
        raise RuntimeError(f"Split {path.name} has 0 windows!")
    X = np.stack(data["X"], axis=0).astype(np.float32)
    Y = np.stack(data["Y"], axis=0).astype(np.float32)
    mmsi = np.array(data["mmsi"], dtype=np.int64)
    anchor_latlon = np.array(data["anchor_latlon"], dtype=np.float32)
    anchor_time = np.array(data["anchor_time"], dtype=np.int64)

    assert np.all(np.isfinite(X)), f"Non-finite values in X for {path.name}"
    assert np.all(np.isfinite(Y)), f"Non-finite values in Y for {path.name}"

    arrays = {
        "X": X,
        "Y": Y,
        "mmsi": mmsi,
        "anchor_latlon": anchor_latlon,
        "anchor_time": anchor_time,
    }
    extra_summary = {}
    if is_2010:
        scene_id = np.array(data["scene_id"], dtype="<U32")
        sec_from_start = np.array(data["seconds_from_scene_start"], dtype=np.float32)
        in_sar_window = np.abs(sec_from_start) <= 3600.0
        arrays["scene_id"] = scene_id
        arrays["seconds_from_scene_start"] = sec_from_start
        arrays["in_sar_window"] = in_sar_window
        extra_summary["unique_scenes"] = int(len(np.unique(scene_id)))
        extra_summary["windows_in_sar_60m_window"] = int(np.sum(in_sar_window))

    np.savez_compressed(path, **arrays)
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "windows": int(len(X)),
        "unique_vessels": int(len(np.unique(mmsi))),
        "X_shape": list(X.shape),
        "Y_shape": list(Y.shape),
        **extra_summary,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    min_dur_min = (args.t_in + args.t_out + 1) * (args.step_sec / 60.0)
    print(f"[1/4] Reading 2020 AIS CSV: {args.ais_2020}")
    tracks_2020: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
    rows_2020 = 0
    with open(args.ais_2020, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_2020 += 1
            mmsi = int(row["MMSI"])
            ts = datetime.fromisoformat(row["BaseDateTime"]).timestamp()
            lat = float(row["LAT"])
            lon = float(row["LON"])
            sog = float(row["SOG"]) if row["SOG"] != "" else math.nan
            tracks_2020[mmsi].append((ts, lat, lon, sog))
    print(f"      Loaded {rows_2020:,} rows across {len(tracks_2020):,} vessels.")

    print("[2/4] Cleaning, segmenting, and filtering moving 2020 tracks...")
    vessel_segments: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    agg_stats_2020 = defaultdict(int)
    for mmsi, pts in tracks_2020.items():
        segs, st = extract_clean_segments_for_vessel(
            pts,
            max_gap_sec=args.max_gap_sec,
            max_speed_knots=args.max_speed_knots,
            min_dur_min=min_dur_min,
            min_diag_m=args.min_diag_m,
            min_med_sog_knots=args.min_median_sog,
        )
        for k, v in st.items():
            agg_stats_2020[k] += v
        if segs:
            vessel_segments[mmsi] = segs

    # Deterministic vessel-disjoint 70 / 15 / 15 split
    moving_mmsis = sorted(vessel_segments.keys())
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(moving_mmsis))
    shuffled_mmsis = [moving_mmsis[i] for i in perm]

    n_total = len(shuffled_mmsis)
    n_train = int(round(0.70 * n_total))
    n_val = int(round(0.15 * n_total))
    split_mmsis = {
        "train": set(shuffled_mmsis[:n_train]),
        "val": set(shuffled_mmsis[n_train : n_train + n_val]),
        "test": set(shuffled_mmsis[n_train + n_val :]),
    }
    assert len(split_mmsis["train"] & split_mmsis["val"]) == 0
    assert len(split_mmsis["train"] & split_mmsis["test"]) == 0
    assert len(split_mmsis["val"] & split_mmsis["test"]) == 0

    split_data: Dict[str, Dict[str, List]] = {k: defaultdict(list) for k in ("train", "val", "test")}
    for split_name, mmsi_set in split_mmsis.items():
        for mmsi in sorted(mmsi_set):
            for ts, lat, lon in vessel_segments[mmsi]:
                win = resample_and_extract_windows(
                    ts,
                    lat,
                    lon,
                    mmsi=mmsi,
                    step_sec=args.step_sec,
                    t_in=args.t_in,
                    t_out=args.t_out,
                    stride_steps=args.stride_steps,
                    max_kinematic_knots=args.max_speed_knots,
                )
                for k, v in win.items():
                    split_data[split_name][k].extend(v)

    # Optionally load extra multi-day / multi-region NOAA AIS CSVs into train ONLY,
    # strictly excluding every held-out val/test MMSI so val/test stay 100% unseen & apples-to-apples!
    extra_sources_summary = []
    if args.extra_ais_dir is not None:
        extra_dir = Path(args.extra_ais_dir)
        held_out_mmsis = split_mmsis["val"] | split_mmsis["test"]
        extra_csvs = sorted(extra_dir.glob("*.csv"))
        print(f"[2b/4] Adding {len(extra_csvs)} extra AIS CSVs from {extra_dir} to train (excluding {len(held_out_mmsis)} held-out val/test vessels)...")
        for csv_path in extra_csvs:
            extra_tracks: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
            extra_rows = 0
            skipped_held_out_rows = 0
            skipped_held_out_mmsis = set()
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    extra_rows += 1
                    mmsi = int(row["MMSI"])
                    if mmsi in held_out_mmsis:
                        skipped_held_out_rows += 1
                        skipped_held_out_mmsis.add(mmsi)
                        continue
                    dt_obj = datetime.fromisoformat(row["BaseDateTime"])
                    ts = (dt_obj if dt_obj.tzinfo is not None else dt_obj.replace(tzinfo=timezone.utc)).timestamp()
                    lat = float(row["LAT"])
                    lon = float(row["LON"])
                    sog = float(row["SOG"]) if row["SOG"] != "" else math.nan
                    extra_tracks[mmsi].append((ts, lat, lon, sog))

            added_windows = 0
            added_vessels = set()
            for mmsi in sorted(extra_tracks.keys()):
                segs, _ = extract_clean_segments_for_vessel(
                    extra_tracks[mmsi],
                    max_gap_sec=args.max_gap_sec,
                    max_speed_knots=args.max_speed_knots,
                    min_dur_min=min_dur_min,
                    min_diag_m=args.min_diag_m,
                    min_med_sog_knots=args.min_median_sog,
                )
                for ts, lat, lon in segs:
                    win = resample_and_extract_windows(
                        ts,
                        lat,
                        lon,
                        mmsi=mmsi,
                        step_sec=args.step_sec,
                        t_in=args.t_in,
                        t_out=args.t_out,
                        stride_steps=args.stride_steps,
                        max_kinematic_knots=args.max_speed_knots,
                    )
                    if win:
                        for k, v in win.items():
                            split_data["train"][k].extend(v)
                        added_windows += len(win["X"])
                        added_vessels.add(mmsi)

            print(
                f"      + {csv_path.name}: {added_windows:,} train windows from {len(added_vessels):,} vessels "
                f"(excluded {len(skipped_held_out_mmsis)} held-out val/test vessels / {skipped_held_out_rows:,} rows)"
            )
            extra_sources_summary.append(
                {
                    "file": csv_path.name,
                    "raw_rows": extra_rows,
                    "added_train_windows": added_windows,
                    "added_train_vessels": len(added_vessels),
                    "excluded_held_out_vessels": len(skipped_held_out_mmsis),
                }
            )

    # Verify zero MMSI overlap in actual generated windows
    train_v = set(split_data["train"]["mmsi"])
    val_v = set(split_data["val"]["mmsi"])
    test_v = set(split_data["test"]["mmsi"])
    assert len(train_v & val_v) == 0, "MMSI leakage between train and val!"
    assert len(train_v & test_v) == 0, "MMSI leakage between train and test!"
    assert len(val_v & test_v) == 0, "MMSI leakage between val and test!"

    print("[3/4] Saving 2020 train/val/test .npz splits and fitting train-only scaler...")
    split_summaries = {}
    baselines = {}
    for split_name in ("train", "val", "test"):
        p = out_dir / f"{split_name}.npz"
        split_summaries[split_name] = save_split_npz(p, split_data[split_name], is_2010=False)
        X_arr = np.stack(split_data[split_name]["X"], axis=0)
        Y_arr = np.stack(split_data[split_name]["Y"], axis=0)
        baselines[split_name] = eval_constant_velocity_baseline(X_arr, Y_arr, args.step_sec)
        if split_name == "train":
            # Fit scaler on train split ONLY
            flat_X = X_arr.reshape(-1, X_arr.shape[-1]).astype(np.float64)
            mean = flat_X.mean(axis=0)
            std = flat_X.std(axis=0)
            std = np.where(std < 1e-6, 1.0, std)
            scaler = {
                "feature_names": FEATURE_NAMES,
                "target_names": TARGET_NAMES,
                "fitted_on": "train_only",
                "train_windows": int(len(X_arr)),
                "mean": [round(float(x), 6) for x in mean],
                "std": [round(float(x), 6) for x in std],
            }
            (out_dir / "scaler.json").write_text(json.dumps(scaler, indent=2) + "\n")

    print(f"[4/4] Building 2010 SAR-matched zero-shot eval set: {args.ais_2010}")
    tracks_2010: Dict[Tuple[str, int], List[Tuple[float, float, float, float]]] = defaultdict(list)
    scene_start_map: Dict[str, float] = {}
    rows_2010 = 0
    with open(args.ais_2010, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_2010 += 1
            sc = row["scene_id"]
            mmsi = int(row["MMSI"])
            ts = datetime.fromisoformat(row["BaseDateTime"]).timestamp()
            sec_from = float(row["seconds_from_scene_start"])
            if sc not in scene_start_map:
                scene_start_map[sc] = ts - sec_from
            lat = float(row["LAT"])
            lon = float(row["LON"])
            sog = float(row["SOG"]) if row["SOG"] != "" else math.nan
            tracks_2010[(sc, mmsi)].append((ts, lat, lon, sog))

    raw_2010_windows: Dict[str, List] = defaultdict(list)
    agg_stats_2010 = defaultdict(int)
    for (sc, mmsi), pts in sorted(tracks_2010.items()):
        segs, st = extract_clean_segments_for_vessel(
            pts,
            max_gap_sec=args.max_gap_sec,
            max_speed_knots=args.max_speed_knots,
            min_dur_min=min_dur_min,
            min_diag_m=args.min_diag_m,
            min_med_sog_knots=args.min_median_sog,
        )
        for k, v in st.items():
            agg_stats_2010[k] += v
        for ts, lat, lon in segs:
            win = resample_and_extract_windows(
                ts,
                lat,
                lon,
                mmsi=mmsi,
                step_sec=args.step_sec,
                t_in=args.t_in,
                t_out=args.t_out,
                stride_steps=args.stride_steps,
                max_kinematic_knots=args.max_speed_knots,
                extra_meta=(sc, scene_start_map[sc]),
            )
            for k, v in win.items():
                raw_2010_windows[k].extend(v)

    # Deduplicate overlapping PALSAR scenes that capture the same (mmsi, anchor_time)
    best_idx_by_key: Dict[Tuple[int, int], int] = {}
    for idx in range(len(raw_2010_windows["X"])):
        key = (raw_2010_windows["mmsi"][idx], raw_2010_windows["anchor_time"][idx])
        abs_dt = abs(raw_2010_windows["seconds_from_scene_start"][idx])
        if key not in best_idx_by_key:
            best_idx_by_key[key] = idx
        else:
            prev_dt = abs(raw_2010_windows["seconds_from_scene_start"][best_idx_by_key[key]])
            if abs_dt < prev_dt:
                best_idx_by_key[key] = idx

    keep_indices = sorted(best_idx_by_key.values())
    dedup_2010: Dict[str, List] = {k: [v[i] for i in keep_indices] for k, v in raw_2010_windows.items()}
    eval_2010_path = out_dir / "eval_2010_sar.npz"
    split_summaries["eval_2010_sar"] = save_split_npz(eval_2010_path, dedup_2010, is_2010=True)
    X10 = np.stack(dedup_2010["X"], axis=0)
    Y10 = np.stack(dedup_2010["Y"], axis=0)
    baselines["eval_2010_sar"] = eval_constant_velocity_baseline(X10, Y10, args.step_sec)

    # Check if any 2010 MMSI also appears in 2020 train/val/test
    v2010 = set(dedup_2010["mmsi"])
    overlap_2010_2020_train = len(v2010 & train_v)

    # Checksums
    checksums = {}
    for fname in ("train.npz", "val.npz", "test.npz", "eval_2010_sar.npz", "scaler.json"):
        checksums[fname] = sha256_file(out_dir / fname)

    manifest = {
        "dataset_name": args.dataset_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "config": {
            "step_sec": args.step_sec,
            "t_in": args.t_in,
            "t_out": args.t_out,
            "stride_steps": args.stride_steps,
            "max_gap_sec": args.max_gap_sec,
            "max_speed_knots": args.max_speed_knots,
            "min_diag_m": args.min_diag_m,
            "min_median_sog_knots": args.min_median_sog,
            "feature_names": FEATURE_NAMES,
            "target_names": TARGET_NAMES,
        },
        "sources": {
            "ais_2020": str(args.ais_2020),
            "ais_2020_rows": rows_2020,
            "extra_ais_dir": str(args.extra_ais_dir) if args.extra_ais_dir else None,
            "extra_ais_files": extra_sources_summary,
            "ais_2010": str(args.ais_2010),
            "ais_2010_rows": rows_2010,
        },
        "cleaning_stats": {
            "ais_2020": dict(agg_stats_2020),
            "ais_2010": dict(agg_stats_2010),
            "ais_2010_dedup_dropped_windows": len(raw_2010_windows["X"]) - len(keep_indices),
        },
        "leakage_checks": {
            "train_val_shared_mmsi": 0,
            "train_test_shared_mmsi": 0,
            "val_test_shared_mmsi": 0,
            "eval_2010_shared_mmsi_with_2020_train": overlap_2010_2020_train,
            "scaler_fitted_on": "train_only",
        },
        "splits": split_summaries,
        "constant_velocity_baseline": baselines,
        "sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    readme = f"""# OceanTrace AIS LSTM Dataset (`{args.dataset_name}`)

Vessel-disjoint, translation-invariant AIS trajectory dataset built from NOAA Marine Cadastre tracks with a matching 2010 Deepwater Horizon SAR-matched zero-shot evaluation split.

## Task Contract
- **Cadence:** `{args.step_sec}s` (`1 min`) uniform resampled grid
- **Input (`X`):** `{args.t_in}` minutes of history × `{len(FEATURE_NAMES)}` kinematic features: `{", ".join(FEATURE_NAMES)}` (stored in physical `float32` units; standardize using `scaler.json`, fitted on `train` only)
- **Target (`Y`):** `{args.t_out}` minutes of future relative displacement `(future_x_km, future_y_km)` anchored at `(0, 0)` on the last observed history point (`anchor_latlon`)
- **Split Hygiene:** Strictly vessel-disjoint by MMSI (`0` shared MMSI across train/val/test). Held-out `val` and `test` vessels are excluded from all extra training days so evaluations remain 100% unseen and apples-to-apples across versions.

## Splits & Constant-Velocity Baseline
| Split | Windows | Unique Vessels | File Size | CV Baseline ADE (m) | CV Baseline FDE @ +15m (m) |
|---|---:|---:|---:|---:|---:|
| `train.npz` | {split_summaries['train']['windows']:,} | {split_summaries['train']['unique_vessels']:,} | {split_summaries['train']['size_mb']} MB | {baselines['train']['ade_m']} | {baselines['train']['fde_m']} |
| `val.npz` | {split_summaries['val']['windows']:,} | {split_summaries['val']['unique_vessels']:,} | {split_summaries['val']['size_mb']} MB | {baselines['val']['ade_m']} | {baselines['val']['fde_m']} |
| `test.npz` | {split_summaries['test']['windows']:,} | {split_summaries['test']['unique_vessels']:,} | {split_summaries['test']['size_mb']} MB | {baselines['test']['ade_m']} | {baselines['test']['fde_m']} |
| `eval_2010_sar.npz` | {split_summaries['eval_2010_sar']['windows']:,} | {split_summaries['eval_2010_sar']['unique_vessels']:,} | {split_summaries['eval_2010_sar']['size_mb']} MB | {baselines['eval_2010_sar']['ade_m']} | {baselines['eval_2010_sar']['fde_m']} |
"""
    (out_dir / "README.md").write_text(readme)

    # Write DagsHub-queryable metadata.csv (1 row per .npz split)
    meta_rows = []
    for split_name in ("train", "val", "test", "eval_2010_sar"):
        info = split_summaries[split_name]
        base = baselines[split_name]
        meta_rows.append(
            {
                "path": info["file"],
                "split": split_name,
                "year": 2010 if split_name == "eval_2010_sar" else 2020,
                "windows": info["windows"],
                "unique_vessels": info["unique_vessels"],
                "size_mb": info["size_mb"],
                "cv_ade_m": base["ade_m"],
                "cv_fde_m": base["fde_m"],
                "sha256": checksums[info["file"]],
            }
        )
    meta_path = out_dir / "metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    print("\n=== BUILD COMPLETE ===")
    print(json.dumps(manifest["splits"], indent=2))
    print("Constant-Velocity baseline (meters):")
    print(json.dumps(baselines, indent=2))
    print(f"2010 vs 2020-train shared MMSI: {overlap_2010_2020_train}")
    print(f"Saved to: {out_dir}")


def register_dataset(args: argparse.Namespace) -> None:
    import os

    out_dir = Path(args.output_dir)
    manifest_path = out_dir / "manifest.json"
    meta_path = out_dir / "metadata.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run with --build first.")

    # Auto-generate metadata.csv from manifest.json if missing
    if not meta_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = []
        for split_name in ("train", "val", "test", "eval_2010_sar"):
            info = manifest["splits"][split_name]
            base = manifest["constant_velocity_baseline"][split_name]
            rows.append(
                {
                    "path": info["file"],
                    "split": split_name,
                    "year": 2010 if split_name == "eval_2010_sar" else 2020,
                    "windows": info["windows"],
                    "unique_vessels": info["unique_vessels"],
                    "size_mb": info["size_mb"],
                    "cv_ade_m": base["ade_m"],
                    "cv_fde_m": base["fde_m"],
                    "sha256": manifest["sha256"][info["file"]],
                }
            )
        with meta_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    try:
        import dagshub
        from dagshub.data_engine import datasources
    except ImportError as exc:
        raise SystemExit(
            "Missing `dagshub` package. Run with:\n"
            "  uv run --with dagshub --with pandas python3 "
            "models/setup/prepare_ais_lstm_dataset.py --register"
        ) from exc

    token = os.environ.get("DAGSHUB_USER_TOKEN", "").strip()
    if token:
        dagshub.auth.add_app_token(token)
        print("Authenticated with DAGSHUB_USER_TOKEN.")
    else:
        print("DAGSHUB_USER_TOKEN not set; falling back to DagsHub cached/OAuth login.")

    repo_name = args.dagshub_repo.split("/", 1)[1]
    bucket_uri = f"s3://{repo_name}/{args.dataset_name}"

    if not args.skip_upload:
        print(f"Uploading {out_dir} -> {bucket_uri} (DagsHub Repo Bucket)...")
        dagshub.upload_files(
            repo=args.dagshub_repo,
            local_path=str(out_dir),
            remote_path=args.dataset_name,
            bucket=True,
        )
    else:
        print("Skipping upload (--skip-upload); registering existing bucket contents.")

    print(f"Creating/fetching datasource {args.dataset_name!r} at {bucket_uri}...")
    ds = datasources.get_or_create(args.dagshub_repo, name=args.dataset_name, path=bucket_uri)
    ds.source.get_from_dagshub()
    print(f"Current datasource status: {ds.source.preprocessing_status}")

    if not args.skip_upload:
        print("Triggering datasource scan...")
        ds.scan_source()
        ds.wait_until_ready(max_wait_time=60, fail_on_timeout=False)
    else:
        print("Checking datasource readiness (max 20s, non-blocking)...")
        ds.wait_until_ready(max_wait_time=20, fail_on_timeout=False)

    print(f"Uploading queryable metadata from {meta_path}...")
    ds.upload_metadata_from_file(str(meta_path), path_column="path")

    print(f"Saving named dataset {args.dataset_name!r}...")
    ds = ds.save_dataset(args.dataset_name)

    pointer_out = Path(args.pointer_out)
    pointer_out.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_file(str(pointer_out))
    print(f"Saved DagsHub dataset pointer JSON to: {pointer_out}")

    if pointer_out.is_file():
        try:
            pointer = json.loads(pointer_out.read_text(encoding="utf-8"))
            if "link" in pointer:
                print(f"Dataset URL: {pointer['link']}")
        except json.JSONDecodeError:
            pass


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Build and/or register the leak-free vessel-disjoint AIS LSTM dataset.")
    p.add_argument("--build", action="store_true", help="Build the local staged dataset in --output-dir.")
    p.add_argument("--register", action="store_true", help="Upload to DagsHub Repo Bucket and register in Data Engine.")
    p.add_argument("--skip-upload", action="store_true", help="Skip bucket upload during --register.")
    p.add_argument("--ais-2020", type=Path, default=DEFAULT_AIS_2020)
    p.add_argument("--extra-ais-dir", type=Path, default=None, help="Optional folder of extra NOAA CSVs to add to train (excluding val/test MMSIs).")
    p.add_argument("--ais-2010", type=Path, default=DEFAULT_AIS_2010)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--dagshub-repo", default="rxchitrx/OceanTrace")
    p.add_argument("--dataset-name", default="ais-lstm-v1")
    p.add_argument("--pointer-out", type=Path, default=None)
    p.add_argument("--step-sec", type=int, default=60)
    p.add_argument("--t-in", type=int, default=30)
    p.add_argument("--t-out", type=int, default=15)
    p.add_argument("--stride-steps", type=int, default=5)
    p.add_argument("--max-gap-sec", type=float, default=300.0)
    p.add_argument("--max-speed-knots", type=float, default=50.0)
    p.add_argument("--min-diag-m", type=float, default=500.0)
    p.add_argument("--min-median-sog", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.pointer_out is None:
        args.pointer_out = root / "models" / "setup" / f"{args.dataset_name}.dagshub.dataset.json"
    if not args.build and not args.register:
        # Default to --build for backwards compatibility
        args.build = True
    return args


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.build:
        build_dataset(cli_args)
    if cli_args.register:
        register_dataset(cli_args)
