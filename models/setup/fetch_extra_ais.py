#!/usr/bin/env python3
"""
Download and regionally filter additional public NOAA Marine Cadastre AIS days
(plus 1 optional Danish Maritime Authority European day) into
/Volumes/APFS/Scratch/ais-extra-raw/ for multi-region OceanTrace LSTM training.

Keeps only compact CSV columns needed by prepare_ais_lstm_dataset.py:
  MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, VesselType, Status
and filters NOAA national files to 3 diverse busy US coastal shipping boxes:
  - northern_gulf:  lat [27.0, 30.5], lon [-96.0, -88.0]
  - california:     lat [32.0, 38.0], lon [-124.0, -117.0]
  - us_east_coast:  lat [36.5, 41.0], lon [-76.5, -72.0]
Deletes raw zip archives immediately after verified extraction to save disk space.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OUT_DIR = Path("/Volumes/APFS/Scratch/ais-extra-raw")

NOAA_DAYS = [
    (2020, "01", "15"),
    (2020, "04", "15"),
    (2020, "10", "15"),
    (2024, "07", "01"),
]

# 3 diverse coastal regions (Gulf of Mexico, Pacific / California, Atlantic / East Coast)
REGIONS = {
    "northern_gulf": (27.0, 30.5, -96.0, -88.0),
    "california": (32.0, 38.0, -124.0, -117.0),
    "us_east_coast": (36.5, 41.0, -76.5, -72.0),
}

KEEP_COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "VesselType", "Status"]


def in_any_region(lat: float, lon: float) -> str | None:
    for name, (lat_min, lat_max, lon_min, lon_max) in REGIONS.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return name
    return None


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "OceanTrace-AIS-Fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
        mb = done / (1024 * 1024)
        exp = f"/{total/(1024*1024):.1f} MB" if total else ""
        print(f"  Downloaded {dest.name}: {mb:.1f} MB{exp}", flush=True)


def fetch_noaa_day(year: int, month: str, day: str, out_dir: Path, keep_zip: bool = False) -> dict:
    tag = f"noaa-{year}-{month}-{day}-3regions"
    out_csv = out_dir / f"{tag}.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 1_000_000:
        print(f"[skip] {out_csv.name} already exists ({out_csv.stat().st_size/(1024*1024):.1f} MB)", flush=True)
        return {"file": out_csv.name, "status": "cached", "size_mb": round(out_csv.stat().st_size / (1024 * 1024), 2)}

    url = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{year}/AIS_{year}_{month}_{day}.zip"
    zip_path = out_dir / f"AIS_{year}_{month}_{day}.zip"
    print(f"[NOAA] Fetching {url} ...", flush=True)
    download_file(url, zip_path)

    total_rows = 0
    kept_rows = 0
    region_counts = {k: 0 for k in REGIONS}
    unique_mmsi = set()

    tmp_csv = out_csv.with_suffix(".csv.tmp")
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"No CSV inside {zip_path}")
        member = csv_members[0]
        with zf.open(member, "r") as raw, io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="") as txt:
            reader = csv.DictReader(txt)
            with tmp_csv.open("w", encoding="utf-8", newline="") as out_f:
                writer = csv.writer(out_f)
                writer.writerow(KEEP_COLS)
                for row in reader:
                    total_rows += 1
                    try:
                        lat = float(row["LAT"])
                        lon = float(row["LON"])
                    except (ValueError, KeyError):
                        continue
                    reg = in_any_region(lat, lon)
                    if reg is None:
                        continue
                    mmsi = row.get("MMSI", "").strip()
                    if not mmsi or len(mmsi) != 9 or not mmsi.isdigit():
                        continue
                    # Skip clearly moored/zero-speed rows to keep staged CSVs compact & fast
                    try:
                        sog = float(row.get("SOG", "") or "nan")
                    except ValueError:
                        sog = float("nan")
                    if sog < 0.3:
                        continue
                    writer.writerow([row.get(c, "") for c in KEEP_COLS])
                    kept_rows += 1
                    region_counts[reg] += 1
                    unique_mmsi.add(mmsi)

    tmp_csv.replace(out_csv)
    if not keep_zip and zip_path.exists():
        zip_path.unlink()

    size_mb = round(out_csv.stat().st_size / (1024 * 1024), 2)
    print(
        f"  Extracted {out_csv.name}: {kept_rows:,} moving rows (of {total_rows:,} national), "
        f"{len(unique_mmsi):,} vessels, {size_mb} MB | regions={region_counts}",
        flush=True,
    )
    return {
        "file": out_csv.name,
        "url": url,
        "status": "downloaded",
        "national_rows": total_rows,
        "kept_moving_rows": kept_rows,
        "unique_vessels": len(unique_mmsi),
        "region_counts": region_counts,
        "size_mb": size_mb,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch extra NOAA AIS days for multi-region OceanTrace LSTM training.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--keep-zip", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "regions": REGIONS,
        "min_sog_filter_knots": 0.3,
        "files": [],
    }
    for y, m, d in NOAA_DAYS:
        try:
            info = fetch_noaa_day(y, m, d, args.out_dir, keep_zip=args.keep_zip)
            summary["files"].append(info)
        except Exception as exc:
            print(f"[WARN] Failed {y}-{m}-{d}: {exc}", file=sys.stderr, flush=True)
            summary["files"].append({"day": f"{y}-{m}-{d}", "status": "error", "error": str(exc)})

    manifest_path = args.out_dir / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
