#!/usr/bin/env python3
"""Build and register the leak-free scene-disjoint SOS dataset on DagsHub.

Usage:
  1. Build local staged export (offline, stdlib only):
       python3 models/setup/build_and_register_scene_disjoint.py --build

  2. Upload to DagsHub Repo Bucket and register in DagsHub Data Engine:
       export DAGSHUB_USER_TOKEN="<your-dagshub-token>"
       uv run --with dagshub --with pandas python3 \\
           models/setup/build_and_register_scene_disjoint.py --register
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DAGSHUB_REPO = "rxchitrx/OceanTrace"
DEFAULT_DATASET_NAME = "sos-scene-disjoint-v1"
DEFAULT_OUTPUT_DIR = Path("/Volumes/APFS/Scratch/sos-scene-disjoint-v1")


def repo_root_default() -> Path:
    return Path(__file__).resolve().parents[2]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_dataset(
    split_csv: Path,
    images_zip_path: Path,
    masks_zip_path: Path,
    output_dir: Path,
    dataset_name: str,
    force: bool,
) -> None:
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")
    if not images_zip_path.is_file():
        raise FileNotFoundError(f"Images archive not found: {images_zip_path}")
    if not masks_zip_path.is_file():
        raise FileNotFoundError(f"Masks archive not found: {masks_zip_path}")

    with split_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No rows found in {split_csv}")

    # Validate zero scene leakage and unique (orig_split, id) keys before writing.
    scenes_by_split: dict[str, set[str]] = defaultdict(set)
    seen_keys: set[tuple[str, str]] = set()
    for row in rows:
        split = row["scene_disjoint_split"].strip()
        if split not in {"train", "val"}:
            raise ValueError(f"Unexpected scene_disjoint_split: {split!r}")
        key = (row["orig_split"].strip(), row["id"].strip())
        if key in seen_keys:
            raise ValueError(f"Duplicate (orig_split, id) key: {key}")
        seen_keys.add(key)
        scenes_by_split[split].add(row["scene"].strip())

    overlap = scenes_by_split["train"] & scenes_by_split["val"]
    if overlap:
        raise RuntimeError(f"Scene leakage detected! Shared scenes: {sorted(overlap)}")

    if output_dir.exists():
        if not force:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Pass --force to rebuild."
            )
        shutil.rmtree(output_dir)

    for split in ("train", "val"):
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "masks").mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict[str, object]] = []
    checksums: list[tuple[str, str]] = []
    total_bytes = 0
    split_counts: Counter[str] = Counter()
    sensor_counts: Counter[str] = Counter()
    sensor_split_counts: Counter[tuple[str, str]] = Counter()
    cross_mislabeled_count = 0

    with zipfile.ZipFile(images_zip_path, "r") as img_zf, zipfile.ZipFile(
        masks_zip_path, "r"
    ) as msk_zf:
        img_names = set(img_zf.namelist())
        msk_names = set(msk_zf.namelist())

        for row in rows:
            orig_id = row["id"].strip()
            orig_split = row["orig_split"].strip()
            split = row["scene_disjoint_split"].strip()
            sensor = row["sensor"].strip()
            labeled_sensor = row["labeled_sensor"].strip()
            cross_mislabeled = row["cross_sensor_mislabeled"].strip().lower() == "true"

            img_arc = f"images/{orig_split}/{orig_id}.png"
            msk_arc = f"masks/{orig_split}/{orig_id}.png"
            if img_arc not in img_names:
                raise KeyError(f"Missing image in archive: {img_arc}")
            if msk_arc not in msk_names:
                raise KeyError(f"Missing mask in archive: {msk_arc}")

            # Prefix with orig_split to avoid filename collisions across orig train/val.
            filename = f"{orig_split}_{orig_id}.png"
            img_rel = f"{split}/images/{filename}"
            msk_rel = f"{split}/masks/{filename}"

            img_bytes = img_zf.read(img_arc)
            msk_bytes = msk_zf.read(msk_arc)

            (output_dir / img_rel).write_bytes(img_bytes)
            (output_dir / msk_rel).write_bytes(msk_bytes)

            img_sha = sha256_bytes(img_bytes)
            msk_sha = sha256_bytes(msk_bytes)
            checksums.append((img_sha, img_rel))
            checksums.append((msk_sha, msk_rel))

            total_bytes += len(img_bytes) + len(msk_bytes)
            split_counts[split] += 1
            sensor_counts[sensor] += 1
            sensor_split_counts[(split, sensor)] += 1
            if cross_mislabeled:
                cross_mislabeled_count += 1

            metadata_rows.append(
                {
                    "path": img_rel,
                    "mask_path": msk_rel,
                    "split": split,
                    "sensor": sensor,
                    "labeled_sensor": labeled_sensor,
                    "cross_sensor_mislabeled": cross_mislabeled,
                    "orig_split": orig_split,
                    "orig_id": orig_id,
                    "scene": row["scene"].strip(),
                    "acq_utc": row["acq_utc"].strip(),
                    "center_lat": float(row["center_lat"]),
                    "center_lon": float(row["center_lon"]),
                    "oil_fraction": float(row["oil_fraction"]),
                    "image_sha256": img_sha,
                    "mask_sha256": msk_sha,
                }
            )

    # Sort metadata deterministically by path.
    metadata_rows.sort(key=lambda r: str(r["path"]))
    metadata_path = output_dir / "metadata.csv"
    fieldnames = [
        "path",
        "mask_path",
        "split",
        "sensor",
        "labeled_sensor",
        "cross_sensor_mislabeled",
        "orig_split",
        "orig_id",
        "scene",
        "acq_utc",
        "center_lat",
        "center_lon",
        "oil_fraction",
        "image_sha256",
        "mask_sha256",
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    checksums.append((sha256_bytes(metadata_path.read_bytes()), "metadata.csv"))
    checksums.sort(key=lambda item: item[1])
    sha_file = output_dir / "sha256sums.txt"
    sha_file.write_text(
        "".join(f"{digest}  {relpath}\n" for digest, relpath in checksums),
        encoding="utf-8",
    )

    readme_text = f"""# {dataset_name}

Leak-free, scene-disjoint SAR oil-slick segmentation dataset built from the pixel-locked SOS patch-to-scene mapping (`scene_matching/outputs/scene_disjoint_split.csv`).

## Summary
- **Total image–mask pairs:** {len(metadata_rows):,}
- **Train split:** {split_counts['train']:,} pairs across {len(scenes_by_split['train'])} unique scenes ({sensor_split_counts[('train', 'palsar')]:,} PALSAR, {sensor_split_counts[('train', 'sentinel')]:,} Sentinel-1)
- **Val split:** {split_counts['val']:,} pairs across {len(scenes_by_split['val'])} unique scenes ({sensor_split_counts[('val', 'palsar')]:,} PALSAR, {sensor_split_counts[('val', 'sentinel')]:,} Sentinel-1)
- **Shared scenes between train and val:** 0
- **True sensor counts:** {sensor_counts['palsar']:,} PALSAR (includes {cross_mislabeled_count:,} patches mislabeled as `sentinel_*` in Refined SOS), {sensor_counts['sentinel']:,} Sentinel-1
- **Uncompressed PNG payload:** {total_bytes / (1024 * 1024):.1f} MB

## Naming & Layout
Refined SOS reused patch IDs (e.g. `palsar_10`) across its original `train` and `val` folders for distinct patches. Every exported file is prefixed as `{{orig_split}}_{{orig_id}}.png` so all {len(metadata_rows):,} image–mask pairs have unique paths:

```
train/images/{{orig_split}}_{{orig_id}}.png
train/masks/{{orig_split}}_{{orig_id}}.png
val/images/{{orig_split}}_{{orig_id}}.png
val/masks/{{orig_split}}_{{orig_id}}.png
metadata.csv
sha256sums.txt
```

## Querying via DagsHub Data Engine
```python
from dagshub.data_engine import datasources

ds = datasources.get_dataset("{DEFAULT_DAGSHUB_REPO}", "{dataset_name}")
palsar_train = ds[(ds["split"] == "train") & (ds["sensor"] == "palsar")]
palsar_train.download_files("./data_palsar_train")
```
"""
    (output_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # Post-build filesystem verification.
    train_imgs = len(list((output_dir / "train" / "images").glob("*.png")))
    train_msks = len(list((output_dir / "train" / "masks").glob("*.png")))
    val_imgs = len(list((output_dir / "val" / "images").glob("*.png")))
    val_msks = len(list((output_dir / "val" / "masks").glob("*.png")))
    assert train_imgs == train_msks == split_counts["train"], "Train file count mismatch"
    assert val_imgs == val_msks == split_counts["val"], "Val file count mismatch"
    assert train_imgs + val_imgs == len(metadata_rows) == 3605, "Total pair count mismatch"

    print(f"Built {dataset_name} at: {output_dir}")
    print(
        f"  Train: {train_imgs:,} pairs ({len(scenes_by_split['train'])} scenes) | "
        f"Val: {val_imgs:,} pairs ({len(scenes_by_split['val'])} scenes) | "
        f"Shared scenes: 0"
    )
    print(
        f"  True sensors: PALSAR={sensor_counts['palsar']:,} "
        f"(incl. {cross_mislabeled_count:,} cross-sensor mislabeled), "
        f"Sentinel-1={sensor_counts['sentinel']:,}"
    )
    print(f"  Payload: {total_bytes / (1024 * 1024):.1f} MB ({train_imgs + val_imgs:,} pairs)")
    print(f"  sha256sums.txt digest: {sha256_bytes(sha_file.read_bytes())}")


def register_dataset(
    output_dir: Path,
    dagshub_repo: str,
    dataset_name: str,
    pointer_out: Path,
    skip_upload: bool,
) -> None:
    metadata_path = output_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Staged dataset not found at {output_dir} (missing metadata.csv). "
            "Run with --build first."
        )

    try:
        import dagshub
        from dagshub.data_engine import datasources
    except ImportError as exc:
        raise SystemExit(
            "Missing `dagshub` package. Run with:\n"
            "  uv run --with dagshub --with pandas python3 "
            "models/setup/build_and_register_scene_disjoint.py --register"
        ) from exc

    token = os.environ.get("DAGSHUB_USER_TOKEN", "").strip()
    if token:
        dagshub.auth.add_app_token(token)
        print("Authenticated with DAGSHUB_USER_TOKEN.")
    else:
        print("DAGSHUB_USER_TOKEN not set; falling back to DagsHub cached/OAuth login.")

    repo_name = dagshub_repo.split("/", 1)[1]
    bucket_uri = f"s3://{repo_name}/{dataset_name}"

    if not skip_upload:
        print(f"Uploading {output_dir} -> {bucket_uri} (DagsHub Repo Bucket)...")
        dagshub.upload_files(
            repo=dagshub_repo,
            local_path=str(output_dir),
            remote_path=dataset_name,
            bucket=True,
        )
    else:
        print("Skipping upload (--skip-upload); registering existing bucket contents.")

    print(f"Creating/fetching datasource {dataset_name!r} at {bucket_uri}...")
    ds = datasources.get_or_create(dagshub_repo, name=dataset_name, path=bucket_uri)

    print("Scanning datasource and waiting for indexing...")
    ds.scan_source()
    ds.wait_until_ready()

    print(f"Uploading queryable metadata from {metadata_path}...")
    ds.upload_metadata_from_file(str(metadata_path), path_column="path")

    print(f"Saving named dataset {dataset_name!r}...")
    ds.save_dataset(dataset_name)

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
    root = repo_root_default()
    parser = argparse.ArgumentParser(
        description="Build and register the leak-free scene-disjoint SOS dataset on DagsHub."
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build the staged dataset locally from SOS archives and scene_disjoint_split.csv.",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Upload the staged dataset to DagsHub Repo Bucket and register it in Data Engine.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output-dir if it already exists during --build.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="During --register, skip bucket upload and only scan/attach metadata/save dataset.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=root / "scene_matching" / "outputs" / "scene_disjoint_split.csv",
    )
    parser.add_argument(
        "--images-zip",
        type=Path,
        default=root / "datasets" / "SOS" / "archives" / "images.zip",
    )
    parser.add_argument(
        "--masks-zip",
        type=Path,
        default=root / "datasets" / "SOS" / "archives" / "masks.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--dagshub-repo", default=DEFAULT_DAGSHUB_REPO)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument(
        "--pointer-out",
        type=Path,
        default=root / "models" / "setup" / f"{DEFAULT_DATASET_NAME}.dagshub.dataset.json",
    )
    args = parser.parse_args()
    if not args.build and not args.register:
        parser.error("Specify at least one of --build or --register.")
    return args


def main() -> int:
    args = parse_args()
    if args.build:
        build_dataset(
            split_csv=args.split_csv,
            images_zip_path=args.images_zip,
            masks_zip_path=args.masks_zip,
            output_dir=args.output_dir,
            dataset_name=args.dataset_name,
            force=args.force,
        )
    if args.register:
        register_dataset(
            output_dir=args.output_dir,
            dagshub_repo=args.dagshub_repo,
            dataset_name=args.dataset_name,
            pointer_out=args.pointer_out,
            skip_upload=args.skip_upload,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
