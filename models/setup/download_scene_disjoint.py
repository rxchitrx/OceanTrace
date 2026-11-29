"""Download and SHA-256 verify sos-scene-disjoint-v1 from DagsHub Repo Bucket into models/scene-disjoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'scene-disjoint'
REPO = 'rxchitrx/OceanTrace'
BUCKET_NAME = 'OceanTrace'
REMOTE_PREFIX = 'sos-scene-disjoint-v1/'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(out_dir: Path) -> None:
    sums_path = out_dir / 'sha256sums.txt'
    if not sums_path.is_file():
        raise SystemExit(f'Missing {sums_path}')
    lines = [line.strip() for line in sums_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    for digest, relpath in (line.split('  ', 1) for line in lines):
        target = out_dir / relpath
        if not target.is_file():
            raise SystemExit(f'Missing file: {target}')
        if sha256_file(target) != digest:
            raise SystemExit(f'SHA-256 mismatch for {relpath}')
    train_count = len(list((out_dir / 'train' / 'images').glob('*.png')))
    val_count = len(list((out_dir / 'val' / 'images').glob('*.png')))
    if (train_count, val_count) != (2877, 728):
        raise SystemExit(f'Expected (2877, 728) pairs, found ({train_count}, {val_count})')
    print(f'Verified {len(lines)} files ({train_count} train / {val_count} val pairs) in {out_dir}', flush=True)


def download_bucket_prefix(out_dir: Path, workers: int = 8) -> None:
    import dagshub

    token = os.environ.get('DAGSHUB_USER_TOKEN') or os.environ.get('MLFLOW_TRACKING_PASSWORD', '')
    if token.strip():
        dagshub.auth.add_app_token(token.strip())

    s3 = dagshub.get_repo_bucket_client(REPO)
    paginator = s3.get_paginator('list_objects_v2')
    keys = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=REMOTE_PREFIX):
        for obj in page.get('Contents', []):
            key = obj['Key']
            if not key.endswith('/'):
                keys.append((key, obj['Size']))

    if not keys:
        raise SystemExit(f'No objects found under s3://{BUCKET_NAME}/{REMOTE_PREFIX}')

    print(f'Found {len(keys)} objects ({sum(s for _, s in keys) / (1024 * 1024):.1f} MB). Downloading...', flush=True)

    def fetch(item):
        key, size = item
        rel = key.removeprefix(REMOTE_PREFIX)
        dest = out_dir / rel
        if dest.is_file() and dest.stat().st_size == size:
            return rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + '.tmp')
        s3.download_file(BUCKET_NAME, key, str(tmp))
        tmp.replace(dest)
        return rel

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, item) for item in keys]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 500 == 0 or done == len(keys):
                print(f'Downloaded {done}/{len(keys)} files', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()

    if not args.verify_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        download_bucket_prefix(args.out_dir, workers=args.workers)

    verify(args.out_dir)


if __name__ == '__main__':
    main()
