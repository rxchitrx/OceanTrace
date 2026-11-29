"""Download and SHA-256 verify sos-scene-disjoint-v1 from DagsHub Repo Bucket into models/scene-disjoint."""

import argparse
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'scene-disjoint'
REPO = 'rxchitrx/OceanTrace'
REMOTE_PREFIX = 'sos-scene-disjoint-v1'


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
    print(f'Verified {len(lines)} files ({train_count} train / {val_count} val pairs) in {out_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()

    if not args.verify_only:
        import dagshub

        token = os.environ.get('DAGSHUB_USER_TOKEN') or os.environ.get('MLFLOW_TRACKING_PASSWORD', '')
        if token.strip():
            dagshub.auth.add_app_token(token.strip())
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {REMOTE_PREFIX} from DagsHub bucket into {args.out_dir}...')
        dagshub.download_files(
            repo=REPO,
            remote_path=REMOTE_PREFIX,
            local_path=str(args.out_dir),
            bucket=True,
        )
        # Flatten if dagshub creates an inner sos-scene-disjoint-v1/ folder
        nested = args.out_dir / REMOTE_PREFIX
        if nested.is_dir() and not (args.out_dir / 'sha256sums.txt').is_file():
            for item in nested.iterdir():
                item.replace(args.out_dir / item.name)
            nested.rmdir()

    verify(args.out_dir)


if __name__ == '__main__':
    main()