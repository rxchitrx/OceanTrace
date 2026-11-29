"""Train the Shaban-style two-stage CNN gate + U-Net on all positive oil crops (dropping the 40-60% filter)."""

import sys
from baseline_runner import run_cli


def main():
    if '--min-oil' not in sys.argv:
        sys.argv.extend(['--min-oil', '0.01'])
    if '--run-name' not in sys.argv:
        if '--dataset' in sys.argv:
            ds_val = sys.argv[sys.argv.index('--dataset') + 1]
        else:
            ds_arg = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--dataset=')), 'original-palsar')
            ds_val = ds_arg
        run_name = 'run-shaban-full' if ds_val == 'original-palsar' else f'run-shaban-full-{ds_val}'
        sys.argv.extend(['--run-name', run_name])
    run_cli('shaban', __doc__)


if __name__ == '__main__':
    main()