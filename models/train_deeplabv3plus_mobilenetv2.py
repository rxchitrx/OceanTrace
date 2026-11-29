"""Train DeepLabv3+ with MobileNetV2 on Original SOS PALSAR or Scene-Disjoint SOS."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream'))
from data import ImageFolder, default_loader
from dice_bce_loss import dice_bce_loss


class SceneDisjointFolder(ImageFolder):
    def __getitem__(self, index):
        sample = self.ids[index]
        img = cv2.imread(os.path.join(self.root, 'images', f'{sample}.png'))
        mask = cv2.imread(os.path.join(self.root, 'masks', f'{sample}.png'), cv2.IMREAD_GRAYSCALE)
        img, mask = default_loader(img, mask)
        return torch.Tensor(img), torch.Tensor(mask)


def pairs(data_dir: Path, dataset_key: str, split: str):
    if dataset_key == 'original-palsar':
        directory = data_dir / split
        images = {p.name.removesuffix('_sat.jpg') for p in directory.glob('*_sat.jpg')}
        masks = {p.name.removesuffix('_mask.png') for p in directory.glob('*_mask.png')}
        return sorted(images & masks, key=int)
    images = {p.stem for p in (data_dir / split / 'images').glob('*.png')}
    masks = {p.stem for p in (data_dir / split / 'masks').glob('*.png')}
    return sorted(images & masks)


def save(state, path):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)


def evaluate(model, device, ids, data_dir: Path, dataset_key: str, val_split: str):
    """Average the author's eight flips/rotations, then aggregate pixel counts."""
    model.eval()
    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for i, sample in enumerate(ids, 1):
            if dataset_key == 'original-palsar':
                img = cv2.imread(str(data_dir / val_split / f'{sample}_sat.jpg'))
                target = cv2.imread(str(data_dir / val_split / f'{sample}_mask.png'), cv2.IMREAD_GRAYSCALE) >= 128
            else:
                img = cv2.imread(str(data_dir / val_split / 'images' / f'{sample}.png'))
                target = cv2.imread(str(data_dir / val_split / 'masks' / f'{sample}.png'), cv2.IMREAD_GRAYSCALE) >= 128
            x = torch.from_numpy(img.transpose(2, 0, 1).copy()).to(device, torch.float32)
            x = x / 255 * 3.2 - 1.6
            views = [(k, dims) for k in (0, 1) for dims in ((), (-2,), (-1,), (-2, -1))]
            stacked = torch.stack([x.rot90(k, (-2, -1)).flip(dims) for k, dims in views])
            result = model(stacked).cpu()
            prob = torch.stack([y.flip(dims).rot90(-k, (-2, -1))
                                for y, (k, dims) in zip(result, views)]).mean(0)[0]
            pred = prob.numpy() > 0.5
            tp += int((pred & target).sum())
            fp += int((pred & ~target).sum())
            fn += int((~pred & target).sum())
            tn += int((~pred & ~target).sum())
            if i % 100 == 0:
                print(f'Evaluated {i}/{len(ids)} test images', flush=True)
    oil_iou = tp / max(1, tp + fp + fn)
    background_iou = tn / max(1, tn + fp + fn)
    return dict(test_pairs=len(ids), oil_iou=oil_iou, background_iou=background_iou,
                mean_iou=(oil_iou + background_iou) / 2, oil_dice=2*tp / max(1, 2*tp+fp+fn),
                oil_precision=tp / max(1, tp+fp), oil_recall=tp / max(1, tp+fn),
                accuracy=(tp+tn) / max(1, tp+tn+fp+fn), counts=dict(tp=tp, fp=fp, fn=fn, tn=tn))


@contextmanager
def tracking(args, work, config, start_epoch, fingerprint):
    if not args.mlflow:
        yield None
        return

    import mlflow

    uri = os.environ.get('MLFLOW_TRACKING_URI', 'https://dagshub.com/rxchitrx/OceanTrace.mlflow')
    mlflow.set_tracking_uri(uri)
    reference = work / 'mlflow-run.json'
    is_orig = args.dataset == 'original-palsar'
    ds_version = 'sos-original-palsar-v1' if is_orig else 'sos-scene-disjoint-v1'
    exp_name = 'DeepLabv3+ / Original SOS PALSAR' if is_orig else 'DeepLabv3+ / Scene-Disjoint SOS'
    if reference.exists():
        saved = json.loads(reference.read_text())
        if saved['tracking_uri'] != uri:
            raise SystemExit('This checkpoint is linked to a different MLflow server.')
        run = mlflow.start_run(run_id=saved['run_id'])
    else:
        mlflow.set_experiment(exp_name)
        run = mlflow.start_run(run_name=f'deeplabv3plus-mobilenetv2-{args.dataset}-{args.device}')
    with run:
        if not reference.exists():
            mlflow.log_params({
                **config, 'model': 'DeepLabv3+', 'dataset_version': ds_version,
                'loss': 'Dice+BCE', 'optimizer': 'Adam', 'prediction_threshold': 0.5,
                'test_time_views': 8, 'first_tracked_epoch': start_epoch,
                'dataset_checksums_sha256': fingerprint,
            })
            mlflow.log_artifact(str(work / 'config.json'))
            details = (
                'Krestenitis-style DeepLabv3+ with MobileNetV2 for binary oil segmentation. '
                f'Uses {ds_version} ({config["train_pairs"]} train / {config["test_pairs"]} val pairs) '
                'and the project\'s Dice+BCE loss and CBD-Net evaluation protocol.'
            )
            snapshot = ROOT / 'setup' / f'{ds_version}.dagshub.dataset.json'
            if snapshot.is_file():
                 dataset = json.loads(snapshot.read_text())
                 mlflow.log_artifact(str(snapshot))
                 ds_id = dataset.get('dataset_id') or dataset.get('id')
                 src_id = dataset.get('datasource_id') or (dataset.get('datasource') or {}).get('id')
                 if ds_id is not None:
                     mlflow.set_tag('dagshub.datasets.dataset_id', str(ds_id))
                 if src_id is not None:
                     mlflow.set_tag('dagshub.datasets.datasource_id', str(src_id))
                 link = dataset.get('timed_link') or dataset.get('link')
                 if link:
                     details += f"\n\n[DagsHub dataset snapshot]({link}). "
                 details += 'Training reads the verified local copy.'
            mlflow.set_tag('mlflow.note.content', details)
            temporary = reference.with_suffix('.tmp')
            temporary.write_text(json.dumps({
                'run_id': run.info.run_id, 'tracking_uri': uri,
            }, indent=2) + '\n')
            temporary.replace(reference)
        print(f'MLflow run: {run.info.run_id}', flush=True)
        yield mlflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'), default='mps')
    parser.add_argument('--dataset', choices=('original-palsar', 'scene-disjoint'), default='original-palsar')
    parser.add_argument('--mlflow', action='store_true', help='Log this run to MLflow')
    parser.add_argument('--log-checkpoint', action='store_true',
                        help='Upload the best weights as an MLflow artifact after evaluation')
    args = parser.parse_args()
    smoke = args.smoke_steps > 0
    if args.mlflow and smoke:
        parser.error('--mlflow requires a full run')
    if args.log_checkpoint and not args.mlflow:
        parser.error('--log-checkpoint requires --mlflow')

    is_orig = args.dataset == 'original-palsar'
    data_dir = ROOT / args.dataset
    val_split = 'test' if is_orig else 'val'
    manifest = (ROOT / 'verified-sha256.txt') if is_orig else (data_dir / 'sha256sums.txt')
    expected_counts = (3101, 776) if is_orig else (2877, 728)

    ids = pairs(data_dir, args.dataset, 'train')
    test_ids = pairs(data_dir, args.dataset, val_split)
    if smoke:
        ids = ids[:args.smoke_steps * 4]
        if len(ids) < 4:
            raise SystemExit('Need four complete training pairs')
    else:
        if not manifest.is_file() or (len(ids), len(test_ids)) != expected_counts:
            raise SystemExit(f'Full training requires the verified {expected_counts} {args.dataset} split')
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None
    seed = 26143
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    suffix = '' if is_orig else '-scene-disjoint'
    work = ROOT / (f'smoke-deeplab{suffix}' if smoke else f'run-deeplab{suffix}')
    work.mkdir(exist_ok=True)
    config = dict(encoder='mobilenet_v2', encoder_weights='imagenet',
                  segmentation_models_pytorch=smp.__version__,
                  dataset='Author SOS PALSAR' if is_orig else 'sos-scene-disjoint-v1',
                  train_pairs=len(ids), test_pairs=0 if smoke else len(test_ids),
                  device=device.type, seed=seed, torch=torch.__version__, batch=4,
                  shuffle=True, drop_last=True,
                  initial_lr=2e-4, max_epochs=1 if smoke else args.epochs,
                  manifest_sha256=hashlib.sha256((ROOT / 'setup' / 'drive-manifest.jsonl').read_bytes()).hexdigest())
    (work / 'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(config, flush=True)
    ds_cls = ImageFolder if is_orig else SceneDisjointFolder
    loader = torch.utils.data.DataLoader(ds_cls(ids, str(data_dir / 'train') + '/'),
                                         batch_size=config['batch'], shuffle=config['shuffle'],
                                         num_workers=0, drop_last=config['drop_last'])
    model = smp.DeepLabV3Plus(
        encoder_name=config['encoder'],
        encoder_weights=config['encoder_weights'],
        in_channels=3,
        classes=1,
        activation='sigmoid',
    ).to(device)
    loss_fn = dice_bce_loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['initial_lr'])
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    best, stale = 100., 0
    start_epoch = 1
    latest = work / 'latest.pt'
    best_path = work / 'best.pt'
    if not smoke and latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise SystemExit('Saved run settings differ. Preserve the existing run before changing settings.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        np.random.set_state(state['numpy_rng'])
        best, stale, start_epoch = state['best'], state['stale'], state['epoch'] + 1
        if state['stop']:
            start_epoch = config['max_epochs'] + 1
    with tracking(args, work, config, start_epoch, fingerprint) as mlflow:
        for epoch in range(start_epoch, config['max_epochs']+1):
            model.train()
            epoch_lr = optimizer.param_groups[0]['lr']
            started = time.monotonic()
            losses = []
            for step, (image, mask) in enumerate(loader, 1):
                optimizer.zero_grad()
                output = model(image.to(device))
                loss = loss_fn(mask.to(device), output)
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError(f'Nonfinite loss at epoch {epoch}, batch {step}')
                loss.backward()
                optimizer.step()
                losses.append(value)
                if step == 1 or step % 50 == 0 or smoke:
                    print(f'Epoch {epoch} batch {step}/{len(loader)} loss={value:.6f} elapsed={time.monotonic()-started:.1f}s', flush=True)
            avg = sum(losses) / len(losses)
            elapsed = time.monotonic()-started
            print(f'Epoch {epoch} mean_loss={avg:.6f} elapsed={elapsed:.1f}s', flush=True)
            stop = False
            if avg < best:
                best, stale = avg, 0
                save(model.state_dict(), best_path)
            else:
                stale += 1
                lr = optimizer.param_groups[0]['lr']
                stop = stale > 6 or (stale > 3 and lr < 5e-7)
                if stale > 3 and not stop:
                    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
                    for group in optimizer.param_groups:
                        group['lr'] /= 5
            if not smoke:
                save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          best=best, stale=stale, config=config, stop=stop, torch_rng=torch.get_rng_state(),
                          numpy_rng=np.random.get_state()), latest)
            if mlflow:
                mlflow.log_metrics({'train_loss': avg, 'epoch_seconds': elapsed,
                                    'learning_rate': epoch_lr}, step=epoch)
            if stop:
                break
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
        if smoke:
            print('Smoke test passed: trained and reloaded checkpoint', flush=True)
        else:
            metrics = evaluate(model, device, test_ids, data_dir, args.dataset, val_split)
            (work / 'test-metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
            print(metrics, flush=True)
            if mlflow:
                mlflow.log_metrics({f'test_{key}': value for key, value in metrics.items()
                                    if key not in ('counts', 'test_pairs')})
                mlflow.log_artifact(str(work / 'test-metrics.json'))
                if args.log_checkpoint:
                    mlflow.log_artifact(str(best_path), artifact_path='checkpoints')


if __name__ == '__main__':
    main()
