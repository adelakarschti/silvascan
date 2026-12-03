"""One-epoch integration run with train augmentation and optional powermetrics.

Run: python -m src.models.train_unet --device mps
Validation predictions cover validation blocks only; all other pixels are 255.
Output directories must be new, so an existing smoke run cannot be overwritten.
"""
import argparse
import json
import math
import random
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import DataLoader

from .common import BAND_NAMES, BLOCK, FEATURES_TIF, LABEL_TIF, IGNORE, ROOT, SPLIT_CSV, save_prediction
from .unet import UNet
from .unet_data import UNetPatchDataset, normalize_patch
from .unet_loss import MaskedDiceBCELoss
from src.validation.metrics import evaluate
from src.validation.power_metrics import PowerMetrics


def synchronize_device(device):
    if torch.device(device).type == 'mps':
        torch.mps.synchronize()


@contextmanager
def smoke_phase(args, phase, device):
    """Diagnostic phases only; synchronize pending GPU work at both boundaries."""
    synchronize_device(device)
    tracker = (PowerMetrics(args.output_dir / 'energy_smoke', 'unet_smoke', phase,
                            args.seed, args.repeat, args.machine_label)
               if args.measure_energy else nullcontext())
    with tracker:
        try:
            yield
        finally:
            synchronize_device(device)


def window_offsets(block_size, patch_size, stride):
    """Cover the entire block without crossing its boundary or leaving gaps."""
    if not 0 < stride <= patch_size <= block_size:
        raise ValueError('Require 0 < stride <= patch_size <= block size.')
    offsets = list(range(0, block_size - patch_size + 1, stride))
    if offsets[-1] != block_size - patch_size:
        offsets.append(block_size - patch_size)
    return offsets


@torch.no_grad()
def predict_block(model, image, patch_size, stride, batch_size, device):
    """Average overlapping probabilities; each pixel is later scored once."""
    if image.ndim != 3 or image.shape[1:] != (BLOCK, BLOCK):
        raise ValueError('Expected a normalized (C,200,200) block.')
    offsets = window_offsets(BLOCK, patch_size, stride)
    positions = [(r, c) for r in offsets for c in offsets]
    total = np.zeros((BLOCK, BLOCK), dtype=np.float32)
    count = np.zeros((BLOCK, BLOCK), dtype=np.uint16)
    model.eval()
    for start in range(0, len(positions), batch_size):
        batch_positions = positions[start:start + batch_size]
        patches = np.stack([image[:, r:r+patch_size, c:c+patch_size] for r,c in batch_positions])
        probabilities = model(torch.from_numpy(patches).to(device)).sigmoid().cpu().numpy()
        if probabilities.shape != (len(batch_positions), 1, patch_size, patch_size):
            raise ValueError('Unexpected prediction shape.')
        if not np.isfinite(probabilities).all():
            raise ValueError('Nonfinite validation predictions.')
        for probability, (r,c) in zip(probabilities[:,0], batch_positions):
            total[r:r+patch_size,c:c+patch_size] += probability
            count[r:r+patch_size,c:c+patch_size] += 1
    if not (count > 0).all():
        raise ValueError('Incomplete block coverage.')
    return total / count


def train_one_epoch(model, loader, optimizer, criterion, device, epoch=1, epochs=1):
    """Visit every train patch once and skip optimizer steps on empty masks."""
    model.train()
    losses, seen, steps, skipped = [], 0, 0, 0
    for batch_number, batch in enumerate(loader, 1):
        seen += len(batch['image'])
        if not batch['valid_mask'].any():
            skipped += 1
            continue
        image, target, mask = (batch[k].to(device) for k in ('image','target','valid_mask'))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(image), target, mask)
        if not torch.isfinite(loss).item():
            raise ValueError('Nonfinite training loss.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        steps += 1
        if batch_number == 1 or batch_number % 10 == 0 or batch_number == len(loader):
            print(f'Epoch {epoch}/{epochs}, batch {batch_number}/{len(loader)}, loss={loss.item():.5f}', flush=True)
    if not losses:
        raise ValueError('No valid training batches.')
    return {'mean_batch_loss': float(np.mean(losses)), 'batch_losses': losses,
            'patches_seen': seen, 'optimizer_steps': steps, 'skipped_batches': skipped}


@torch.no_grad()
def validation_patch_loss(model, loader, criterion, device):
    """Diagnostic mean batch loss, not unique-pixel validation F1."""
    model.eval()
    losses = []
    for batch in loader:
        if not batch['valid_mask'].any():
            continue
        image, target, mask = (batch[k].to(device) for k in ('image','target','valid_mask'))
        loss = criterion(model(image), target, mask)
        if not torch.isfinite(loss).item():
            raise ValueError('Nonfinite validation loss.')
        losses.append(loss.item())
    if not losses:
        raise ValueError('No valid validation batches.')
    return float(np.mean(losses))


def load_validation_blocks():
    """Read validation windows before the measured prediction phase."""
    blocks = pd.read_csv(SPLIT_CSV)
    blocks = blocks[blocks['split'] == 'val']
    if blocks.empty:
        raise ValueError('No validation blocks.')
    loaded = []
    with rasterio.open(FEATURES_TIF) as features, rasterio.open(LABEL_TIF) as labels:
        if features.shape != labels.shape or features.crs != labels.crs or features.transform != labels.transform:
            raise ValueError('Feature and label grids differ.')
        if list(features.descriptions) != BAND_NAMES:
            raise ValueError('Feature band order differs from the contract.')
        profile = features.profile
        for block in blocks.itertuples():
            window = Window(block.col, block.row, BLOCK, BLOCK)
            raw = features.read(window=window, masked=True).astype('float32').filled(np.nan)
            truth = labels.read(1, window=window)
            if not np.isin(truth, [0,1,IGNORE]).all():
                raise ValueError('Unexpected label code.')
            loaded.append((block.row, block.col, raw, truth))
    return loaded, profile


def predict_validation(model, dataset, loaded, profile, stride, batch_size, device):
    """Compute predictions in memory, without file I/O or test access."""
    prediction = np.full((profile['height'], profile['width']), IGNORE, dtype='uint8')
    patch_size = dataset.features.shape[-1]
    for row, col, raw, truth in loaded:
        image, valid = normalize_patch(raw, dataset.mean, dataset.std)
        valid &= np.isin(truth, [0, 1])
        probability = predict_block(model, image, patch_size, stride, batch_size, device)
        block_prediction = np.full((BLOCK, BLOCK), IGNORE, dtype='uint8')
        block_prediction[valid] = (probability[valid] >= 0.5).astype('uint8')
        prediction[row:row+BLOCK, col:col+BLOCK] = block_prediction
    return prediction


def export_validation(model, dataset, stride, batch_size, device, path):
    """Compatibility helper for unmeasured validation export."""
    loaded, profile = load_validation_blocks()
    prediction = predict_validation(model, dataset, loaded, profile, stride, batch_size, device)
    save_prediction(prediction, profile, path)
    return evaluate(path, 'val')


def json_safe(value):
    """Serialize P3's undefined metrics as JSON null instead of nonstandard NaN."""
    if isinstance(value, dict):
        return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto','cpu','mps'], default='auto')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=True,
                        help='Train-only rotations/flips (default: enabled).')
    parser.add_argument('--measure-energy', action='store_true', help='Diagnostic powermetrics, CPU/GPU separately.')
    parser.add_argument('--machine-label')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/unet_smoke_seed42')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive.')
    if args.repeat < 1:
        parser.error('repeat must be positive.')
    if args.measure_energy and (not args.machine_label or args.machine_label == 'UNSET'):
        parser.error('--measure-energy requires --machine-label.')
    device = 'mps' if args.device == 'auto' and torch.backends.mps.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable in this process; use CPU or an MPS-enabled terminal.')
    if args.output_dir.exists():
        parser.error('Output directory exists. Use a new --output-dir; previous runs are preserved.')
    if args.measure_energy:
        check = subprocess.run(['sudo', '-n', 'true'], capture_output=True)
        if check.returncode:
            parser.error('Run sudo -v in your Terminal before enabling powermetrics.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_data = UNetPatchDataset('train', augment=args.augment, preload=True)
    val_data = UNetPatchDataset('val', preload=True)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = UNet().to(device)
    criterion = MaskedDiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial_head = model.head.weight.detach().cpu().clone()
    args.output_dir.mkdir(parents=True)
    print(f'One-epoch diagnostic; device={device}; train={len(train_data)}, val={len(val_data)}; augmentation={args.augment}; powermetrics={args.measure_energy}.', flush=True)
    with smoke_phase(args, 'training', device):
        start = perf_counter()
        training = train_one_epoch(model, train_loader, optimizer, criterion, device)
        synchronize_device(device)
        training_seconds = perf_counter() - start
    if training['patches_seen'] != len(train_data):
        raise ValueError('Not all training patches were visited exactly once.')
    if torch.equal(initial_head, model.head.weight.detach().cpu()):
        raise ValueError('Model weights did not change.')
    checkpoint = {
        'epoch': 1, 'seed': args.seed, 'model_kwargs': {'in_channels':17,'base_channels':16},
        'model_state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
        'normalization': {'bands':BAND_NAMES,'mean':train_data.mean,'std':train_data.std},
        'probability_threshold': 0.5, 'augmentation': args.augment, 'purpose':'one_epoch_smoke_test',
    }
    checkpoint_path = args.output_dir/'unet_epoch1.pt'
    torch.save(checkpoint, checkpoint_path)
    # Restore the saved model before validation to check the actual artifact.
    restored = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(restored['model_state_dict'])
    with smoke_phase(args, 'validation_loss', device):
        val_loss = validation_patch_loss(model, val_loader, criterion, device)
    print('Training complete. Reconstructing validation blocks (overlaps averaged).', flush=True)
    prediction_path = args.output_dir/'pred_unet_val_epoch1.tif'
    loaded, profile = load_validation_blocks()
    with smoke_phase(args, 'validation_inference', device):
        prediction = predict_validation(model, train_data, loaded, profile, stride=36,
                                        batch_size=args.batch_size, device=device)
    save_prediction(prediction, profile, prediction_path)
    metrics = evaluate(prediction_path, 'val')
    report = {
        'purpose':'one_epoch_smoke_test', 'epochs':1, 'seed':args.seed, 'device':device,
        'torch_version':str(torch.__version__), 'batch_size':args.batch_size,
        'optimizer':{'name':'Adam','lr':1e-3,'gradient_clip_norm':1.0},
        'loss':{'bce_weight':0.5,'dice_smooth':1.0,'dice_reduction':'batch_pooled_valid_pixels'},
        'training':training, 'training_seconds':training_seconds,
        'validation_mean_batch_loss':val_loss,
        'loss_note':'Mean of batch losses; patch overlap is not removed from these diagnostic losses.',
        'validation_metrics_unique_pixels':metrics,
        'prediction_scope':'validation blocks only; 255 elsewhere',
        'overlap_handling':'average probabilities before thresholding at fixed 0.5',
        'augmentation':args.augment,'energy_measured':args.measure_energy,'test_evaluated':False,
        'machine_label':args.machine_label,'repeat':args.repeat,
        'energy_source':'powermetrics' if args.measure_energy else None,
        'energy_phases':['training','validation_loss','validation_inference'] if args.measure_energy else [],
        'energy_note':'Diagnostic unet_smoke only, not final training/tuning/full-raster inference. Raw patch arrays and validation blocks loaded before measurement. Normalization, train augmentation and device transfers included; file saving and raster scoring excluded. CPU/GPU synchronized at phase boundaries.',
        'checkpoint':checkpoint_path.name,'prediction':prediction_path.name,
    }
    (args.output_dir/'report.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    print(f'Validation F1={metrics["f1"]:.4f}, IoU={metrics["iou"]:.4f}; pixels={metrics["n_pixels_evaluated"]}',flush=True)
    print(f'Artifacts: {args.output_dir}\nStopped after one epoch; no test evaluation.')


if __name__ == '__main__':
    main()
