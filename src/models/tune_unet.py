"""One fixed U-Net tuning trial; all epochs and validation share one energy phase.

No test evaluation, final refit, or full-raster inference. Inputs are loaded
before measurement; artifacts are written after measurement.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, BAND_NAMES, BLOCK, evaluate_pixels, save_prediction
from .train_unet import (train_one_epoch, validation_patch_loss, load_validation_blocks,
                         predict_validation, synchronize_device, json_safe)
from .unet import UNet
from .unet_data import UNetPatchDataset
from .unet_loss import MaskedDiceBCELoss
from src.validation.power_metrics import PowerMetrics


def fit_trial(model, train_loader, val_loader, dataset, loaded, profile,
              optimizer, criterion, device, epochs, batch_size):
    """Keep the earliest best validation F1; checkpoint tensors own their storage."""
    truth = np.concatenate([block[3].ravel() for block in loaded])
    history, best_state, best_prediction = [], None, None
    best_f1, best_epoch = -math.inf, None
    for epoch in range(1, epochs + 1):
        synchronize_device(device)
        start = perf_counter()
        training = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                   epoch=epoch, epochs=epochs)
        synchronize_device(device)
        train_seconds = perf_counter() - start
        start = perf_counter()
        val_loss = validation_patch_loss(model, val_loader, criterion, device)
        prediction = predict_validation(model, dataset, loaded, profile, 36, batch_size, device)
        values = np.concatenate([prediction[row:row+BLOCK, col:col+BLOCK].ravel()
                                 for row, col, _, _ in loaded])
        metrics = evaluate_pixels(truth, values)
        synchronize_device(device)
        val_seconds = perf_counter() - start
        score = metrics['f1']
        if not math.isfinite(score):
            raise ValueError('Validation F1 is undefined; cannot select a checkpoint.')
        if score > best_f1:
            best_f1, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_prediction = prediction.copy()
        history.append(dict(epoch=epoch, training=training, training_seconds=train_seconds,
                            validation_loss=val_loss, validation_seconds=val_seconds,
                            validation=metrics))
        print(f'Epoch {epoch}/{epochs}: val F1={score:.4f}, IoU={metrics["iou"]:.4f}, '
              f'train={train_seconds:.2f}s, val={val_seconds:.2f}s; best epoch={best_epoch}', flush=True)
    return history, best_epoch, best_state, best_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--base-channels', type=int, choices=[16, 32], default=16)
    parser.add_argument('--measure-energy', action='store_true')
    parser.add_argument('--machine-label', default='Adela Apple M2 Max 32GB')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/unet_tuning_trial01_seed42')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.repeat) < 1:
        parser.error('epochs, batch-size and repeat must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('learning-rate must be finite and positive')
    if args.output_dir.exists():
        parser.error('Output directory exists. Choose a new --output-dir; results are never overwritten.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable; run from the Mac Terminal or choose --device cpu.')
    if args.measure_energy:
        if not args.machine_label or args.machine_label == 'UNSET':
            parser.error('A machine-label is required for measurement.')
        if subprocess.run(['sudo', '-n', 'true'], capture_output=True).returncode:
            parser.error('Run sudo -v in this Terminal before measuring energy.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = UNetPatchDataset('train', augment=True, preload=True)
    val = UNetPatchDataset('val', preload=True)
    loaded, profile = load_validation_blocks()
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = UNet(base_channels=args.base_channels).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = MaskedDiceBCELoss()
    args.output_dir.mkdir(parents=True)
    report = dict(purpose='tuning_trial', status='running', epochs=args.epochs, seed=args.seed,
                  repeat=args.repeat, device=args.device, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, base_channels=args.base_channels,
                  torch_version=str(torch.__version__), augmentation=True,
                  probability_threshold=0.5, selection='maximum unique-pixel validation F1; earliest epoch on ties',
                  machine_label=args.machine_label, energy_tracking_requested=args.measure_energy,
                  energy_source='powermetrics' if args.measure_energy else None,
                  energy_phases=['tuning'] if args.measure_energy else [],
                  energy_note='Whole trial including all epochs, train augmentation/normalization, validation and in-memory best-state copies. Input loading, model/optimizer construction and artifact writes excluded. Separate system CPU/GPU estimates; not process-isolated.',
                  prediction_scope='validation blocks only; 255 elsewhere', test_evaluated=False)
    report_path = args.output_dir/'report.json'
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    tracker = (PowerMetrics(args.output_dir/'energy', 'unet', 'tuning', args.seed,
                            args.repeat, args.machine_label) if args.measure_energy else nullcontext())
    print(f'Tuning trial: {args.epochs} epochs; device={args.device}; seed={args.seed}; '
          f'train patches={len(train)}, val patches={len(val)}', flush=True)
    try:
        synchronize_device(args.device)
        with tracker:
            start = perf_counter()
            try:
                history, best_epoch, state, prediction = fit_trial(
                    model, train_loader, val_loader, train, loaded, profile, optimizer,
                    criterion, args.device, args.epochs, args.batch_size)
            finally:
                synchronize_device(args.device)
            elapsed = perf_counter() - start
        checkpoint = dict(epoch=best_epoch, seed=args.seed, purpose='tuning_selected_checkpoint',
                          model_kwargs={'in_channels':17, 'base_channels':args.base_channels},
                          model_state_dict=state, normalization={'bands':BAND_NAMES,'mean':train.mean,'std':train.std},
                          probability_threshold=0.5, augmentation=True)
        torch.save(checkpoint, args.output_dir/'unet_best.pt')
        save_prediction(prediction, profile, args.output_dir/'pred_unet_val_best.tif')
        report.update(status='complete', history=history, best_epoch=best_epoch,
                      best_validation=history[best_epoch-1]['validation'], tuning_seconds=elapsed,
                      checkpoint='unet_best.pt', prediction='pred_unet_val_best.tif',
                      energy_measured=args.measure_energy)
    except BaseException as error:
        report.update(status='incomplete', error=str(error))
        raise
    finally:
        report_path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
    print(f'Done: {args.output_dir}\nBest epoch: {best_epoch}; validation F1={report["best_validation"]["f1"]:.4f}. '
          'No test evaluation or final refit performed.', flush=True)


if __name__ == '__main__':
    main()
