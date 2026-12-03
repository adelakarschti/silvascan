"""Fixed-configuration training and full eligible-raster inference for seeds 42–46.

No selection on validation/test. Each seed starts from new random weights.
Only training and inference are measured; loading and artifact I/O are excluded.
"""
import argparse
from contextlib import contextmanager, nullcontext
import csv
from datetime import datetime
import gc
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, BLOCK, IGNORE, BAND_NAMES, load_data, valid_mask, save_prediction
from .train_unet import train_one_epoch, predict_block, synchronize_device, json_safe
from .unet import UNet
from .unet_data import UNetPatchDataset, normalize_patch
from .unet_loss import MaskedDiceBCELoss
from src.validation.power_metrics import PowerMetrics

CONFIG = dict(epochs=11, base_channels=16, learning_rate=0.001, batch_size=4,
              augmentation=True, probability_threshold=0.5, patch_size=128, stride=36)
INFERENCE_BATCH_SECONDS = 10.0


def fit_fixed(model, loader, optimizer, criterion, device):
    history = []
    for epoch in range(1, CONFIG['epochs'] + 1):
        start = perf_counter()
        training = train_one_epoch(model, loader, optimizer, criterion, device,
                                   epoch=epoch, epochs=CONFIG['epochs'])
        synchronize_device(device)
        if training['patches_seen'] != len(loader.dataset):
            raise ValueError('Training did not visit every patch exactly once.')
        history.append(dict(epoch=epoch, duration_s=perf_counter()-start, **training))
    return history


def predict_full_raster(model, X, eligible, mean, std, device):
    """All grid blocks, including unassigned blocks and partial raster edges.

Windows never cross a 200px block boundary. Partial edge blocks are padded
with missing values (normalized zero), predicted, then cropped to real pixels.
"""
    height, width, channels = X.shape
    if channels != len(BAND_NAMES) or eligible.shape != (height, width):
        raise ValueError('Feature and eligibility shapes do not match.')
    prediction = np.full((height, width), IGNORE, dtype='uint8')
    for row in range(0, height, BLOCK):
        for col in range(0, width, BLOCK):
            mask = eligible[row:row+BLOCK, col:col+BLOCK]
            if not mask.any():
                continue
            h, w = mask.shape
            raw = np.full((channels, BLOCK, BLOCK), np.nan, dtype='float32')
            raw[:, :h, :w] = np.moveaxis(X[row:row+h, col:col+w], -1, 0)
            image, _ = normalize_patch(raw, mean, std)
            probability = predict_block(model, image, CONFIG['patch_size'], CONFIG['stride'],
                                        CONFIG['batch_size'], device)[:h, :w]
            block_prediction = prediction[row:row+h, col:col+w]
            block_prediction[mask] = (probability[mask] >= CONFIG['probability_threshold']).astype('uint8')
    if not np.array_equal(prediction != IGNORE, eligible):
        raise ValueError('U-Net coverage differs from the RF/threshold eligibility mask.')
    return prediction


@contextmanager
def measured_phase(args, out, seed, phase, repeat=1):
    synchronize_device(args.device)
    tracker = (PowerMetrics(out/'energy', 'unet', phase, seed, repeat, args.machine_label)
               if args.measure_energy else nullcontext())
    with tracker:
        try:
            yield tracker
        finally:
            synchronize_device(args.device)


def run_seed(args, out, seed, train, X, eligible, profile, repeat=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(train, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    model = UNet(base_channels=CONFIG['base_channels']).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = MaskedDiceBCELoss()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(purpose='final_fixed_configuration', status='running', seed=seed, repeat=repeat,
                  configuration=CONFIG, device=args.device, torch_version=str(torch.__version__),
                  machine_label=args.machine_label, energy_tracking_requested=args.measure_energy,
                  energy_source='powermetrics' if args.measure_energy else None,
                  energy_phases=['training','inference'] if args.measure_energy else [],
                  selection_during_run=False, test_evaluated=False, validation_evaluated=False,
                  prediction_mask='all features finite and label in {0,1}; same as RF/threshold',
                  eligible_pixels=int(eligible.sum()),
                  eligible_area_km2=float(eligible.sum()*abs(profile['transform'].a*profile['transform'].e
                                                          - profile['transform'].b*profile['transform'].d)/1e6),
                  edge_handling='200px grid blocks; missing-value padding at raster edges; crop back',
                  energy_note='Separate system CPU/GPU estimates. Train includes normalization/augmentation/device transfers; inference includes normalization, window assembly, overlap averaging and mask checking. File reads/writes, model/optimizer initialization and checkpoint reload excluded. No validation in final training.',
                  seed_experiment=('Fixed-seed energy repetitions; RNG reset before every training.'
                                   if getattr(args,'energy_repeats',1)>1 else
                                   'Different seeds, not repeated energy runs with a fixed seed.'))
    path = out/'report.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    try:
        print(f'\nSeed {seed}: training {CONFIG["epochs"]} epochs from scratch', flush=True)
        with measured_phase(args, out, seed, 'training', repeat):
            start = perf_counter()
            history = fit_fixed(model, loader, optimizer, criterion, args.device)
            synchronize_device(args.device)
            train_s = perf_counter()-start
        checkpoint_path = out/f'unet_{seed}.pt'
        checkpoint = dict(purpose='final_fixed_configuration', epoch=CONFIG['epochs'], seed=seed,
                          configuration=CONFIG, model_kwargs={'in_channels':17,'base_channels':16},
                          model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                          normalization={'bands':BAND_NAMES,'mean':train.mean,'std':train.std},
                          probability_threshold=CONFIG['probability_threshold'], augmentation=True)
        torch.save(checkpoint, checkpoint_path)
        # Use the saved artifact for inference; never initialize/retrain it again.
        restored = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(restored['model_state_dict'])
        model.eval()
        del optimizer, checkpoint
        print(f'Seed {seed}: inference on {int(eligible.sum()):,} eligible pixels', flush=True)
        with measured_phase(args, out, seed, 'inference', repeat) as measurement:
            start = perf_counter()
            executions = 0
            while True:
                prediction = predict_full_raster(model, X, eligible, restored['normalization']['mean'],
                                                 restored['normalization']['std'], args.device)
                synchronize_device(args.device)
                executions += 1
                infer_s = perf_counter()-start
                if not args.measure_energy or infer_s >= INFERENCE_BATCH_SECONDS:
                    break
            if args.measure_energy:
                measurement.executions = executions
        prediction_path = out/f'pred_unet_{seed}.tif'
        save_prediction(prediction, profile, prediction_path)
        report.update(status='complete', history=history, training_seconds=train_s,
                      inference_batch_seconds=infer_s, inference_executions=executions,
                      inference_seconds=infer_s/executions, checkpoint=checkpoint_path.name,
                      prediction=prediction_path.name, energy_measured=args.measure_energy)
    except BaseException as error:
        report.update(status='incomplete', error=str(error))
        raise
    finally:
        path.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    parser.add_argument('--energy-repeats', type=int, default=1,
                        help='Repeat a single seed from scratch; use with --seeds 42.')
    parser.add_argument('--device', choices=['mps','cpu'], default='mps')
    parser.add_argument('--measure-energy', action='store_true')
    parser.add_argument('--machine-label', default='Adela Apple M2 Max 32GB')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.energy_repeats < 1 or (args.energy_repeats > 1 and len(args.seeds) != 1):
        parser.error('energy-repeats must be positive; repeated runs require exactly one seed.')
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Seeds must be unique integers in [0, 2**32).')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable; run from the Mac Terminal or use --device cpu.')
    if args.measure_energy and (not args.machine_label or args.machine_label == 'UNSET'):
        parser.error('A machine-label is required.')
    if args.output_dir is None:
        prefix = 'unet_energy_repeats_' if args.energy_repeats > 1 else 'unet_final_'
        args.output_dir = ROOT/'outputs'/(prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if args.output_dir.exists():
        parser.error('Output directory exists; choose a fresh directory.')
    if args.measure_energy:
        # Authenticate only in the user's Terminal; never run Python as root.
        subprocess.run(['sudo','-v'],check=True)
    train = UNetPatchDataset('train',augment=True,preload=True)
    if train.features.shape[-2:] != (128,128):
        raise ValueError('Final configuration requires 128px train patches.')
    X, y, profile = load_data()
    if not np.isin(y,[0,1,IGNORE]).all():
        raise ValueError('Unexpected label codes.')
    eligible = valid_mask(X,y)
    if not eligible.any():
        raise ValueError('No eligible pixels for inference.')
    # Check every assigned split block agrees with the inference grid.
    import pandas as pd
    from .common import SPLIT_CSV
    blocks = pd.read_csv(SPLIT_CSV)
    if ((blocks['row'] % BLOCK != 0) | (blocks['col'] % BLOCK != 0)).any():
        raise ValueError('Split blocks do not align with the 200px inference grid.')
    args.output_dir.mkdir(parents=True)
    manifest = dict(status='running', configuration=CONFIG, seeds=args.seeds,
                    experiment='fixed_seed_energy_repeats' if args.energy_repeats>1 else 'seed_variability',
                    repeat_per_seed=args.energy_repeats, device=args.device,
                    test_evaluated=False, energy_source='powermetrics' if args.measure_energy else None,
                    completed_seeds=[], completed_runs=[])
    manifest_path = args.output_dir/'manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Results: {args.output_dir}',flush=True)
    jobs = [(seed, repeat, args.output_dir/f'seed_{seed}'/f'repeat_{repeat}'
             if args.energy_repeats>1 else args.output_dir/f'seed_{seed}')
            for seed in args.seeds for repeat in range(1,args.energy_repeats+1)]
    try:
        for seed,repeat,out in jobs:
            if args.measure_energy:
                subprocess.run(['sudo','-v'],check=True)
            print(f'Seed {seed}, repeat {repeat}/{args.energy_repeats}',flush=True)
            run_seed(args,out,seed,train,X,eligible,profile,repeat=repeat)
            manifest['completed_runs'].append(dict(seed=seed,repeat=repeat))
            if repeat==args.energy_repeats:
                manifest['completed_seeds'].append(seed)
            manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
            gc.collect()
            if args.device == 'mps': torch.mps.empty_cache()
        if args.measure_energy:
            rows = []
            for seed,repeat,out in jobs:
                with (out/'energy/power_metrics.csv').open() as file:
                    phase_rows = list(csv.DictReader(file))
                if len(phase_rows)!=2 or {r['phase'] for r in phase_rows}!={'training','inference'} or any(r['status']!='ok' or int(r['seed'])!=seed or int(r['repeat'])!=repeat for r in phase_rows):
                    raise ValueError(f'Incomplete energy records for seed {seed}')
                rows.extend(phase_rows)
            with (args.output_dir/'all_measurements.csv').open('w',newline='') as file:
                writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='incomplete',error=str(error))
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Done: {args.output_dir}\nTraining and inference completed; test metrics not calculated.',flush=True)


if __name__ == '__main__':
    main()
