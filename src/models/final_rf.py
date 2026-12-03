"""Additional RF seeds with the previously selected configuration; no new tuning."""
import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from .common import ROOT, BAND_NAMES, IGNORE, SPLIT_CODES, load_data, valid_mask, split_raster, save_prediction
from .random_forest import FEATURE_SCALE, balanced_indices, predict_pixels
from src.validation.power_metrics import PowerMetrics

SOURCE = ROOT/'outputs/powermetrics_20261130_063150_379811/random_forest/repeat_1/models/random_forest_42.json'


def frozen_parameters(source):
    report = json.loads(Path(source).read_text())
    if report['bands'] != BAND_NAMES or not np.array_equal(np.array(report['feature_scale'],dtype='float32'), FEATURE_SCALE):
        raise ValueError('Source band order or scaling differs from the existing RF pipeline.')
    selected = report['selected_candidate']
    parameters = next(t['parameters'] for t in report['trials'] if t['candidate']==selected).copy()
    if parameters['warm_start']:
        raise ValueError('Final runs require fresh forests, not warm starts.')
    return parameters


def run_seed(args, out, seed, parameters, X, y, valid, train):
    out.mkdir(parents=True,exist_ok=False)
    flat_X = X.reshape(-1,len(BAND_NAMES))
    indices = balanced_indices(y,train,seed)
    train_X = flat_X[indices]*FEATURE_SCALE
    train_y = y.ravel()[indices]
    params = {**parameters,'random_state':seed}
    template = RandomForestClassifier(**params)
    report = dict(method='random_forest',purpose='final_fixed_configuration',status='running',
                  seed=seed,repeat=1,split_seed=42,parameters=params,
                  configuration_source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  sampling='equal class counts without replacement on train; sampling and RF share seed',
                  train_pixels_per_class=len(indices)//2,bands=BAND_NAMES,feature_scale=FEATURE_SCALE.tolist(),
                  test_evaluated=False,validation_evaluated=False,selection_during_run=False,
                  energy_tracking_requested=args.measure_energy,energy_source='powermetrics' if args.measure_energy else None,
                  machine_label=args.machine_label,energy_phases=['training','inference'] if args.measure_energy else [],
                  prediction_mask='all features finite and label in {0,1}',eligible_pixels=int(valid.sum()),
                  energy_note='Same boundaries as existing RF: final clone+fit; one full eligible-raster inference. Data preparation and file I/O excluded. CPU/GPU system estimates separately.',
                  versions={n:version(n) for n in ('numpy','scikit-learn','rasterio','joblib')})
    path=out/'report.json';path.write_text(json.dumps(report,indent=2)+'\n')
    def phase(name):
        return PowerMetrics(out/'energy','random_forest',name,seed,1,args.machine_label) if args.measure_energy else nullcontext()
    try:
        print(f'Seed {seed}: training on {len(indices):,} balanced pixels',flush=True)
        with phase('training'):
            start=perf_counter()
            model=clone(template)
            model.fit(train_X,train_y)
            training_s=perf_counter()-start
        model_path=out/f'random_forest_{seed}.joblib'
        joblib.dump(dict(model=model,band_names=BAND_NAMES,feature_scale=FEATURE_SCALE,seed=seed),model_path,compress=3)
        print(f'Seed {seed}: inference',flush=True)
        with phase('inference'):
            start=perf_counter()
            eligible=np.flatnonzero(valid.ravel())
            pred=np.full(y.size,IGNORE,dtype='uint8')
            pred[eligible]=predict_pixels(model,flat_X,eligible,100000)
            inference_s=perf_counter()-start
        pred=pred.reshape(y.shape)
        if not np.array_equal(pred!=IGNORE,valid): raise ValueError('Prediction coverage mismatch')
        pred_path=out/f'pred_random_forest_{seed}.tif'
        save_prediction(pred,args.profile,pred_path)
        report.update(status='complete',training_seconds=training_s,inference_seconds=inference_s,
                      model_path=model_path.name,prediction_path=pred_path.name,energy_measured=args.measure_energy)
    except BaseException as error:
        report.update(status='incomplete',error=str(error))
        raise
    finally:
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[43,44,45,46])
    parser.add_argument('--measure-energy',action='store_true')
    parser.add_argument('--machine-label',default='Adela Apple M2 Max 32GB')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds):
        parser.error('Seeds must be unique integers in [0,2**32).')
    if args.measure_energy and (not args.machine_label or args.machine_label=='UNSET'):
        parser.error('A machine-label is required.')
    if args.output_dir is None:
        args.output_dir=ROOT/'outputs'/('rf_final_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if args.output_dir.exists(): parser.error('Choose a new output directory; previous results are preserved.')
    parameters=frozen_parameters(SOURCE)
    if args.measure_energy: subprocess.run(['sudo','-v'],check=True)
    X,y,args.profile=load_data()
    if not np.isin(y,[0,1,IGNORE]).all(): raise ValueError('Invalid label codes')
    valid=valid_mask(X,y)
    train=valid & (split_raster(y.shape)==SPLIT_CODES['train'])
    args.output_dir.mkdir(parents=True)
    manifest=dict(status='running',seeds=args.seeds,completed_seeds=[],experiment='seed_variability',
                  configuration_source=str(SOURCE),frozen_parameters=parameters,
                  existing_seed42=str(SOURCE.parent/'random_forest_42.joblib'),
                  test_evaluated=False,repeat_per_seed=1)
    manifest_path=args.output_dir/'manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Results: {args.output_dir}',flush=True)
    try:
        for seed in args.seeds:
            if args.measure_energy: subprocess.run(['sudo','-v'],check=True)
            run_seed(args,args.output_dir/f'seed_{seed}',seed,parameters,X,y,valid,train)
            manifest['completed_seeds'].append(seed)
            manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        if args.measure_energy:
            rows=[]
            for seed in args.seeds:
                with (args.output_dir/f'seed_{seed}/energy/power_metrics.csv').open() as file: part=list(csv.DictReader(file))
                if len(part)!=2 or {r['phase'] for r in part}!={'training','inference'} or any(r['status']!='ok' for r in part):
                    raise ValueError(f'Invalid energy rows for seed {seed}')
                rows.extend(part)
            with (args.output_dir/'all_measurements.csv').open('w',newline='') as file:
                writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='incomplete',error=str(error));raise
    finally:
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Done: {args.output_dir}\nTraining and inference completed; no new tuning or test scoring.',flush=True)


if __name__=='__main__': main()
