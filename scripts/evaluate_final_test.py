"""Evaluate frozen saved predictions on Hansen-labelled test blocks, without fitting."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import statistics
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.common import LABEL_TIF, SPLIT_CSV, load_data, valid_mask
from src.validation.metrics import evaluate_arrays


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    base = ROOT/'outputs'
    sources = [
        ('threshold',42,base/'powermetrics_20261130_062708_714505/threshold/repeat_1/predictions/pred_threshold_42.tif'),
        ('random_forest',42,base/'powermetrics_20261130_063150_379811/random_forest/repeat_1/predictions/pred_random_forest_42.tif'),
    ]
    sources += [('unet',s,base/f'unet_final_20261201_184333_796713/seed_{s}/pred_unet_{s}.tif') for s in range(42,47)]
    X, truth, profile = load_data()
    eligible = valid_mask(X,truth)
    del X
    arrays = []
    # Validate every input before producing any test scores.
    for method, seed, path in sources:
        with rasterio.open(path) as f:
            if f.shape != truth.shape or f.crs != profile['crs'] or f.transform != profile['transform']:
                raise ValueError(f'Grid mismatch: {path}')
            pred = f.read(1)
        if not np.isin(pred,[0,1,255]).all() or not np.array_equal(pred!=255,eligible):
            raise ValueError(f'Coverage or codes mismatch: {path}')
        arrays.append(pred)
    repeated_identical = {}
    for index in (0,1):
        method,seed,path=sources[index]
        for repeat in range(2,6):
            other=Path(str(path).replace('repeat_1/','repeat_'+str(repeat)+'/'))
            with rasterio.open(other) as f:
                if not np.array_equal(f.read(1),arrays[index]):
                    raise ValueError(f'Repeated {method} predictions differ; inspect before scoring.')
        repeated_identical[method]=True
    results=[]
    for (method,seed,path),pred in zip(sources,arrays):
        scores=evaluate_arrays(truth,pred,'test')
        results.append(dict(method=method,seed=seed,prediction=str(path.relative_to(ROOT)),
                            prediction_sha256=digest(path),**scores))
    summaries=[]
    for method in ('threshold','random_forest','unet'):
        selected=[r for r in results if r['method']==method]
        summary=dict(method=method,n_seeds=len(selected),seeds=[r['seed'] for r in selected])
        for metric in ('precision','recall','f1','iou','accuracy'):
            values=[r[metric] for r in selected]
            summary[metric+'_mean']=statistics.mean(values)
            summary[metric+'_sample_sd']=statistics.stdev(values) if len(values)>1 else None
        summaries.append(summary)
    out=base/('final_test_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    report=dict(reference='Hansen-derived raster labels; not independent manual reference',split='test',
                configuration_frozen=True,no_model_selection_on_test=True,
                labels_sha256=digest(LABEL_TIF),split_sha256=digest(SPLIT_CSV),
                rf_threshold_energy_repeats_identical=repeated_identical,
                uncertainty_note='U-Net sample SD is across seeds, not a spatial confidence interval. RF/threshold have only seed 42.',
                results=results,summaries=summaries)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,rows in [('per_model.csv',results),('summary.csv',summaries)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Saved:',out)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
