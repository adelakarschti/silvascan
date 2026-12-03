"""Add RF seeds 43–46 to the frozen test evaluation; preserve energy sessions."""
from pathlib import Path
import csv
from datetime import datetime
import hashlib
import json
import statistics
import sys

from energy_comparison import include_unet_tuning, add_lifecycle_totals, write_table

import numpy as np
import rasterio

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.common import load_data,valid_mask,LABEL_TIF,SPLIT_CSV
from src.validation.metrics import evaluate_arrays

BASE=ROOT/'outputs'
PREVIOUS=BASE/'comparison_20261201_185312_079680/report.json'
TEST=BASE/'final_test_20261201_184939_350725/report.json'
RF=BASE/'rf_final_20261201_190522_719458'


def main():
    previous=json.loads(PREVIOUS.read_text())
    prior_test=json.loads(TEST.read_text())
    for path,key in [(LABEL_TIF,'labels_sha256'),(SPLIT_CSV,'split_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=prior_test[key]:
            raise ValueError('Reference labels or split changed since the original test evaluation.')
    manifest=json.loads((RF/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['completed_seeds']!=[43,44,45,46]:
        raise ValueError('RF seed campaign incomplete')
    X,truth,profile=load_data();eligible=valid_mask(X,truth);del X
    arrays=[]
    for seed in range(43,47):
        path=RF/f'seed_{seed}/pred_random_forest_{seed}.tif'
        with rasterio.open(path) as f:
            if f.shape!=truth.shape or f.crs!=profile['crs'] or f.transform!=profile['transform']:
                raise ValueError(f'Grid mismatch: {path}')
            pred=f.read(1)
        if not np.isin(pred,[0,1,255]).all() or not np.array_equal(pred!=255,eligible):
            raise ValueError(f'Prediction mask mismatch: {path}')
        arrays.append((seed,path,pred))
    results=list(prior_test['results'])  # Reuse already reported test scores unchanged.
    for seed,path,pred in arrays:
        results.append(dict(method='random_forest',seed=seed,prediction=str(path.relative_to(ROOT)),
                            prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            **evaluate_arrays(truth,pred,'test')))
    results.sort(key=lambda r:(r['method'],r['seed']))
    if len({(r['method'],r['seed']) for r in results})!=len(results):raise ValueError('Duplicate score')
    if {r['n_pixels_evaluated'] for r in results}!={443303}:raise ValueError('Test pixel count differs')
    summaries=[]
    for method in ('threshold','random_forest','unet'):
        rs=[r for r in results if r['method']==method]
        summary=dict(method=method,n_seeds=len(rs),seeds=[r['seed'] for r in rs])
        for metric in ('precision','recall','f1','iou','accuracy'):
            vs=[r[metric] for r in rs]
            summary[metric+'_mean']=statistics.mean(vs)
            summary[metric+'_sample_sd']=statistics.stdev(vs) if len(vs)>1 else None
        summaries.append(summary)
    # Keep original seed-42 energy repetitions separate from this seed campaign.
    energy=list(previous['energy_by_phase'])
    with (RF/'all_measurements.csv').open() as f:raw=list(csv.DictReader(f))
    if len(raw)!=8 or any(r['status']!='ok' for r in raw):raise ValueError('Invalid energy campaign')
    for phase in ('training','inference'):
        rs=[r for r in raw if r['phase']==phase]
        if {int(r['seed']) for r in rs}!={43,44,45,46}:raise ValueError('Unexpected seeds')
        row=dict(method='random_forest',phase=phase,n_runs=len(rs),protocol='different_seeds_43_46_separate_session',
                 eligible_area_km2=previous['eligible_area_km2'],source=str((RF/'all_measurements.csv').relative_to(ROOT)))
        for key,col in [('cpu_wh','cpu_wh_per_execution'),('gpu_wh','gpu_wh_per_execution'),('seconds','seconds_per_execution')]:
            vs=[float(r[col]) for r in rs];row[key+'_mean']=statistics.mean(vs);row[key+'_sd']=statistics.stdev(vs)
        vs=[float(r['cpu_wh_per_execution'])+float(r['gpu_wh_per_execution']) for r in rs]
        row['cpu_gpu_wh_mean']=statistics.mean(vs);row['cpu_gpu_wh_sd']=statistics.stdev(vs)
        for component in ('cpu','gpu','cpu_gpu'):
            row[f'inference_{component}_wh_per_km2']=row[component+'_wh_mean']/previous['eligible_area_km2'] if phase=='inference' else None
        energy.append(row)
    energy_report=dict(eligible_area_km2=previous['eligible_area_km2'], energy_by_phase=energy)
    include_unet_tuning(energy_report, ROOT)
    energy=energy_report['energy_by_phase']
    comparison=[]
    for score in summaries:
        for e in energy:
            if e['method']==score['method'] and e['phase']=='inference':
                comparison.append(dict(method=score['method'],performance_n_seeds=score['n_seeds'],test_f1=score['f1_mean'],
                     test_f1_seed_sd=score['f1_sample_sd'],test_precision=score['precision_mean'],test_recall=score['recall_mean'],test_iou=score['iou_mean'],
                     energy_protocol=e['protocol'],energy_n_runs=e['n_runs'],energy_source=e['source'],
                     inference_cpu_wh=e['cpu_wh_mean'],inference_gpu_wh=e['gpu_wh_mean'],inference_cpu_gpu_wh=e['cpu_gpu_wh_mean'],
                     inference_seconds=e['seconds_mean'],inference_cpu_gpu_wh_per_km2=e['inference_cpu_gpu_wh_per_km2']))
    add_lifecycle_totals(comparison, energy_report)
    notes=[n for n in previous['notes'] if 'RF final training has one seed' not in n]
    notes+=['RF test summary now uses seeds 42–46 equally; seed 42 energy repetitions are not extra models.',
            'RF energy has two separate groups: five repetitions of seed 42 in the earlier session, and seeds 43–46 in the later session. No pooled energy mean is reported.',
            'Both RF and U-Net performance SDs are across five seeds, not confidence intervals. No seed selected by test scores. Manual validation remains separate.']
    out=BASE/('comparison_rf5_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    for name,rows in [('per_model.csv',results),('test_summary.csv',summaries),('energy_by_phase.csv',energy),('comparison.csv',comparison)]:
        write_table(out/name, rows)
    report=dict(previous_comparison=str(PREVIOUS.relative_to(ROOT)),previous_test=str(TEST.relative_to(ROOT)),
                additional_rf_source=str(RF.relative_to(ROOT)),reference=prior_test['reference'],split='test',
                labels_sha256=prior_test['labels_sha256'],split_sha256=prior_test['split_sha256'],
                configuration_frozen=True,no_model_selection_on_test=True,eligible_area_km2=previous['eligible_area_km2'],
                results=results,summaries=summaries,comparison=comparison,energy_by_phase=energy,unet_tuning=energy_report['unet_tuning'],notes=notes)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Saved:',out)
    print(json.dumps(summaries,indent=2))
    print('RF per seed:',[(r['seed'],r['f1']) for r in results if r['method']=='random_forest'])


if __name__=='__main__':main()
