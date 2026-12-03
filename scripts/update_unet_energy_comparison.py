"""Append fixed-seed U-Net energy results without pooling different campaigns."""
from pathlib import Path
from datetime import datetime
import csv
import json
import statistics

from energy_comparison import include_unet_tuning, add_lifecycle_totals, write_table

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs'
PREVIOUS=BASE/'comparison_rf5_20261201_191007_781888/report.json'
CAMPAIGN=BASE/'unet_energy_repeats_20261201_191300_305932'


def main(output_dir=None):
    report=json.loads(PREVIOUS.read_text())
    manifest=json.loads((CAMPAIGN/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['seeds']!=[42] or manifest['repeat_per_seed']!=5:
        raise ValueError('Unexpected or incomplete fixed-seed campaign')
    with (CAMPAIGN/'all_measurements.csv').open() as file: raw=list(csv.DictReader(file))
    if len(raw)!=10 or any(r['status']!='ok' or int(r['seed'])!=42 for r in raw):
        raise ValueError('Invalid measurements')
    area=report['eligible_area_km2']
    for phase in ('training','inference'):
        rs=[r for r in raw if r['phase']==phase]
        if sorted(int(r['repeat']) for r in rs)!=[1,2,3,4,5]:raise ValueError('Missing/duplicate repetition')
        row=dict(method='unet',phase=phase,n_runs=5,protocol='fixed_seed_42_energy_repeats',
                 eligible_area_km2=area,source=str((CAMPAIGN/'all_measurements.csv').relative_to(ROOT)))
        for key,col in [('cpu_wh','cpu_wh_per_execution'),('gpu_wh','gpu_wh_per_execution'),('seconds','seconds_per_execution')]:
            values=[float(r[col]) for r in rs]
            row[key+'_mean']=statistics.mean(values);row[key+'_sd']=statistics.stdev(values)
        values=[float(r['cpu_wh_per_execution'])+float(r['gpu_wh_per_execution']) for r in rs]
        row['cpu_gpu_wh_mean']=statistics.mean(values);row['cpu_gpu_wh_sd']=statistics.stdev(values)
        for component in ('cpu','gpu','cpu_gpu'):
            row[f'inference_{component}_wh_per_km2']=row[component+'_wh_mean']/area if phase=='inference' else None
        report['energy_by_phase'].append(row)
    include_unet_tuning(report, ROOT)
    comparison=[]
    for score in report['summaries']:
        for e in report['energy_by_phase']:
            if e['method']!=score['method'] or e['phase']!='inference':continue
            comparison.append(dict(method=score['method'],performance_n_seeds=score['n_seeds'],
              test_f1=score['f1_mean'],test_f1_seed_sd=score['f1_sample_sd'],
              test_precision=score['precision_mean'],test_recall=score['recall_mean'],test_iou=score['iou_mean'],
              energy_protocol=e['protocol'],energy_n_runs=e['n_runs'],energy_source=e['source'],
              inference_cpu_wh=e['cpu_wh_mean'],inference_gpu_wh=e['gpu_wh_mean'],
              inference_cpu_gpu_wh=e['cpu_gpu_wh_mean'],inference_cpu_gpu_wh_sd=e['cpu_gpu_wh_sd'],
              inference_seconds=e['seconds_mean'],inference_cpu_gpu_wh_per_km2=e['inference_cpu_gpu_wh_per_km2']))
    add_lifecycle_totals(comparison, report)
    primary=[r for r in comparison if r['energy_protocol']=='fixed_seed_42_energy_repeats']
    assert len(primary)==3 and {r['method'] for r in primary}=={'threshold','random_forest','unet'}
    report['comparison']=comparison
    report['fixed_seed_energy_comparison']=primary
    report['previous_comparison']=str(PREVIOUS.relative_to(ROOT))
    report['additional_unet_energy_source']=str(CAMPAIGN.relative_to(ROOT))
    report['notes']=[
      'Performance uses unchanged Hansen-labelled test scores: RF/U-Net five seeds; threshold deterministic. Manual reference validation is separate.',
      'Primary energy table uses five fixed-seed-42 repetitions per method. Performance and energy sample populations are explicitly distinct.',
      'Fixed-seed SD measures within-session repeatability, not total measurement uncertainty. RF inference: 0.024571 Wh (CV 0.68%) versus 0.016540 Wh in the other campaign (-32.7%); U-Net: 0.002058 versus 0.001510 Wh (-26.6%). Sessions and seed populations both changed, so session effects cannot be isolated and total uncertainty is not quantified.',
      'All seed-variability energy campaigns remain separate; no pooling with fixed-seed repetitions.',
      'CPU/GPU are system-wide powermetrics estimates, not whole-laptop electrical consumption; sum excludes RAM/other components and includes background processes. No idle subtraction: longer intervals accumulate more baseline energy. Loading and saving excluded.',
      'RF used n_jobs=2 (two parallel workers, not reserved physical cores). Runtime and energy are conditional on this setting; other worker counts were not benchmarked.',
      'Inference uses per-execution batch-normalized energy on the same eligible area. Test scores use test blocks only.',
      'Energy SD is across measured runs; performance SD is across seeds. Neither is a spatial confidence interval.',
      'U-Net tuning sums all four measured trials (one observed search, no SD); RF/threshold tuning values are means of five complete searches.',
      'Total energy is one search + mean final training + mean single-map inference. Threshold has no training. Search budgets differ; no total SD is inferred.',
      'No retraining, new test scoring, or model selection was performed for this update.'
    ]
    out=Path(output_dir) if output_dir is not None else BASE/('comparison_fixedseed_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=output_dir is not None)
    tables={'comparison.csv':primary,'all_campaigns.csv':comparison,'energy_by_phase.csv':report['energy_by_phase'],
            'test_summary.csv':report['summaries'],'per_model.csv':report['results']}
    for name,rows in tables.items():
        write_table(out/name, rows)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    # Verify saved principal table has the intended populations and finite numbers.
    with (out/'comparison.csv').open() as file: saved=list(csv.DictReader(file))
    assert len(saved)==3 and all(int(r['energy_n_runs'])==5 for r in saved)
    print(out)
    print(json.dumps(primary,indent=2))


if __name__=='__main__':main()
