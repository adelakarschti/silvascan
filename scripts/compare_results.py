from pathlib import Path
import csv,json,statistics
from energy_comparison import include_unet_tuning, add_lifecycle_totals, write_table
from datetime import datetime
root=Path(__file__).resolve().parents[1]; base=root/'outputs'
test=json.loads((base/'final_test_20261201_184939_350725/report.json').read_text())
report=json.loads((base/'unet_final_20261201_184333_796713/seed_42/report.json').read_text())
area=report['eligible_area_km2']
sources={'threshold':'powermetrics_20261130_062708_714505','random_forest':'powermetrics_20261130_063150_379811','unet':'unet_final_20261201_184333_796713'}
rows=[]
for method,folder in sources.items():
 with (base/folder/'all_measurements.csv').open() as f: data=list(csv.DictReader(f))
 if any(r['status']!='ok' for r in data): raise ValueError('Invalid energy record')
 for phase in sorted({r['phase'] for r in data}):
  part=[r for r in data if r['phase']==phase]
  row=dict(method=method,phase=phase,n_runs=len(part),protocol='different_seeds_42_46' if method=='unet' else 'fixed_seed_42_energy_repeats',eligible_area_km2=area,source=str((base/folder/'all_measurements.csv').relative_to(root)))
  for key,col in [('cpu_wh','cpu_wh_per_execution'),('gpu_wh','gpu_wh_per_execution'),('seconds','seconds_per_execution')]:
   vs=[float(r[col]) for r in part]
   row[key+'_mean']=statistics.mean(vs);row[key+'_sd']=statistics.stdev(vs)
  vs=[float(r['cpu_wh_per_execution'])+float(r['gpu_wh_per_execution']) for r in part]
  row['cpu_gpu_wh_mean']=statistics.mean(vs);row['cpu_gpu_wh_sd']=statistics.stdev(vs)
  row['inference_cpu_wh_per_km2']=row['cpu_wh_mean']/area if phase=='inference' else None
  row['inference_gpu_wh_per_km2']=row['gpu_wh_mean']/area if phase=='inference' else None
  row['inference_cpu_gpu_wh_per_km2']=row['cpu_gpu_wh_mean']/area if phase=='inference' else None
  rows.append(row)
energy_report=dict(eligible_area_km2=area, energy_by_phase=rows)
include_unet_tuning(energy_report, root)
rows=energy_report['energy_by_phase']
tuning=energy_report['unet_tuning']
comparison=[]
for score in test['summaries']:
 method=score['method'];e=next(r for r in rows if r['method']==method and r['phase']=='inference')
 comparison.append(dict(method=method,test_precision=score['precision_mean'],test_recall=score['recall_mean'],test_f1=score['f1_mean'],test_f1_seed_sd=score['f1_sample_sd'],test_iou=score['iou_mean'],energy_protocol=e['protocol'],inference_cpu_wh=e['cpu_wh_mean'],inference_gpu_wh=e['gpu_wh_mean'],inference_cpu_gpu_wh=e['cpu_gpu_wh_mean'],inference_seconds=e['seconds_mean'],inference_cpu_gpu_wh_per_km2=e['inference_cpu_gpu_wh_per_km2']))
add_lifecycle_totals(comparison, energy_report)
out=base/('comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
for name,table in [('energy_by_phase.csv',rows),('comparison.csv',comparison)]:
 write_table(out/name, table)
notes=['Test performance uses Hansen-derived raster labels, not manually labelled reference points.','CPU and GPU are system-wide powermetrics estimates; sum excludes RAM and other laptop components. No idle subtraction.','Inference energy uses per-execution values, including batched threshold/U-Net runs; training/tuning and inference are separate.','RF/threshold: five fixed-seed energy repetitions; U-Net final: five different seeds, one run each. SD describes different sources of variability.','RF/threshold tuning numbers are mean cost per repeated search. U-Net tuning is cumulative cost of four different trials, including pilot; not directly equivalent.','All methods use the same eligible raster area; test scores cover only test blocks.','No separate training phase exists for threshold. File loading and saving excluded from energy intervals.','RF final training has one seed; protocol completion and manual validation remain outstanding.']
(out/'report.json').write_text(json.dumps(dict(eligible_pixels=report['eligible_pixels'],eligible_area_km2=area,test_source='outputs/final_test_20261201_184939_350725/report.json',comparison=comparison,energy_by_phase=rows,unet_tuning=tuning,notes=notes),indent=2,allow_nan=False)+'\n')
print(out);print('AREA',area);print(json.dumps(comparison,indent=2));print('TUNING',tuning['cpu_gpu_wh']);print(json.dumps(rows,indent=2))
