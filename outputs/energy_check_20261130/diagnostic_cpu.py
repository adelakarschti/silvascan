import os, sys, time, json, platform
from pathlib import Path
os.environ['SILVASCAN_CC_LOG'] = 'info'
sys.path.insert(0, '/Users/adela/silvascan')
import numpy as np
from src.validation.energy import energy
out = Path('/Users/adela/silvascan/outputs/energy_check_20261130')
rng = np.random.default_rng(42)
a = rng.standard_normal((768,768), dtype=np.float32)
b = rng.standard_normal((768,768), dtype=np.float32)
c = np.empty_like(a)
print('CPU diagnostic, 60 seconds, no model training', flush=True)
with energy('diagnostic_cpu_60s', phase='training', machine_label='Adela Mac - diagnostic', out_csv=out/'energy_log.csv') as tracker:
    start = time.monotonic()
    count = 0
    while time.monotonic() - start < 60:
        np.matmul(a,b,out=c)
        count += 1
    print('Workload finished:', count, 'matrix products', flush=True)
conf = getattr(tracker,'_conf',{})
report = {'diagnostic_only':True, 'workload':'60s NumPy CPU matrix multiplication', 'iterations':count, 'platform':platform.platform(), 'configuration': {k:v for k,v in conf.items() if any(s in k for s in ('cpu','gpu','ram','tracking','power'))}, 'hardware':[{'class':type(h).__name__, 'mode':str(getattr(h,'_mode',getattr(h,'mode','unknown')))} for h in getattr(tracker,'_hardware',[])]}
(out/'diagnostic.json').write_text(json.dumps(report,indent=2,default=str))
print(json.dumps(report,indent=2,default=str), flush=True)
print((out/'energy_log.csv').read_text(),flush=True)
