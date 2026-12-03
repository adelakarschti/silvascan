"""Short system-wide CPU/GPU power diagnostic; not a model benchmark.

Run from a Terminal after `sudo -v`, using the project's Python environment.
Only powermetrics runs with sudo; Python and PyTorch run as the normal user.
"""
import csv
import json
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import torch


def parse_samples(text):
    rows = []
    for block in text.split('*** Sampled system activity')[1:]:
        elapsed = re.search(r'\(([\d.]+)ms elapsed\)', block)
        cpu = re.search(r'^CPU Power:\s*([\d.]+) mW', block, re.MULTILINE)
        gpu = re.search(r'^GPU Power:\s*([\d.]+) mW', block, re.MULTILINE)
        if not (elapsed and cpu and gpu):
            raise ValueError('Unexpected powermetrics format; inspect the saved raw log.')
        rows.append((float(elapsed[1]) / 1000, float(cpu[1]) / 1000,
                     float(gpu[1]) / 1000))
    if not rows:
        raise ValueError('No CPU/GPU power samples found; inspect the raw log.')
    return rows


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable. Run this script in your normal Mac Terminal.')
    # Fail before allocating work if the Terminal has no cached sudo credential.
    subprocess.run(['sudo', '-n', 'true'], check=True)
    root = Path(__file__).resolve().parents[1]
    out = root / 'outputs' / ('mps_power_check_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print(f'Results: {out}', flush=True)
    summaries = []
    all_rows = []
    errors = []
    stop = threading.Event()

    def workload():
        try:
            a = torch.randn(2048, 2048, device='mps')
            b = torch.randn(2048, 2048, device='mps')
            c = torch.empty_like(a)
            with torch.no_grad():
                while not stop.is_set():
                    torch.mm(a, b, out=c)
                    torch.mps.synchronize()
        except BaseException as exc:
            errors.append(str(exc))
            stop.set()

    for phase, count in [('idle', 5), ('mps_load', 20), ('recovery', 5)]:
        print(f'{phase}: approximately {count} seconds', flush=True)
        worker = None
        if phase == 'mps_load':
            worker = threading.Thread(target=workload)
            worker.start()
        try:
            result = subprocess.run(
                ['sudo', '-n', '/usr/bin/powermetrics', '--samplers',
                 'cpu_power,gpu_power', '-i', '1000', '-n', str(count)],
                capture_output=True, text=True, timeout=count + 30,
            )
        finally:
            if worker:
                stop.set()
                worker.join()
        (out / f'{phase}.txt').write_text(result.stdout + '\n' + result.stderr)
        result.check_returncode()
        if errors:
            raise RuntimeError(f'MPS workload failed: {errors}')
        rows = parse_samples(result.stdout)
        duration = sum(row[0] for row in rows)
        summary = {'phase': phase, 'samples': len(rows), 'duration_s': duration}
        for index, component in [(1, 'cpu'), (2, 'gpu')]:
            joules = sum(row[0] * row[index] for row in rows)
            summary[f'{component}_mean_w'] = joules / duration
            summary[f'{component}_energy_wh'] = joules / 3600
        summaries.append(summary)
        all_rows.extend((phase, *row) for row in rows)
        print(json.dumps(summary, indent=2), flush=True)
    with (out / 'samples.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['phase', 'interval_s', 'cpu_w', 'gpu_w'])
        writer.writerows(all_rows)
    (out / 'summary.json').write_text(json.dumps({
        'diagnostic_only': True,
        'scope': 'System-wide CPU/GPU power estimates from macOS; not process-isolated; excludes RAM and other components.',
        'torch_version': torch.__version__,
        'phases': summaries,
    }, indent=2))
    print('Done. Compare gpu_mean_w in idle and mps_load; this is not a U-Net benchmark.')


if __name__ == '__main__':
    main()
