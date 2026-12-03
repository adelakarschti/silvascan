"""Run threshold first, then RF, saving separate system CPU/GPU power estimates.

Run from Terminal as normal user: sudo -v; .venv/bin/python scripts/measure_simple_models.py
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['threshold', 'random_forest', 'both'], default='both')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--machine-label', default='Adela Apple M2 Max 32GB')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    # A password prompt belongs in the user's Terminal, before any work starts.
    subprocess.run(['sudo', '-v'], check=True)
    root = Path(__file__).resolve().parents[1]
    out = root / 'outputs' / ('powermetrics_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    methods = ['threshold', 'random_forest'] if args.method == 'both' else [args.method]
    manifest = {'source': 'powermetrics', 'scope': 'system-wide CPU and GPU separately',
                'not_included': 'RAM, other laptop components; no baseline subtraction',
                'platform': platform.platform(), 'methods': methods, 'repeats': args.repeats,
                'python': sys.version, 'versions': {name: version(name) for name in ['numpy', 'scikit-learn', 'rasterio']},
                'seed': 42, 'rf_n_jobs': 2, 'threshold_min_batch_s': 10,
                'machine_label': args.machine_label, 'status': 'running'}
    manifest_path = out / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'Results: {out}', flush=True)
    try:
        for method in methods:
            for repeat in range(1, args.repeats + 1):
                subprocess.run(['sudo', '-v'], check=True)
                destination = out / method / f'repeat_{repeat}'
                print(f'\n{method}: repeat {repeat}/{args.repeats}', flush=True)
                command = [sys.executable, '-u', '-m', f'src.models.{method}',
                           '--measure-energy', '--energy-backend', 'powermetrics',
                           '--machine-label', args.machine_label, '--repeat', str(repeat),
                           '--output-dir', str(destination)]
                destination.mkdir(parents=True)
                with (destination / 'run.log').open('w') as log:
                    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True)
                    try:
                        for line in process.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                            log.flush()
                        if process.wait():
                            raise RuntimeError(f'{method} failed; see {destination / "run.log"}')
                    finally:
                        process.stdout.close()
                        if process.poll() is None:
                            # Ctrl-C reaches both processes in the Terminal group.
                            # Allow the model's context manager to stop its sampler.
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                process.terminate()
                                process.wait(timeout=5)
        rows = []
        for path in sorted(out.glob('*/repeat_*/energy/power_metrics.csv')):
            with path.open() as file:
                rows.extend(csv.DictReader(file))
        with (out / 'all_measurements.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest['status'] = 'complete'
    except BaseException:
        manifest['status'] = 'incomplete'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'\nDone: {out / "all_measurements.csv"}', flush=True)


if __name__ == '__main__':
    main()
