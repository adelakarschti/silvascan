"""macOS system CPU/GPU power estimates, with raw evidence and phase boundaries.

No process attribution, RAM estimate, baseline subtraction or CodeCarbon mixing.
Boundary samples are prorated assuming constant power during each sample.
"""
import csv
import json
import re
import subprocess
import threading
import time
from pathlib import Path


class SampleParser:
    def __init__(self):
        self.current = None

    def feed(self, line, received_s):
        if line.startswith('*** Sampled system activity'):
            match = re.search(r'\(([\d.]+)ms elapsed\)', line)
            self.current = None if not match else {
                'end_s': received_s, 'interval_s': float(match[1]) / 1000,
            }
        elif self.current is not None:
            match = re.match(r'(CPU|GPU) Power:\s*([\d.]+) mW', line)
            if match:
                self.current.setdefault(match[1].lower() + '_w', float(match[2]) / 1000)
                if 'cpu_w' in self.current and 'gpu_w' in self.current:
                    row, self.current = self.current, None
                    return row  # Ignore the duplicate GPU entry in the GPU section.
        return None


def integrate(samples, start, end):
    cpu_j = gpu_j = covered = 0.0
    previous_end = start
    for row in samples:
        left = max(start, previous_end, row['end_s'] - row['interval_s'])
        right = min(end, row['end_s'])
        dt = max(0.0, right - left)
        cpu_j += dt * row['cpu_w']
        gpu_j += dt * row['gpu_w']
        covered += dt
        previous_end = max(previous_end, right)
    return {'cpu_energy_wh': cpu_j / 3600, 'gpu_energy_wh': gpu_j / 3600,
            'covered_s': covered, 'coverage_fraction': covered / (end - start)}


class PowerMetrics:
    def __init__(self, out_dir, method, phase, seed, repeat, machine_label):
        self.out = Path(out_dir)
        self.tag = f'{method}_{phase}_seed{seed}_repeat{repeat}'
        self.meta = dict(method=method, phase=phase, seed=seed, repeat=repeat,
                         machine_label=machine_label, source='powermetrics',
                         scope='system_cpu_gpu', baseline_subtracted=False)
        self.executions = 1
        self.samples = []
        self.condition = threading.Condition()
        self.reader_error = None

    def _read(self):
        parser = SampleParser()
        try:
            with (self.out / f'{self.tag}.txt').open('w') as raw:
                for line in self.process.stdout:
                    received = time.monotonic()
                    raw.write(line)
                    row = parser.feed(line, received)
                    if row:
                        with self.condition:
                            self.samples.append(row)
                            self.condition.notify_all()
        except BaseException as exc:
            self.reader_error = str(exc)
        finally:
            with self.condition:
                self.condition.notify_all()

    def _wait_sample(self, after):
        deadline = time.monotonic() + 10
        with self.condition:
            while not self.samples or self.samples[-1]['end_s'] <= after:
                if self.reader_error or self.process.poll() is not None:
                    raise RuntimeError(f'powermetrics stopped: {self.reader_error}; inspect {self.tag}.txt')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('No complete CPU/GPU sample within 10 seconds.')
                self.condition.wait(min(remaining, 0.5))

    def _stop(self):
        if self.process.poll() is None:
            # Signal only our sampler, never other user/system processes.
            stopped = subprocess.run(['sudo', '-n', '/bin/kill', '-INT', str(self.process.pid)],
                                     capture_output=True, text=True, timeout=5)
            if stopped.returncode and self.process.poll() is None:
                raise RuntimeError(f'Cannot stop sampler PID {self.process.pid}: {stopped.stderr}')
        self.process.wait(timeout=10)
        self.reader.join(timeout=5)
        self.process.stdout.close()

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / f'{self.tag}.json').exists():
            raise FileExistsError(f'Existing phase: {self.tag}; choose a fresh output directory.')
        subprocess.run(['sudo', '-n', 'true'], check=True, capture_output=True)
        self.process = subprocess.Popen(
            ['sudo', '-n', '/usr/bin/powermetrics', '--samplers', 'cpu_power,gpu_power',
             '-i', '1000', '-n', '3600', '-b', '1'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self._wait_sample(float('-inf'))
        except BaseException:
            self._stop()
            raise
        self.start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        end = time.monotonic()
        collection_error = None
        try:
            self._wait_sample(end)  # Include the sample covering the end boundary.
        except Exception as error:
            collection_error = str(error)
        finally:
            self._stop()
        result = {**self.meta, 'duration_s': end - self.start,
                  'phase_start_monotonic_s': self.start, 'phase_end_monotonic_s': end,
                  'executions': self.executions, **integrate(self.samples, self.start, end)}
        result['status'] = 'ok' if not exc_type and not collection_error and result['coverage_fraction'] >= 0.95 else 'error'
        result['error'] = str(exc) if exc_type else collection_error
        result['boundary_method'] = 'Clip sample intervals to phase; assume constant power within each sample; timestamps from header receipt.'
        for component in ('cpu', 'gpu'):
            result[f'{component}_wh_per_execution'] = result[f'{component}_energy_wh'] / self.executions
        result['seconds_per_execution'] = result['duration_s'] / self.executions
        (self.out / f'{self.tag}.json').write_text(json.dumps(result, indent=2) + '\n')
        with (self.out / f'{self.tag}_samples.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['end_s', 'interval_s', 'cpu_w', 'gpu_w'])
            writer.writeheader()
            writer.writerows(self.samples)
        csv_path = self.out / 'power_metrics.csv'
        exists = csv_path.exists()
        with csv_path.open('a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(result))
            if not exists:
                writer.writeheader()
            writer.writerow(result)
        print(f'{self.tag}: CPU={result["cpu_energy_wh"]:.6g} Wh, GPU={result["gpu_energy_wh"]:.6g} Wh; executions={self.executions}; status={result["status"]}', flush=True)
        if not exc_type and result['status'] != 'ok':
            raise RuntimeError('Invalid power measurement; inspect the saved phase JSON.')
        return False
