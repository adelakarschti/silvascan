"""Check energy units, boundary accounting, missing GPU data and sampler lifecycle."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from src.validation.power_metrics import PowerMetrics, SampleParser, integrate


class PowerTests(unittest.TestCase):
    def test_separate_components_and_duplicate_gpu(self):
        parser = SampleParser()
        self.assertIsNone(parser.feed('*** Sampled system activity (1000ms elapsed) ***', 2))
        self.assertIsNone(parser.feed('CPU Power: 1000 mW', 2))
        row = parser.feed('GPU Power: 2000 mW', 2)
        self.assertEqual(row, dict(end_s=2, interval_s=1, cpu_w=1, gpu_w=2))
        self.assertIsNone(parser.feed('GPU Power: 9999 mW', 2))

    def test_missing_gpu_not_zero(self):
        parser = SampleParser()
        parser.feed('*** Sampled system activity (1000ms elapsed) ***', 2)
        self.assertIsNone(parser.feed('CPU Power: 1000 mW', 2))
        self.assertIsNone(parser.feed('*** Sampled system activity (1000ms elapsed) ***', 3))

    def test_boundary_clipping_units_and_coverage(self):
        samples = [dict(end_s=1, interval_s=1, cpu_w=10, gpu_w=20),
                   dict(end_s=2, interval_s=1, cpu_w=30, gpu_w=40)]
        result = integrate(samples, 0.5, 1.5)
        self.assertAlmostEqual(result['cpu_energy_wh'], 20 / 3600)
        self.assertAlmostEqual(result['gpu_energy_wh'], 30 / 3600)
        self.assertEqual(result['coverage_fraction'], 1)
        self.assertEqual(integrate(samples[:1], 0.5, 1.5)['coverage_fraction'], 0.5)

    def test_sampler_lifecycle_and_output_without_admin(self):
        real_popen = subprocess.Popen
        # Report actual elapsed time, as powermetrics does. Include delayed
        # wakeups so coverage cannot depend on sleep returning in exactly 100ms.
        child_code = '''import time
previous = time.monotonic()
for i in range(100):
 time.sleep(.1 + .03 * (i % 2))
 now = time.monotonic()
 elapsed_ms = (now - previous) * 1000
 previous = now
 print(f'*** Sampled system activity ({elapsed_ms:.6f}ms elapsed) ***', flush=True)
 print('CPU Power: 1000 mW', flush=True)
 print('GPU Power: 2000 mW', flush=True)
'''

        def launch(*args, **kwargs):
            return real_popen([sys.executable, '-u', '-c', child_code], **kwargs)

        def command(args, **kwargs):
            if '/bin/kill' in args:
                os.kill(int(args[-1]), signal.SIGINT)
            return subprocess.CompletedProcess(args, 0, '', '')

        with tempfile.TemporaryDirectory() as folder, \
                patch('src.validation.power_metrics.subprocess.Popen', side_effect=launch), \
                patch('src.validation.power_metrics.subprocess.run', side_effect=command):
            tracker = PowerMetrics(folder, 'threshold', 'inference', 42, 1, 'test')
            with tracker:
                time.sleep(.35)
                tracker.executions = 7
            self.assertIsNotNone(tracker.process.poll())
            self.assertFalse(tracker.reader.is_alive())
            report = json.loads(next(Path(folder).glob('*.json')).read_text())
            self.assertEqual(report['status'], 'ok')
            self.assertAlmostEqual(report['gpu_energy_wh'], report['cpu_energy_wh'] * 2)
            self.assertAlmostEqual(report['cpu_wh_per_execution'], report['cpu_energy_wh'] / 7)
            with (Path(folder) / 'power_metrics.csv').open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)


if __name__ == '__main__':
    unittest.main()
