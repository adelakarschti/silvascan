"""Regression: search cost must survive export and must not be averaged away."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from energy_comparison import include_unet_tuning
from update_unet_energy_comparison import main, PREVIOUS


class EnergyComparisonTests(unittest.TestCase):
    def test_export_includes_complete_search_and_keeps_scores(self):
        previous = json.loads(PREVIOUS.read_text())
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                main(directory)
            report = json.loads((Path(directory) / 'report.json').read_text())
            with (Path(directory) / 'comparison.csv').open() as file:
                rows = {r['method']: r for r in csv.DictReader(file)}
            self.assertEqual(report['results'], previous['results'])
            self.assertEqual(report['summaries'], previous['summaries'])
            expected = 0.0
            for number in range(1, 5):
                path = ROOT / 'outputs' / f'unet_tuning_trial{number:02d}_seed42/energy/power_metrics.csv'
                with path.open() as file:
                    trial = next(csv.DictReader(file))
                expected += float(trial['cpu_energy_wh']) + float(trial['gpu_energy_wh'])
            self.assertAlmostEqual(float(rows['unet']['tuning_cpu_gpu_wh']), expected)
            self.assertAlmostEqual(expected, 0.4662297148105552)
            self.assertGreater(float(rows['unet']['total_cpu_gpu_wh']), float(rows['random_forest']['total_cpu_gpu_wh']))
            for row in rows.values():
                self.assertAlmostEqual(float(row['total_cpu_gpu_wh']), sum(float(row[phase + '_cpu_gpu_wh']) for phase in ('tuning', 'training', 'inference')))
            self.assertEqual(float(rows['threshold']['training_cpu_gpu_wh']), 0.0)
            include_unet_tuning(report, ROOT)
            tuning_rows = [r for r in report['energy_by_phase'] if (r['method'], r['phase']) == ('unet', 'tuning')]
            self.assertEqual(len(tuning_rows), 1)
            self.assertEqual(tuning_rows[0]['n_runs'], 1)
            self.assertEqual(tuning_rows[0]['n_trials'], 4)
            self.assertIsNone(tuning_rows[0]['cpu_gpu_wh_sd'])
            self.assertAlmostEqual(tuning_rows[0]['cpu_gpu_wh_total'], expected)
            with (Path(directory) / 'energy_by_phase.csv').open() as file:
                saved = [r for r in csv.DictReader(file) if (r['method'], r['phase']) == ('unet', 'tuning')][0]
            self.assertAlmostEqual(float(saved['cpu_gpu_wh_total']), expected)
            self.assertEqual(saved['cpu_gpu_wh_mean'], '')

    def test_invalid_or_missing_trial_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'outputs/unet_tuning_trial01_seed42/energy/power_metrics.csv'
            path.parent.mkdir(parents=True)
            source = ROOT / path.relative_to(root)
            path.write_text(source.read_text().replace(',ok,', ',error,'))
            with self.assertRaises(ValueError):
                include_unet_tuning(dict(energy_by_phase=[], eligible_area_km2=1), root)
            path.write_text(source.read_text())
            with self.assertRaises(FileNotFoundError):
                include_unet_tuning(dict(energy_by_phase=[], eligible_area_km2=1), root)


if __name__ == '__main__':
    unittest.main()
