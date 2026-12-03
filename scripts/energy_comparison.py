"""Account for complete searches separately from repeated final model runs."""
import csv
import math


FIXED_SEED = 'fixed_seed_42_energy_repeats'


def include_unet_tuning(report, root):
    """Read all four measured trials; never average them as repeated searches."""
    trials = []
    for number in range(1, 5):
        path = root / 'outputs' / f'unet_tuning_trial{number:02d}_seed42' / 'energy/power_metrics.csv'
        with path.open() as file:
            records = list(csv.DictReader(file))
        if len(records) != 1:
            raise ValueError(f'Expected one tuning measurement: {path}')
        record = records[0]
        if (record['status'], record['method'], record['phase'], int(record['seed'])) != ('ok', 'unet', 'tuning', 42):
            raise ValueError(f'Invalid tuning measurement: {path}')
        trial = dict(trial=number, source=str(path.relative_to(root)))
        for key, column in [('cpu_wh', 'cpu_energy_wh'), ('gpu_wh', 'gpu_energy_wh'), ('seconds', 'duration_s')]:
            value = float(record[column])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {column}: {path}')
            trial[key] = value
        trials.append(trial)
    tuning = dict(method='unet', n_trials=4, protocol='cumulative_four_trial_search', trials=trials)
    for key in ('cpu_wh', 'gpu_wh', 'seconds'):
        tuning[key] = sum(trial[key] for trial in trials)
    tuning['cpu_gpu_wh'] = tuning['cpu_wh'] + tuning['gpu_wh']
    report['unet_tuning'] = tuning
    # One observed search, four distinct configurations: no search SD is available.
    row = dict(method='unet', phase='tuning', n_runs=1, n_trials=4,
               protocol=tuning['protocol'], eligible_area_km2=report['eligible_area_km2'],
               source=';'.join(trial['source'] for trial in trials))
    for key in ('cpu_wh', 'gpu_wh', 'cpu_gpu_wh', 'seconds'):
        row[key + '_total'] = tuning[key]
        row[key + '_mean'] = None
        row[key + '_sd'] = None
    report['energy_by_phase'] = [r for r in report['energy_by_phase']
                                 if (r['method'], r['phase']) != ('unet', 'tuning')] + [row]


def add_lifecycle_totals(comparison, report):
    """Add one search + one final fit + one map, keeping campaigns separate."""
    for row in comparison:
        method = row['method']
        protocol = row['energy_protocol']
        def phase_row(phase, phase_protocol):
            matches = [r for r in report['energy_by_phase']
                       if (r['method'], r['phase'], r['protocol']) == (method, phase, phase_protocol)]
            if len(matches) != 1:
                raise ValueError(f'Missing or duplicate {method}/{phase}/{phase_protocol}')
            return matches[0]
        training = None if method == 'threshold' else phase_row('training', protocol)
        tuning = report['unet_tuning'] if method == 'unet' else phase_row('tuning', FIXED_SEED)
        row['tuning_protocol'] = tuning['protocol']
        row['tuning_n_trials'] = tuning['n_trials'] if method == 'unet' else None
        row['tuning_n_searches'] = 1 if method == 'unet' else tuning['n_runs']
        for component in ('cpu', 'gpu', 'cpu_gpu'):
            key = component + '_wh'
            row['tuning_' + key] = tuning[key if method == 'unet' else key + '_mean']
            row['training_' + key] = training[key + '_mean'] if training else 0.0
            row['total_' + key] = row['tuning_' + key] + row['training_' + key] + row['inference_' + key]
        row['total_protocol'] = 'one_search_plus_one_final_training_plus_one_inference'
        # Do not invent a total SD from unpaired sessions or one U-Net search.


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
