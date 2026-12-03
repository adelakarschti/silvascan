"""Train a balanced Random Forest, select on validation, and export predictions.

Run from the project root: python -m src.models.random_forest
The test split is never scored. Model artifacts include the feature scale vector;
apply this vector to raw features before calling the saved estimator.
"""
import argparse
import json
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

from .common import (
    BAND_NAMES, IGNORE, SPLIT_CODES, load_data,
    save_prediction, split_raster, valid_mask, evaluate_pixels,
    add_run_arguments, validate_run_arguments, track_phase,
)
from .threshold import choose_threshold

# Scale reflectance only, as required by the shared data contract.
FEATURE_SCALE = np.array([
    1 / 10000 if name.split('_')[0] in {'B2', 'B3', 'B4', 'B8', 'B11', 'B12'} else 1
    for name in BAND_NAMES
], dtype='float32')
CANDIDATES = [
    {'max_depth': 12, 'min_samples_leaf': 5},
    {'max_depth': 20, 'min_samples_leaf': 5},
    {'max_depth': 20, 'min_samples_leaf': 1},
]


def balanced_indices(labels, train_mask, seed):
    """Sample equal class counts without replacement, using train pixels only."""
    flat_labels = labels.ravel()
    indices = [np.flatnonzero(train_mask.ravel() & (flat_labels == c)) for c in (0, 1)]
    count = min(map(len, indices))
    if count == 0:
        raise ValueError('Train must contain both classes.')
    rng = np.random.default_rng(seed)
    selected = np.concatenate([rng.choice(idx, count, replace=False) for idx in indices])
    rng.shuffle(selected)
    return selected


def predict_pixels(model, flat_features, indices, batch_size):
    """Predict raw feature rows in batches, applying the training scale vector."""
    result = np.empty(len(indices), dtype='uint8')
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        result[start:start + len(batch)] = model.predict(flat_features[batch] * FEATURE_SCALE)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42, help='Sampling and RF seed; split stays fixed.')
    parser.add_argument('--n-jobs', type=int, default=2, help='Parallel workers for the forest.')
    parser.add_argument('--batch-size', type=int, default=100000)
    add_run_arguments(parser)
    args = parser.parse_args()
    validate_run_arguments(parser, args)
    if args.batch_size <= 0 or args.n_jobs == 0:
        parser.error('batch-size must be positive and n-jobs must be nonzero.')

    X, y, profile = load_data()
    if not np.isin(y, [0, 1, IGNORE]).all():
        raise ValueError('Labels must be 0, 1, or 255.')
    valid = valid_mask(X, y)
    split = split_raster(y.shape)
    train = valid & (split == SPLIT_CODES['train'])
    val = valid & (split == SPLIT_CODES['val'])
    if set(np.unique(y[val])) != {0, 1}:
        raise ValueError('Validation must contain both classes.')
    flat_X = X.reshape(-1, len(BAND_NAMES))
    indices = balanced_indices(y, train, args.seed)
    train_X = flat_X[indices] * FEATURE_SCALE
    train_y = y.ravel()[indices]
    val_indices = np.flatnonzero(val.ravel())
    val_y = y.ravel()[val_indices]
    val_region = split == SPLIT_CODES['val']

    def validation_metrics(values):
        raster = np.full(y.shape, IGNORE, dtype='uint8')
        raster.ravel()[val_indices] = values
        return evaluate_pixels(y[val_region], raster[val_region])
    print(f'Train: {len(indices):,} balanced pixels; validation: {len(val_y):,} pixels.', flush=True)

    # Recompute the deterministic baseline on train; never tune it on validation.
    dnbr = X[:, :, BAND_NAMES.index('dNBR')]
    threshold, _ = choose_threshold(dnbr[train], y[train])
    baseline = validation_metrics((dnbr[val] >= threshold).astype('uint8'))
    best_model, best_score, best_index = None, -1.0, None
    trials = []
    with track_phase(args, 'random_forest', 'tuning', args.seed):
        for number, candidate in enumerate(CANDIDATES):
            model = RandomForestClassifier(
                n_estimators=200, max_features='sqrt', bootstrap=True,
                random_state=args.seed, n_jobs=args.n_jobs, **candidate,
            )
            start = perf_counter()
            model.fit(train_X, train_y)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            predicted = predict_pixels(model, flat_X, val_indices, args.batch_size)
            validation_seconds = perf_counter() - start
            metrics = validation_metrics(predicted)
            trials.append({
                'candidate': number, 'parameters': model.get_params(),
                'validation': metrics, 'fit_seconds': fit_seconds,
                'validation_prediction_seconds': validation_seconds,
            })
            print(f'Candidate {number}: {candidate}, validation F1={metrics["f1"]:.4f}', flush=True)
            # Strict comparison keeps the first candidate in an exact tie.
            if metrics['f1'] > best_score:
                best_model, best_score, best_index = model, metrics['f1'], number

    # Separate final fit on the same train sample; validation is never added.
    # This is a distinct operation, not a second accounting of tuning fits.
    with track_phase(args, 'random_forest', 'training', args.seed):
        best_model = clone(best_model)
        best_model.fit(train_X, train_y)

    model_dir = args.output_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f'random_forest_{args.seed}.joblib'
    joblib.dump({
        'model': best_model, 'band_names': BAND_NAMES,
        'feature_scale': FEATURE_SCALE, 'seed': args.seed,
    }, model_path, compress=3)

    with track_phase(args, 'random_forest', 'inference', args.seed):
        start = perf_counter()
        eligible = np.flatnonzero(valid.ravel())
        prediction = np.full(y.size, IGNORE, dtype='uint8')
        prediction[eligible] = predict_pixels(best_model, flat_X, eligible, args.batch_size)
        inference_seconds = perf_counter() - start
    prediction_path = args.output_dir / f'predictions/pred_random_forest_{args.seed}.tif'
    save_prediction(prediction.reshape(y.shape), profile, prediction_path)

    report = {
        'method': 'random_forest', 'seed': args.seed, 'split_seed': 42,
        'bands': BAND_NAMES, 'feature_scale': FEATURE_SCALE.tolist(),
        'sampling': 'equal class counts without replacement, train only',
        'train_pixels_per_class': int(len(indices) // 2),
        'validation_distribution': 'original, no balancing',
        'selection_metric': 'validation F1 for class 1',
        'tie_break': 'first candidate', 'selected_candidate': best_index,
        'refit_on_validation': False, 'test_evaluated': False,
        'prediction_mask': 'all features finite and label in {0, 1}',
        'threshold_baseline': {'threshold_selected_on_train': threshold, 'validation': baseline},
        'trials': trials, 'selected_validation': trials[best_index]['validation'],
        'inference_seconds': inference_seconds,
        'metrics_source': 'src.validation.metrics',
        'energy_tracking_requested': args.measure_energy,
        'energy_backend': args.energy_backend if args.measure_energy else None,
        'machine_label': args.machine_label, 'repeat': args.repeat,
        'energy_phases': ['tuning', 'training', 'inference'],
        'energy_note': 'Tuning includes candidate fits and validation. Training is a separate final fit. Data preparation, baseline comparison and file I/O excluded.',
        'timing_note': 'Wall time only, not energy; inference excludes raster export.',
        'versions': {name: version(name) for name in ['numpy', 'scikit-learn', 'rasterio', 'joblib']},
        'model_path': str(model_path),
        'prediction_path': str(prediction_path),
    }
    report_path = model_dir / f'random_forest_{args.seed}.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Validation F1: threshold={baseline["f1"]:.4f}, RF={best_score:.4f}', flush=True)
    print(f'Model: {model_path}\nReport: {report_path}\nPrediction: {prediction_path}')
    print('Validation was used for model selection. No test metrics were calculated.')


if __name__ == '__main__':
    main()
