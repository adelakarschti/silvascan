"""Select the dNBR threshold on train and export predictions on the shared grid.

Run from the project root: python -m src.models.threshold
"""
import argparse
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import precision_recall_curve

from .common import (
    BAND_NAMES, IGNORE, SPLIT_CODES,
    load_data, save_prediction, split_raster, valid_mask, evaluate_pixels,
    add_run_arguments, validate_run_arguments, track_phase,
)


def choose_threshold(dnbr, labels):
    """Maximize class 1 F1; break ties by choosing the lowest threshold."""
    if dnbr.size == 0 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Train must contain pixels from both classes: 0 and 1.")
    if not np.isfinite(dnbr).all():
        raise ValueError("Training dNBR values must be finite.")

    # Thresholds are the distinct training values in ascending order.
    precision, recall, thresholds = precision_recall_curve(labels, dnbr)
    # The last curve point has no associated threshold.
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = int(np.argmax(f1))
    threshold = float(thresholds[best])
    # The efficient candidate search stays here; P3 owns the reported metric.
    metrics = evaluate_pixels(labels, (dnbr >= threshold).astype("uint8"))
    return threshold, metrics["f1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    args = parser.parse_args()
    validate_run_arguments(parser, args)
    X, y, profile = load_data()
    if not np.isin(y, [0, 1, IGNORE]).all():
        raise ValueError("Labels must be 0, 1, or 255.")
    valid = valid_mask(X, y)
    split = split_raster(y.shape)
    train = valid & (split == SPLIT_CODES["train"])
    dnbr = X[:, :, BAND_NAMES.index("dNBR")]

    batch_seconds = args.energy_batch_seconds if args.measure_energy and args.energy_backend == 'powermetrics' else 0

    def run_batch(phase, operation):
        with track_phase(args, 'threshold', phase, 42) as measurement:
            start = perf_counter()
            executions = 0
            while True:
                result = operation()
                executions += 1
                if perf_counter() - start >= batch_seconds:
                    break
            if args.measure_energy and args.energy_backend == 'powermetrics':
                measurement.executions = executions
        return result

    threshold, train_f1 = run_batch('tuning', lambda: choose_threshold(dnbr[train], y[train]))

    # Run inference on all eligible pixels, including those outside train blocks.
    # Labels are used here only to define the eligibility mask.
    def infer():
        prediction = np.full(y.shape, IGNORE, dtype="uint8")
        prediction[valid] = (dnbr[valid] >= threshold).astype("uint8")
        return prediction
    prediction = run_batch('inference', infer)
    prediction_path = args.output_dir / "predictions/pred_threshold_42.tif"
    save_prediction(prediction, profile, prediction_path)

    # 42 identifies the existing split; the threshold method is deterministic.
    metadata = {
        "method": "threshold", "split_seed": 42,
        "band": "dNBR", "rule": "dNBR >= threshold",
        "threshold": threshold,
        "selection_split": "train", "selection_metric": "F1_class_1",
        "candidate_thresholds": "all distinct train dNBR values",
        "tie_break": "lowest threshold",
        "train_f1_for_selection_only": train_f1,
        "train_pixels": int(train.sum()),
        "train_positive_pixels": int((y[train] == 1).sum()),
        "prediction_mask": "all features finite and label in {0, 1}",
        "test_evaluated": False,
        "validation": evaluate_pixels(y[split == SPLIT_CODES["val"]], prediction[split == SPLIT_CODES["val"]]),
        "metrics_source": "src.validation.metrics",
        "energy_tracking_requested": args.measure_energy,
        "energy_backend": args.energy_backend if args.measure_energy else None,
        "energy_batch_seconds": batch_seconds,
        "machine_label": args.machine_label, "repeat": args.repeat,
        "energy_phases": ["tuning", "inference"],
        "energy_note": "Threshold fitting is tuning; no separate training phase. I/O excluded.",
    }
    metadata_path = args.output_dir / "models/threshold_42.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"dNBR threshold: {threshold:.8f}")
    print(f"Train F1 (used for selection, not independent evaluation): {train_f1:.4f}")
    print(f"Prediction: {prediction_path}")
    print(f"Configuration: {metadata_path}")
    print("No test metrics were calculated.")


if __name__ == "__main__":
    main()
