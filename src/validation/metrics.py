"""
metrics.py  (SilvaScan, task P3-01)

Computes precision, recall, F1, IoU and the confusion matrix for the
"clear-cut" class (1) on one split (train / val / test) defined in
config/split_blocks.csv.

Rules from contract.yaml that it follows:
  - pixels labelled 255 are excluded from EVERY metric;
  - only the blocks of the requested split are evaluated;
  - predictions use 1 = clear-cut, 0 = not clear-cut, 255 = invalid.

Usage (from the repository root):
    python src/validation/metrics.py --pred outputs/powermetrics_20261130_062708_714505/threshold/repeat_1/predictions/pred_threshold_42.tif --split val
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

# Same convention as verify_rasters.py: this file is at ROOT/src/validation/metrics.py
ROOT_DIR = Path(__file__).resolve().parents[2]

LABELS_PATH = ROOT_DIR / "data" / "labels" / "silvascan_label_2020_2024_min05ha.tif"
SPLIT_CSV = ROOT_DIR / "config" / "split_blocks.csv"
BLOCK_PX = 200
IGNORE = 255

# ---------------------------------------------------------------------------
# 1. Mask of a split
# ---------------------------------------------------------------------------
def split_mask(shape, split, split_csv=SPLIT_CSV, block_px=BLOCK_PX):
    """Boolean array (height, width): True inside the blocks of the split."""
    blocks = pd.read_csv(split_csv)
    blocks = blocks[blocks["split"] == split]
    if blocks.empty:
        raise ValueError(f"No block with split='{split}' in {split_csv}")

    mask = np.zeros(shape, dtype=bool)
    for r, c in zip(blocks["row"], blocks["col"]):
        # slicing stops at the raster edge by itself (edge blocks are smaller)
        mask[r:r + block_px, c:c + block_px] = True
    return mask


# ---------------------------------------------------------------------------
# 2. Confusion matrix
# ---------------------------------------------------------------------------
def confusion_counts(y_true, y_pred, region=None):
    """
    Counts TP, FP, FN, TN for the clear-cut class (1).
    Excludes pixels where the label OR the prediction is 255, and pixels outside 'region'.
    Also returns how many pixels with a valid label have an invalid prediction (255),
    to show whether a method does not cover the whole area.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Different shapes: labels {y_true.shape} vs prediction {y_pred.shape}")
    if region is None:
        region = np.ones(y_true.shape, dtype=bool)

    label_ok = (y_true != IGNORE) & region
    valid = label_ok & (y_pred != IGNORE)

    t = y_true[valid] == 1
    p = y_pred[valid] == 1

    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    pred_invalid = int(np.sum(label_ok & (y_pred == IGNORE)))
    return tp, fp, fn, tn, pred_invalid


def _safe_div(a, b):
    return float(a / b) if b > 0 else float("nan")


def metrics_from_counts(tp, fp, fn, tn):
    """Formulas for the positive class (clear-cut)."""
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        # sklearn format: [[TN, FP], [FN, TP]], rows = reference, columns = predicted
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pixels_evaluated": tp + fp + fn + tn,
    }
# ---------------------------------------------------------------------------
# 3. Main function
# ---------------------------------------------------------------------------
def evaluate_arrays(y_true, y_pred, split, split_csv=SPLIT_CSV, block_px=BLOCK_PX):
    region = split_mask(y_true.shape, split, split_csv, block_px)
    tp, fp, fn, tn, pred_invalid = confusion_counts(y_true, y_pred, region)
    out = metrics_from_counts(tp, fp, fn, tn)
    out["split"] = split
    out["n_label_valid_but_pred_invalid"] = pred_invalid
    return out


def evaluate(pred_path, split, labels_path=LABELS_PATH, split_csv=SPLIT_CSV):
    """Reads the rasters from disk, checks that they share one grid, then computes the metrics."""
    import rasterio  # late import, so the rest of the file can be tested without rasterio

    with rasterio.open(labels_path) as lab, rasterio.open(pred_path) as pred:
        if lab.crs != pred.crs or lab.transform != pred.transform or lab.shape != pred.shape:
            raise ValueError("The prediction is not on the same grid as the labels (CRS/transform/size).")
        y_true = lab.read(1)
        y_pred = pred.read(1)

    return evaluate_arrays(y_true, y_pred, split, split_csv)


# ---------------------------------------------------------------------------
# 4. Command line
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Clear-cut metrics on one split")
    ap.add_argument("--pred", required=True, help="uint8 GeoTIFF with the prediction")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--json", help="optional: save the result to a JSON file")
    args = ap.parse_args()

    if args.split == "test":
        print("WARNING: the test blocks are used ONCE, for the final evaluation.\n")

    res = evaluate(args.pred, args.split)

    print(f"Split: {res['split']}  |  pixels evaluated: {res['n_pixels_evaluated']:,}")
    print(f"Precision: {res['precision']:.4f}")
    print(f"Recall:    {res['recall']:.4f}")
    print(f"F1:        {res['f1']:.4f}")
    print(f"IoU:       {res['iou']:.4f}")
    print(f"Accuracy:  {res['accuracy']:.4f}  (misleading: the classes are imbalanced)")
    (tn, fp), (fn, tp) = res["confusion_matrix"]
    print("\nConfusion matrix (row = reference, column = predicted)")
    print(f"              pred 0      pred 1")
    print(f"ref 0    {tn:>12,} {fp:>11,}")
    print(f"ref 1    {fn:>12,} {tp:>11,}")
    if res["n_label_valid_but_pred_invalid"] > 0:
        print(f"\nWarning: {res['n_label_valid_but_pred_invalid']:,} pixels with a valid label "
              f"have prediction 255 (not counted in the metrics).")

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
        print(f"\nSaved to {args.json}")


if __name__ == "__main__":
    main()
