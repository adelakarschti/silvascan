"""Shared data loading, masking, and prediction export utilities."""
from pathlib import Path
from contextlib import nullcontext
import os

import numpy as np
import rasterio

from src.validation.metrics import split_mask, confusion_counts, metrics_from_counts

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "labels"
CONFIG = ROOT / "config"

FEATURES_TIF = RAW / "silvascan_features_2019_2024.tif"
LABEL_TIF = LABELS / "silvascan_label_2020_2024_min05ha.tif"
SPLIT_CSV = CONFIG / "split_blocks.csv"   # columns: row, col, split

BLOCK = 200        # block size in pixels (200 px = 2 km)
IGNORE = 255       # ignore value in the label raster
SPLIT_CODES = {"train": 1, "val": 2, "test": 3}

# Band order in the GEE export (see config/contract.yaml)
_BASE = ["B2", "B3", "B4", "B8", "B11", "B12", "NBR", "NDVI"]
BAND_NAMES = [f"{b}_pre" for b in _BASE] + [f"{b}_post" for b in _BASE] + ["dNBR"]


def load_data():
    """Return X (H, W, 17) float32, y (H, W) uint8, and the raster profile."""
    with rasterio.open(FEATURES_TIF) as f, rasterio.open(LABEL_TIF) as l:
        assert f.count == len(BAND_NAMES), f"Expected {len(BAND_NAMES)} bands, got {f.count}"
        assert (f.height, f.width) == (l.height, l.width), "Raster dimensions do not match"
        assert f.transform == l.transform and f.crs == l.crs, "Raster grids or CRS do not match"
        X = np.moveaxis(f.read().astype("float32"), 0, -1)
        y = l.read(1)
        profile = f.profile
    return X, y, profile


def valid_mask(X, y):
    """Usable pixels: all bands are finite and the label is 0 or 1."""
    return np.isfinite(X).all(axis=-1) & np.isin(y, [0, 1])


def split_raster(shape):
    """Return an (H, W) uint8 raster: 0 = unassigned, 1 = train, 2 = val, 3 = test."""
    out = np.zeros(shape, dtype="uint8")
    for name, code in SPLIT_CODES.items():
        region = split_mask(shape, name, split_csv=SPLIT_CSV, block_px=BLOCK)
        if np.any(out[region] != 0):
            raise ValueError("Split blocks overlap.")
        out[region] = code
    return out


def get_samples(X, y, split, bands=None):
    """Return valid split pixels as an (n, n_bands) matrix and a label vector."""
    idx = [BAND_NAMES.index(b) for b in bands] if bands else list(range(len(BAND_NAMES)))
    mask = valid_mask(X, y) & (split_raster(y.shape) == SPLIT_CODES[split])
    return X[mask][:, idx], y[mask]


def save_prediction(pred, profile, path):
    """Save an (H, W) uint8 prediction using the input grid and CRS."""
    profile = profile.copy()
    profile.update(count=1, dtype="uint8", nodata=IGNORE, compress="lzw")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(pred.astype("uint8"), 1)


def evaluate_pixels(truth, prediction):
    """Delegate metric definitions and ignored-pixel handling to P3."""
    if not np.isin(truth, [0, 1, IGNORE]).all() or not np.isin(prediction, [0, 1, IGNORE]).all():
        raise ValueError("Labels and predictions must be 0, 1, or 255.")
    tp, fp, fn, tn, invalid = confusion_counts(truth, prediction)
    metrics = metrics_from_counts(tp, fp, fn, tn)
    metrics["n_label_valid_but_pred_invalid"] = invalid
    return metrics


def add_run_arguments(parser):
    """Shared options for optional P3 energy tracking and artifact location."""
    parser.add_argument("--measure-energy", action="store_true")
    parser.add_argument("--energy-backend", choices=['codecarbon', 'powermetrics'], default='codecarbon')
    parser.add_argument("--energy-batch-seconds", type=float, default=10.0,
                        help='Minimum threshold batch duration when using powermetrics (at least 10s).')
    parser.add_argument("--machine-label", default=os.environ.get("SILVASCAN_MACHINE"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")


def validate_run_arguments(parser, args):
    if args.repeat < 1:
        parser.error("repeat must be positive.")
    if not np.isfinite(args.energy_batch_seconds) or args.energy_batch_seconds < 10:
        parser.error('energy-batch-seconds must be finite and at least 10.')
    if args.measure_energy and (not args.machine_label or args.machine_label == "UNSET"):
        parser.error("Energy tracking requires --machine-label or SILVASCAN_MACHINE.")


def track_phase(args, method, phase, seed):
    """Choose an explicit source; never mix powermetrics with CodeCarbon totals."""
    if not args.measure_energy:
        return nullcontext()
    if args.energy_backend == 'powermetrics':
        from src.validation.power_metrics import PowerMetrics
        return PowerMetrics(args.output_dir / 'energy', method, phase, seed,
                            args.repeat, args.machine_label)
    from src.validation.energy import energy
    return energy(
        f"{method}_{phase}", method=method, phase=phase, seed=seed,
        repeat=args.repeat, machine_label=args.machine_label,
        out_csv=args.output_dir / "energy/energy_log.csv",
    )
