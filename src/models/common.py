"""Shared data loading, masking, and prediction export utilities."""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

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
    for r in pd.read_csv(SPLIT_CSV).itertuples():
        out[r.row:r.row + BLOCK,
            r.col:r.col + BLOCK] = SPLIT_CODES[r.split]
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