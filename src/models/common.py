"""Încărcare date, măști și salvare predicții, comune pentru toate metodele."""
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
SPLIT_CSV = CONFIG / "split_blocks.csv"   # coloane: row, col, split

BLOCK = 200        # mărimea blocului în pixeli (blocuri de 200 px = 2 km)
IGNORE = 255       # valoarea "ignorat" din raster-ul de etichete
SPLIT_CODES = {"train": 1, "val": 2, "test": 3}

# Ordinea benzilor din exportul GEE (vezi config/contract.yaml)
_BASE = ["B2", "B3", "B4", "B8", "B11", "B12", "NBR", "NDVI"]
BAND_NAMES = [f"{b}_pre" for b in _BASE] + [f"{b}_post" for b in _BASE] + ["dNBR"]


def load_data():
    """Întoarce X (H, W, 17) float32, y (H, W) uint8 și profilul rasterului."""
    with rasterio.open(FEATURES_TIF) as f, rasterio.open(LABEL_TIF) as l:
        assert f.count == len(BAND_NAMES), f"Aștept {len(BAND_NAMES)} benzi, am {f.count}"
        assert (f.height, f.width) == (l.height, l.width), "Formă diferită"
        assert f.transform == l.transform and f.crs == l.crs, "Grilă sau CRS diferit"
        X = np.moveaxis(f.read().astype("float32"), 0, -1)
        y = l.read(1)
        profile = f.profile
    return X, y, profile


def valid_mask(X, y):
    """Pixeli utilizabili: toate benzile finite și etichetă 0 sau 1."""
    return np.isfinite(X).all(axis=-1) & np.isin(y, [0, 1])


def split_raster(shape):
    """Raster (H, W) uint8: 0 = în afara împărțirii, 1 = train, 2 = val, 3 = test."""
    out = np.zeros(shape, dtype="uint8")
    for r in pd.read_csv(SPLIT_CSV).itertuples():
        out[r.row:r.row + BLOCK,
            r.col:r.col + BLOCK] = SPLIT_CODES[r.split]
    return out


def get_samples(X, y, split, bands=None):
    """Pixelii valizi dintr-un split, ca matrice (n, n_benzi) și vector de etichete."""
    idx = [BAND_NAMES.index(b) for b in bands] if bands else list(range(len(BAND_NAMES)))
    mask = valid_mask(X, y) & (split_raster(y.shape) == SPLIT_CODES[split])
    return X[mask][:, idx], y[mask]


def save_prediction(pred, profile, path):
    """Salvează o predicție (H, W) uint8 cu aceeași grilă și CRS ca datele."""
    profile = profile.copy()
    profile.update(count=1, dtype="uint8", nodata=IGNORE, compress="lzw")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(pred.astype("uint8"), 1)