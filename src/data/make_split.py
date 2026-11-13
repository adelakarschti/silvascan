# Splits the label raster into 2 km blocks and assigns each block to train / val / test.
# Run from the project root: python3 src/data/make_split.py
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT_DIR = Path(__file__).resolve().parents[2]

# use the file name of your v2 label (the one verify_rasters.py reads)
LABEL_PATH = ROOT_DIR / "data" / "labels" / "silvascan_label_2020_2024_min05ha.tif"
OUT_CSV = ROOT_DIR / "config" / "split_blocks.csv"
OUT_GEOJSON = ROOT_DIR / "config" / "split_blocks.geojson"

# keep these in sync with config/contract.yaml
BLOCK_PX = 200        # 200 px x 10 m = 2 km blocks
SEED = 42
FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
MIN_VALID = 0.2       # keep a block only if >= 20% of its pixels are labelled (0 or 1)
N_STRATA = 3          # blocks grouped by how many clear-cut pixels they contain


def build_blocks(lab, transform):
    """One row per full block with its coordinates and pixel counts."""
    height, width = lab.shape
    rows = []
    for r in range(0, height - BLOCK_PX + 1, BLOCK_PX):
        for c in range(0, width - BLOCK_PX + 1, BLOCK_PX):
            blk = lab[r:r + BLOCK_PX, c:c + BLOCK_PX]
            n_clear = int((blk == 1).sum())
            n_stable = int((blk == 0).sum())
            valid_frac = (n_clear + n_stable) / blk.size
            if valid_frac < MIN_VALID:
                continue
            x_min, y_max = transform * (c, r)
            x_max, y_min = transform * (c + BLOCK_PX, r + BLOCK_PX)
            rows.append({
                "row": r, "col": c,
                "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max,
                "n_clear": n_clear, "n_stable": n_stable,
                "n_ignore": blk.size - n_clear - n_stable,
                "valid_frac": round(valid_frac, 3),
            })
    df = pd.DataFrame(rows)
    df.insert(0, "block_id", range(len(df)))
    return df


def assign_split(df):
    """Stratified random assignment: every stratum is split 60/20/20."""
    rng = np.random.default_rng(SEED)
    df["stratum"] = pd.qcut(df["n_clear"].rank(method="first"), N_STRATA, labels=False)
    df["split"] = ""
    for _, g in df.groupby("stratum"):
        idx = rng.permutation(g.index.to_numpy())
        n_train = round(len(idx) * FRACTIONS["train"])
        n_val = round(len(idx) * FRACTIONS["val"])
        df.loc[idx[:n_train], "split"] = "train"
        df.loc[idx[n_train:n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val:], "split"] = "test"
    return df


def summarize(df):
    s = df.groupby("split").agg(
        blocks=("block_id", "count"),
        clearcut_px=("n_clear", "sum"),
        stable_px=("n_stable", "sum"),
    )
    s["clearcut_share_of_labelled_%"] = (100 * s["clearcut_px"] / (s["clearcut_px"] + s["stable_px"])).round(2)
    s["share_of_all_clearcut_%"] = (100 * s["clearcut_px"] / s["clearcut_px"].sum()).round(1)
    print(s)
    print("\nBlocks kept:", len(df))
    if (s["share_of_all_clearcut_%"] < 10).any():
        print("WARNING: one split has less than 10% of all clear-cut pixels. "
              "Try another SEED or a different BLOCK_PX.")


def main():
    with rasterio.open(LABEL_PATH) as src:
        lab = src.read(1)
        transform = src.transform
        crs = src.crs

    values = set(np.unique(lab).tolist())
    assert values <= {0, 1, 255}, f"Unexpected label values: {values}"

    df = build_blocks(lab, transform)
    df = assign_split(df)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}\n")
    summarize(df)

    # optional: block polygons for QGIS (needs: pip install geopandas)
    try:
        import geopandas as gpd
        from shapely.geometry import box
        geoms = [box(r.x_min, r.y_min, r.x_max, r.y_max) for r in df.itertuples()]
        gpd.GeoDataFrame(df, geometry=geoms, crs=crs).to_file(OUT_GEOJSON, driver="GeoJSON")
        print(f"\nSaved {OUT_GEOJSON}")
    except ImportError:
        print("\n(geopandas not installed, skipped GeoJSON for QGIS)")


if __name__ == "__main__":
    main()