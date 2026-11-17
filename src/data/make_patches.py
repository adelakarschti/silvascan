"""
make_patches.py - cut 128x128 patches for the U-Net from the blocks listed in config/split_blocks.csv

What it does:
  1. Reads config/split_blocks.csv (which block is train / val / test).
  2. For each 200x200 px block, reads only that block's window from the rasters
     (17-band features + label).
  3. Cuts PATCH x PATCH patches with step STRIDE, strictly inside the block
     (a patch never touches another block => no leakage between train/val/test).
  4. Keeps patches with >= MIN_LABELLED labelled pixels (the rest is 255 = ignored).
  5. Saves raw X_*.npy with missing values as NaN, labels, metadata and train statistics.

By default only train and val are generated. The test set is evaluated by
sliding-window prediction over the test blocks (not by patches) - see README.

Usage (from the repository root):
    python src/data/make_patches.py
    python src/data/make_patches.py --patch 64 --stride 34      # fallback setting
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/raw/silvascan_features_2019_2024.tif"
LABELS = ROOT / "data/labels/silvascan_label_2020_2024_min05ha.tif"
SPLIT_CSV = ROOT / "config/split_blocks.csv"

BLOCK_PX = 200
RES = 10.0
ORIGIN_X, ORIGIN_Y = 348510.0, 5249340.0   # top-left corner of the grid (from the contract)
IGNORE = 255


def positions(block, patch, stride):
    """Start offsets inside a block; the last one is forced to block - patch so the edge is covered."""
    pos = list(range(0, block - patch + 1, stride))
    if pos[-1] != block - patch:
        pos.append(block - patch)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--stride", type=int, default=36)
    ap.add_argument("--min-labelled", type=float, default=0.5,
                    help="minimum fraction of pixels with label != 255 in a patch")
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    choices=["train", "val", "test"])
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--split-csv", default=str(SPLIT_CSV))
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    import rasterio
    from rasterio.windows import Window

    if "test" in a.splits:
        print("WARNING: test patches requested. The test set must be used only once, at the very end!")

    out = Path(a.out_dir) if a.out_dir else ROOT / f"data/processed/patches_p{a.patch}_s{a.stride}"
    out.mkdir(parents=True, exist_ok=True)

    blocks = pd.read_csv(a.split_csv)
    pos = positions(BLOCK_PX, a.patch, a.stride)
    print(f"Positions inside a block: {pos}  ->  {len(pos)**2} candidate patches per block")

    with rasterio.open(a.features) as fs, rasterio.open(a.labels) as ls:
        # --- alignment checks (both rasters must share the same grid) ---
        assert (fs.width, fs.height) == (ls.width, ls.height), "features and labels have different dimensions"
        assert fs.transform == ls.transform, "features and labels have different transforms"
        assert fs.crs == ls.crs, "different CRS"
        assert fs.count == 17, f"expected 17 bands, got {fs.count}"
        assert abs(fs.transform.c - ORIGIN_X) < 1e-6 and abs(fs.transform.f - ORIGIN_Y) < 1e-6, \
            "grid origin differs from the contract"
        nb = fs.count
        band_names = list(fs.descriptions) if fs.descriptions else [f"b{i+1}" for i in range(nb)]

        # accumulators for normalization statistics (TRAIN blocks only, labelled pixels only)
        s1 = np.zeros(nb, np.float64)
        s2 = np.zeros(nb, np.float64)
        cnt = np.zeros(nb, np.float64)

        X = {s: [] for s in a.splits}
        Y = {s: [] for s in a.splits}
        M = {s: [] for s in a.splits}

        for b in blocks.itertuples():
            # check that the block in the CSV matches the real grid coordinates
            assert abs(b.x_min - (ORIGIN_X + b.col * RES)) < 1e-6, f"block {b.block_id}: x_min mismatch"
            assert abs(b.y_max - (ORIGIN_Y - b.row * RES)) < 1e-6, f"block {b.block_id}: y_max mismatch"

            win = Window(b.col, b.row, BLOCK_PX, BLOCK_PX)
            lab_b = ls.read(1, window=win)
            feat_b = fs.read(window=win, masked=True).astype(np.float32).filled(np.nan)
            feat_b[~np.isfinite(feat_b)] = np.nan
            finite_b = np.isfinite(feat_b)

            # normalization stats: train blocks only, labelled and finite pixels only
            if b.split == "train":
                m = lab_b != IGNORE
                for k in range(nb):
                    v = feat_b[k][m & finite_b[k]].astype(np.float64)
                    s1[k] += v.sum()
                    s2[k] += (v ** 2).sum()
                    cnt[k] += v.size

            if b.split not in a.splits:
                continue

            for r in pos:
                for c in pos:
                    lab = lab_b[r:r + a.patch, c:c + a.patch]
                    lab_frac = float((lab != IGNORE).mean())
                    if lab_frac < a.min_labelled:
                        continue
                    x = feat_b[:, r:r + a.patch, c:c + a.patch]
                    nonfinite = float(1.0 - finite_b[:, r:r + a.patch, c:c + a.patch].mean())
                    # Preserve missingness; P2 replaces NaN only after normalization.
                    x = x.copy()

                    X[b.split].append(x)
                    Y[b.split].append(lab.copy())
                    M[b.split].append(dict(
                        block_id=b.block_id, split=b.split,
                        row=b.row + r, col=b.col + c,                # position in the full raster
                        x_min=ORIGIN_X + (b.col + c) * RES,
                        y_max=ORIGIN_Y - (b.row + r) * RES,
                        n_clear=int((lab == 1).sum()),
                        n_stable=int((lab == 0).sum()),
                        n_ignore=int((lab == IGNORE).sum()),
                        labelled_frac=round(lab_frac, 4),
                        has_clear=int((lab == 1).any()),
                        nonfinite_frac=round(nonfinite, 5),
                    ))

    # --- save ---
    for s in a.splits:
        if not X[s]:
            print(f"[{s}] no patches!")
            continue
        Xs = np.stack(X[s]).astype(np.float32)       # N x 17 x P x P
        Ys = np.stack(Y[s]).astype(np.uint8)          # N x P x P
        meta = pd.DataFrame(M[s])
        meta.insert(0, "patch_id", [f"{s}_{i:05d}" for i in range(len(meta))])
        np.save(out / f"X_{s}.npy", Xs)
        np.save(out / f"y_{s}.npy", Ys)
        meta.to_csv(out / f"meta_{s}.csv", index=False)

        # --- safety checks ---
        assert set(meta.block_id) <= set(blocks.loc[blocks.split == s, "block_id"]), "patch in wrong block!"
        assert set(np.unique(Ys)) <= {0, 1, IGNORE}, "unexpected label values"

        tot_clear = int((Ys == 1).sum())
        tot_lab = int((Ys != IGNORE).sum())
        print(f"[{s}] {len(meta)} patches from {meta.block_id.nunique()} blocks | "
              f"with clear-cut: {int(meta.has_clear.sum())} ({meta.has_clear.mean():.0%}) | "
              f"clear-cut pixels: {tot_clear} ({tot_clear / max(tot_lab, 1):.1%} of labelled) | "
              f"Missing values retained as NaN: {meta.nonfinite_frac.mean():.3%} | "
              f"X: {Xs.shape}, {Xs.nbytes / 1e6:.0f} MB")

    mean = (s1 / np.maximum(cnt, 1))
    std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean ** 2, 1e-12))
    json.dump(dict(bands=band_names, mean=mean.tolist(), std=std.tolist(),
                   note="computed from TRAIN blocks only, labelled pixels only (label != 255)"),
              open(out / "norm_stats.json", "w"), indent=2)
    json.dump(dict(patch=a.patch, stride=a.stride, min_labelled=a.min_labelled, positions=pos,
                   block_px=BLOCK_PX, splits=a.splits, split_csv=str(Path(a.split_csv).name),
                   missing_values="nan", format_version=2),
              open(out / "params.json", "w"), indent=2)
    print(f"\nDone. Files written to: {out}")


if __name__ == "__main__":
    main()
