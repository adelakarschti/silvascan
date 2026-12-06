"""P1-08: before/after example with the maps of the three methods.

Run from the repository root:

    python -m src.figures.before_after

Six panels over one 1.5 x 1.5 km window of the test blocks:
  (a) Sentinel-2 true colour, summer 2019     (b) the same, summer 2024
  (c) Hansen labels (clear-cut 2020-2024)     (d) threshold (dNBR) map
  (e) Random Forest map                       (f) U-Net map
Maps are those of seed 42 listed in the fixed-seed comparison.

The window is not picked by eye: it is the 150 x 150 px window, fully inside the
test blocks (searched on a 25 px step), with the most Hansen clear-cut pixels.
Large clear-cuts are the easy case, so the window shows what the methods find,
not their typical errors.

Writes paper/figures/fig_before_after.pdf and .png (300 dpi).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import ListedColormap         # noqa: E402
from matplotlib.patches import Patch                 # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import rasterio                                      # noqa: E402

from src.figures.study_area import CLEARCUT, EXCLUDED, FOREST, OUT_DIR   # noqa: E402
from src.validation.metrics import LABELS_PATH, ROOT_DIR, split_mask    # noqa: E402
from src.validation.sample_points import FEATURES_PATH                  # noqa: E402

MAPS_CSV = ROOT_DIR / "outputs" / "comparison_fixedseed_20261201_192448_387691" / "per_model.csv"
WINDOW_PX, STEP_PX = 150, 25
TRUE_COLOUR = {"2019": (3, 2, 1), "2024": (11, 10, 9)}    # B4, B3, B2 before / after (1-based bands)
METHODS = {"threshold": "Threshold (dNBR)", "random_forest": "Random Forest", "unet": "U-Net"}


def choose_window(labels, test, size=WINDOW_PX, step=STEP_PX):
    """(row, col) of the window fully inside the test blocks with the most clear-cut pixels."""
    best, best_count = None, -1
    for r in range(0, labels.shape[0] - size + 1, step):
        for c in range(0, labels.shape[1] - size + 1, step):
            if test[r:r + size, c:c + size].all():
                count = int((labels[r:r + size, c:c + size] == 1).sum())
                if count > best_count:
                    best, best_count = (r, c), count
    if best is None:
        raise ValueError("No window fits inside the test blocks.")
    return best


def example_window():
    with rasterio.open(LABELS_PATH) as src:
        labels = src.read(1)
    return choose_window(labels, split_mask(labels.shape, "test"))


def as_classes(values):
    """0 = not clear-cut, 1 = clear-cut, 2 = excluded or no prediction."""
    classes = np.full(values.shape, 2, dtype=np.uint8)
    classes[values == 0] = 0
    classes[values == 1] = 1
    return classes


def true_colour_pair(path, window, low=2, high=98, gamma=0.8):
    """2019 and 2024 RGB of the window, with one stretch per band shared by both years."""
    with rasterio.open(path) as src:
        bands = {year: np.dstack([src.read(b) for b in idx]).astype(float)
                 for year, idx in TRUE_COLOUR.items()}
    (r, c), size = window, WINDOW_PX
    out = {}
    for i in range(3):
        both = np.concatenate([bands[y][..., i][np.isfinite(bands[y][..., i])] for y in bands])
        lo, hi = np.percentile(both, [low, high])
        for year in bands:
            bands[year][..., i] = np.clip((bands[year][..., i] - lo) / (hi - lo), 0, 1) ** gamma
    for year, rgb in bands.items():
        crop = rgb[r:r + size, c:c + size]
        crop[~np.isfinite(crop).all(axis=2)] = 1.0
        out[year] = crop
    return out


def make_figure():
    with rasterio.open(LABELS_PATH) as src:
        labels = src.read(1)
        pixel_m = src.transform.a
    window = choose_window(labels, split_mask(labels.shape, "test"))
    (r, c), size = window, WINDOW_PX
    crop = lambda a: a[r:r + size, c:c + size]                       # noqa: E731
    rgb = true_colour_pair(FEATURES_PATH, window)

    maps = pd.read_csv(MAPS_CSV)
    predictions = {}
    for method in METHODS:
        entry = maps[(maps["method"] == method) & (maps["seed"] == 42)].iloc[0]
        with rasterio.open(ROOT_DIR / entry["prediction"]) as src:
            predictions[method] = crop(src.read(1))

    cmap = ListedColormap([FOREST, CLEARCUT, EXCLUDED])
    panels = [("(a) Sentinel-2, summer 2019", rgb["2019"], None),
              ("(b) Sentinel-2, summer 2024", rgb["2024"], None),
              ("(c) Hansen labels", as_classes(crop(labels)), cmap)]
    panels += [(f"({letter}) {name}", as_classes(predictions[m]), cmap)
               for letter, (m, name) in zip("def", METHODS.items())]

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4), constrained_layout=True)
    for ax, (title, image, colours) in zip(axes.flat, panels):
        if colours is None:
            ax.imshow(image, interpolation="nearest")
        else:
            ax.imshow(image, cmap=colours, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])

    bar_px = 500 / pixel_m                                             # 500 m scale bar
    ax = axes[0, 0]
    ax.plot([8, 8 + bar_px], [size - 10, size - 10], color="white", linewidth=3, solid_capstyle="butt")
    ax.plot([8, 8 + bar_px], [size - 10, size - 10], color="black", linewidth=1.5, solid_capstyle="butt")
    ax.text(8 + bar_px / 2, size - 14, "500 m", ha="center", va="bottom", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.8))

    handles = [Patch(facecolor=FOREST, label="Not clear-cut (forest)"),
               Patch(facecolor=CLEARCUT, label="Clear-cut"),
               Patch(facecolor=EXCLUDED, edgecolor="#bbbbbb", linewidth=0.5, label="Excluded (not stable forest)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7, frameon=False)
    return fig, window


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, (r, c) = make_figure()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"fig_before_after.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"Window: rows {r}-{r + WINDOW_PX - 1}, cols {c}-{c + WINDOW_PX - 1}")
    print(f"Saved {args.out_dir / 'fig_before_after.pdf'} and .png")


if __name__ == "__main__":
    main()
