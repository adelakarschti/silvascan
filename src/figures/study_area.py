"""P1-08: study area figure for the paper.

Run from the repository root:

    python -m src.figures.study_area

Two panels on the 10 m grid of the project (UTM 35N):
  (a) Sentinel-2 true colour, summer 2024 composite, with the study area outline,
      the window of the before/after figure (src/figures/before_after.py) and a
      locator map of Romania (country outlines: Natural Earth 1:50m admin-0
      countries, version 5.1.1, public domain; data/aoi/countries_ne50m.geojson);
  (b) the label map (stable forest, clear-cut 2020-2024, excluded), the
      train / validation / test blocks and the 300 validation points.

Writes paper/figures/fig_study_area.pdf and .png (300 dpi).
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import ListedColormap         # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.patches import Patch, Rectangle      # noqa: E402
import numpy as np                                   # noqa: E402
import rasterio                                      # noqa: E402

from src.validation.metrics import LABELS_PATH, ROOT_DIR       # noqa: E402
from src.validation.sample_points import FEATURES_PATH        # noqa: E402

AOI_PATH = ROOT_DIR / "data" / "aoi" / "silvascan_t01.geojson"
BLOCKS_PATH = ROOT_DIR / "config" / "split_blocks.geojson"
POINTS_PATH = ROOT_DIR / "config" / "validation_points.geojson"
COUNTRIES_PATH = ROOT_DIR / "data" / "aoi" / "countries_ne50m.geojson"
LOCATOR_CRS = "EPSG:3035"             # equal-area projection for Europe
OUT_DIR = ROOT_DIR / "paper" / "figures"

TRUE_COLOUR_2024 = (11, 10, 9)        # B4, B3, B2 of the summer 2024 composite (1-based bands)
FOREST, CLEARCUT, EXCLUDED = "#8fc98a", "#c8187a", "#ececec"
SPLIT_STYLE = {   # line style carries the split, so it does not depend on colour
    "train": dict(color="#9a9a9a", linewidth=0.4, linestyle="-"),
    "val": dict(color="#3d3d3d", linewidth=0.9, linestyle=(0, (3, 2))),
    "test": dict(color="#111111", linewidth=1.3, linestyle="-"),
}
SPLIT_NAMES = {"train": "Training blocks", "val": "Validation blocks", "test": "Test blocks"}


def true_colour(path, bands=TRUE_COLOUR_2024, low=2, high=98, gamma=0.8):
    """RGB array in 0-1: each band stretched between its 2nd and 98th percentile,
    then brightened with a gamma of 0.8 so the dark conifer forest stays readable."""
    with rasterio.open(path) as src:
        rgb = np.dstack([src.read(b) for b in bands]).astype(float)
        bounds = src.bounds
    valid = np.isfinite(rgb).all(axis=2)
    for i in range(3):
        lo, hi = np.percentile(rgb[..., i][valid], [low, high])
        rgb[..., i] = np.clip((rgb[..., i] - lo) / (hi - lo), 0, 1) ** gamma
    rgb[~valid] = 1.0                                  # no data shown white
    return rgb, bounds


def label_map(path):
    """Label raster as class indices 0 = stable forest, 1 = clear-cut, 2 = excluded."""
    with rasterio.open(path) as src:
        labels = src.read(1)
        bounds, crs = src.bounds, src.crs
    classes = np.full(labels.shape, 2, dtype=np.uint8)
    classes[labels == 0] = 0
    classes[labels == 1] = 1
    return classes, bounds, crs


def add_scale_bar(ax, bounds, km=2):
    x0 = bounds.left + 0.06 * (bounds.right - bounds.left)
    y0 = bounds.bottom + 0.06 * (bounds.top - bounds.bottom)
    ax.plot([x0, x0 + km * 1000], [y0, y0], color="white", linewidth=3, solid_capstyle="butt")
    ax.plot([x0, x0 + km * 1000], [y0, y0], color="black", linewidth=1.5, solid_capstyle="butt")
    ax.text(x0 + km * 500, y0 + 250, f"{km} km", ha="center", va="bottom", fontsize=7,
            color="black", bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.8))


def add_north_arrow(ax, bounds):
    x = bounds.right - 0.08 * (bounds.right - bounds.left)
    y = bounds.top - 0.16 * (bounds.top - bounds.bottom)
    ax.annotate("N", xy=(x, y + 1200), xytext=(x, y), ha="center", va="center", fontsize=8,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1),
                bbox=dict(boxstyle="circle,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8))


def add_locator(ax, aoi):
    """Small map of Romania and its neighbours with the study area marked."""
    countries = gpd.read_file(COUNTRIES_PATH).to_crs(LOCATOR_CRS)
    romania = countries[countries["iso_a3"] == "ROU"]
    inset = ax.inset_axes([0.60, 0.03, 0.38, 0.30])
    countries.plot(ax=inset, facecolor="#e3e3e3", edgecolor="white", linewidth=0.4)
    romania.plot(ax=inset, facecolor="#bdbdbd", edgecolor="#333333", linewidth=0.6)
    site = aoi.to_crs(LOCATOR_CRS).geometry.centroid.iloc[0]
    inset.plot(site.x, site.y, marker="s", markersize=5, color="black",
               markeredgecolor="white", markeredgewidth=0.6)
    xmin, ymin, xmax, ymax = romania.total_bounds
    pad = 0.08 * (xmax - xmin)
    inset.set_xlim(xmin - pad, xmax + pad)
    inset.set_ylim(ymin - pad, ymax + pad)
    inset.set_aspect("equal")
    inset.text(0.5, 0.42, "ROMANIA", transform=inset.transAxes, ha="center", fontsize=5.5,
               color="#333333")
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_xlabel("")                             # geopandas sets them from the CRS
    inset.set_ylabel("")
    inset.set_facecolor("white")
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)


def add_example_window(ax, bounds, shape):
    """Square around the window shown in the before/after figure."""
    from src.figures.before_after import WINDOW_PX, example_window   # late import: before_after imports this module
    row, col = example_window()
    pixel_x = (bounds.right - bounds.left) / shape[1]
    pixel_y = (bounds.top - bounds.bottom) / shape[0]
    x0, y0 = bounds.left + col * pixel_x, bounds.top - (row + WINDOW_PX) * pixel_y
    for colour, width in (("white", 2.2), ("black", 0.9)):            # dark line with a light halo
        ax.add_patch(Rectangle((x0, y0), WINDOW_PX * pixel_x, WINDOW_PX * pixel_y, fill=False,
                               edgecolor=colour, linewidth=width, zorder=6))


def km_ticks(ax, step_km=5):
    ax.xaxis.set_major_locator(plt.MultipleLocator(step_km * 1000))
    ax.yaxis.set_major_locator(plt.MultipleLocator(step_km * 1000))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}"))
    ax.tick_params(labelsize=7, length=2)
    ax.set_xlabel("Easting (km, UTM 35N)", fontsize=7)


def make_figure():
    rgb, bounds = true_colour(FEATURES_PATH)
    classes, label_bounds, crs = label_map(LABELS_PATH)
    if label_bounds != bounds:
        raise ValueError("Labels and features are not on the same grid.")
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    aoi = gpd.read_file(AOI_PATH).to_crs(crs)
    blocks = gpd.read_file(BLOCKS_PATH).to_crs(crs)
    points = gpd.read_file(POINTS_PATH)
    points = points[points["set"] == "main"].to_crs(crs)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 4.1), constrained_layout=True)

    ax_a.imshow(rgb, extent=extent, interpolation="nearest")
    aoi.boundary.plot(ax=ax_a, color="white", linewidth=1.0)
    add_scale_bar(ax_a, bounds)
    add_north_arrow(ax_a, bounds)
    add_example_window(ax_a, bounds, classes.shape)
    add_locator(ax_a, aoi)
    ax_a.set_title("(a) Sentinel-2 true colour, summer 2024", fontsize=8, loc="left")
    ax_a.set_ylabel("Northing (km, UTM 35N)", fontsize=7)

    ax_b.imshow(classes, extent=extent, interpolation="nearest",
                cmap=ListedColormap([FOREST, CLEARCUT, EXCLUDED]), vmin=0, vmax=2)
    for split in ("train", "val", "test"):           # test drawn last, on top
        blocks[blocks["split"] == split].boundary.plot(ax=ax_b, **SPLIT_STYLE[split])
    ax_b.scatter(points.geometry.x, points.geometry.y, s=5, color="black",
                 edgecolors="white", linewidths=0.4, zorder=5)
    ax_b.set_title("(b) Labels, data split and validation points", fontsize=8, loc="left")
    ax_b.tick_params(labelleft=False)
    ax_b.set_ylabel("")                              # geopandas sets one from the CRS

    for ax in (ax_a, ax_b):
        ax.set_xlim(bounds.left, bounds.right)
        ax.set_ylim(bounds.bottom, bounds.top)
        ax.set_aspect("equal")
        km_ticks(ax)

    handles = [
        Patch(facecolor=FOREST, label="Stable forest"),
        Patch(facecolor=CLEARCUT, label="Clear-cut 2020-2024 (Hansen)"),
        Patch(facecolor=EXCLUDED, edgecolor="#bbbbbb", linewidth=0.5, label="Excluded"),
        *[Line2D([], [], label=f"{SPLIT_NAMES[s]} ({int((blocks['split'] == s).sum())})", **SPLIT_STYLE[s])
          for s in ("train", "val", "test")],
        Line2D([], [], marker="o", linestyle="", markersize=3.5, color="black", markeredgecolor="white",
               markeredgewidth=0.4, label=f"Validation points (n = {len(points)})"),
        Patch(facecolor="none", edgecolor="black", linewidth=0.9, label="Before/after example window"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7, frameon=False,
               handlelength=1.8, columnspacing=1.2)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = make_figure()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"fig_study_area.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved {args.out_dir / 'fig_study_area.pdf'} and .png")


if __name__ == "__main__":
    main()
