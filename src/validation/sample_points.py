"""P3-06: draw the manual validation points described in docs/sampling_design.md.

Run from the repository root:

    python -m src.validation.sample_points

What it does:
  1. Builds the sampling frame: test-block pixels labelled 0 or 1 with all 17
     feature bands finite.
  2. Splits the frame into three strata from the Hansen label raster:
     clearcut (label 1), edge (label 0 within 30 m of label 1), stable (other label 0).
  3. Draws 300 points by simple random sampling inside each stratum
     (allocation from olofsson.allocate) and gives each of the two annotators
     half of every stratum: annotator A gets V001-V150, annotator B V151-V300.
  4. Picks 30 points of each annotator that the other annotator labels a second
     time (60 double-labelled points), and draws 10 practice points from the
     validation blocks that both annotators label.
  5. Writes small files to config/ (kept in Git):
       validation_points.csv       300 points to label, with the annotator of each
                                   (no stratum: labelling is blind)
       validation_practice.csv     10 practice points (validation blocks)
       validation_points.geojson   all points, for QGIS
       validation_points.kml       all points, one folder per annotator, for Google Earth Pro
       validation_strata.csv       answer key: stratum, block, Hansen label
       validation_labels_template_A.csv, validation_labels_template_B.csv
                                   empty labelling sheet of each annotator (copy it, do not edit it)

The same seed always gives the same points. The script refuses to overwrite
existing point files unless --overwrite is given, so points cannot change by
accident after labelling has started.
"""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import xy
from scipy import ndimage

from src.validation.metrics import BLOCK_PX, LABELS_PATH, ROOT_DIR, SPLIT_CSV, split_mask
from src.validation.olofsson import allocate

FEATURES_PATH = ROOT_DIR / "data" / "raw" / "silvascan_features_2019_2024.tif"
CONFIG_DIR = ROOT_DIR / "config"

SEED = 42
STRATA = ("clearcut", "edge", "stable")
EDGE_PX = 3                      # 3 pixels = 30 m, diagonal steps included
N_POINTS = 300
N_MIN = 60
ASSUMED_U = (0.80, 0.85, 0.98)   # assumed share of the majority class per stratum
ANNOTATORS = ("A", "B")          # A = David, B = Adela (see docs/labeling_protocol.md)
N_SECOND = {"clearcut": 9, "edge": 9, "stable": 12}   # per annotator, labelled again by the other
N_PRACTICE = {"clearcut": 4, "edge": 3, "stable": 3}

# Values from docs/sampling_design.md; the script stops if the data disagree.
EXPECTED_TEST_SIZES = {"clearcut": 14146, "edge": 13377, "stable": 415780}
EXPECTED_ALLOCATION = {"clearcut": 70, "edge": 68, "stable": 162}

COORD_COLUMNS = ["point_id", "x", "y", "lon", "lat", "row", "col"]
LABEL_COLUMNS = ["point_id", "ref_label", "confidence", "loss_type", "source",
                 "image_date", "annotator", "notes"]


def read_inputs(labels_path, features_path):
    """Return the label raster, a mask of pixels with all bands finite, and the grid."""
    with rasterio.open(labels_path) as lab_src, rasterio.open(features_path) as feat_src:
        if (lab_src.shape != feat_src.shape or lab_src.crs != feat_src.crs
                or lab_src.transform != feat_src.transform):
            raise ValueError("Labels and features are not on the same grid; run verify_rasters.py.")
        labels = lab_src.read(1)
        finite = np.ones(labels.shape, dtype=bool)
        for band in range(1, feat_src.count + 1):   # one band at a time keeps memory low
            finite &= np.isfinite(feat_src.read(band))
        return labels, finite, lab_src.transform, lab_src.crs


def build_strata(labels, finite, split, split_csv=SPLIT_CSV):
    """Boolean mask per stratum inside the sampling frame of one split."""
    frame = split_mask(labels.shape, split, split_csv) & np.isin(labels, [0, 1]) & finite
    near_clearcut = ndimage.binary_dilation(
        labels == 1, structure=np.ones((3, 3), dtype=bool), iterations=EDGE_PX)
    return {
        "clearcut": frame & (labels == 1),
        "edge": frame & (labels == 0) & near_clearcut,
        "stable": frame & (labels == 0) & ~near_clearcut,
    }


def draw(masks, counts, rng):
    """Simple random sampling without replacement inside each stratum.

    Returns a list of (stratum, row, col)."""
    points = []
    for stratum in STRATA:
        pool = np.flatnonzero(masks[stratum])
        if counts[stratum] > len(pool):
            raise ValueError(f"Stratum {stratum} has only {len(pool)} pixels.")
        chosen = rng.choice(pool, size=counts[stratum], replace=False)
        rows, cols = np.unravel_index(chosen, masks[stratum].shape)
        points += [(stratum, int(r), int(c)) for r, c in zip(rows, cols)]
    return points


def split_between_annotators(points, rng):
    """Give each annotator half of every stratum, so both label the same mix of points.

    Returns {annotator: list of (stratum, row, col)}, each list in random order
    so the stratum cannot be guessed from the order or the id."""
    shares = {a: [] for a in ANNOTATORS}
    for stratum in STRATA:
        in_stratum = [p for p in points if p[0] == stratum]
        if len(in_stratum) % len(ANNOTATORS):
            raise ValueError(f"Stratum {stratum} cannot be split evenly between the annotators.")
        half = len(in_stratum) // len(ANNOTATORS)
        order = rng.permutation(len(in_stratum))
        for k, annotator in enumerate(ANNOTATORS):
            shares[annotator] += [in_stratum[i] for i in order[k * half:(k + 1) * half]]
    return {a: [pts[i] for i in rng.permutation(len(pts))] for a, pts in shares.items()}


def block_of(row, col, blocks):
    hit = blocks[(blocks["row"] <= row) & (row < blocks["row"] + BLOCK_PX)
                 & (blocks["col"] <= col) & (col < blocks["col"] + BLOCK_PX)]
    if len(hit) != 1:
        raise ValueError(f"Pixel ({row}, {col}) is in {len(hit)} blocks.")
    return int(hit["block_id"].iloc[0])


def describe(point_id, row, col, transform, to_lonlat):
    """Coordinates of the pixel centre in UTM 35N and in lon/lat."""
    x, y = xy(transform, row, col, offset="center")
    lon, lat = to_lonlat.transform(x, y)
    return {"point_id": point_id, "x": round(float(x), 1), "y": round(float(y), 1),
            "lon": round(lon, 7), "lat": round(lat, 7), "row": row, "col": col}


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_geojson(path, rows):
    properties = ("point_id", "set", "assigned_to", "second_label_by")
    features = [
        {"type": "Feature",
         "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
         "properties": {k: r[k] for k in properties}}
        for r in rows
    ]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=1) + "\n")


def write_kml(path, folders):
    """One KML folder per entry of `folders` ({folder name: rows})."""
    parts = []
    for name, rows in folders.items():
        marks = "".join(
            f"<Placemark><name>{escape(r['point_id'])}</name>"
            f"<Point><coordinates>{r['lon']},{r['lat']},0</coordinates></Point></Placemark>\n"
            for r in rows)
        parts.append(f"<Folder><name>{escape(name)}</name>\n{marks}</Folder>\n")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                    "<name>SilvaScan validation points</name>\n"
                    + "".join(parts) + "</Document></kml>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing point files (only before labelling has started).")
    args = parser.parse_args()

    points_csv = args.out_dir / "validation_points.csv"
    if points_csv.exists() and not args.overwrite:
        parser.error(f"{points_csv} already exists. Use --overwrite only if no labelling has started.")

    labels, finite, transform, crs = read_inputs(LABELS_PATH, FEATURES_PATH)
    blocks = pd.read_csv(SPLIT_CSV)
    to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    rng = np.random.default_rng(SEED)

    # 1. Strata in the test frame, checked against the design document.
    test_masks = build_strata(labels, finite, "test")
    sizes = {s: int(m.sum()) for s, m in test_masks.items()}
    if sizes != EXPECTED_TEST_SIZES:
        raise ValueError(f"Stratum sizes {sizes} differ from the design {EXPECTED_TEST_SIZES}.")
    counts = dict(zip(STRATA, allocate([sizes[s] for s in STRATA], N_POINTS,
                                       U=list(ASSUMED_U), n_min=N_MIN).tolist()))
    if counts != EXPECTED_ALLOCATION:
        raise ValueError(f"Allocation {counts} differs from the design {EXPECTED_ALLOCATION}.")

    # 2. Main sample, split between the annotators: A gets the first ids, B the next ones.
    main_points = []   # (point_id, stratum, row, col, annotator)
    for annotator, points in split_between_annotators(draw(test_masks, counts, rng), rng).items():
        for stratum, r, c in points:
            main_points.append((f"V{len(main_points) + 1:03d}", stratum, r, c, annotator))

    # 3. Second labels: some points of each annotator, chosen inside each stratum,
    #    are labelled again by the other annotator.
    second_label_by = {}
    for k, annotator in enumerate(ANNOTATORS):
        other = ANNOTATORS[(k + 1) % len(ANNOTATORS)]
        for stratum in STRATA:
            ids = [pid for pid, s, _, _, a in main_points if a == annotator and s == stratum]
            for pid in rng.choice(ids, size=N_SECOND[stratum], replace=False):
                second_label_by[str(pid)] = other

    # 4. Practice points from the validation blocks (both annotators; never used in estimates).
    practice_points = draw(build_strata(labels, finite, "val"), N_PRACTICE, rng)
    practice_points = [practice_points[i] for i in rng.permutation(len(practice_points))]
    practice_ids = [f"P{i + 1:02d}" for i in range(len(practice_points))]

    # 5. Write the files.
    main_rows = [
        {**describe(pid, r, c, transform, to_lonlat), "set": "main",
         "assigned_to": a, "second_label_by": second_label_by.get(pid, "")}
        for pid, _, r, c, a in main_points]
    practice_rows = [
        {**describe(pid, r, c, transform, to_lonlat), "set": "practice",
         "assigned_to": "both", "second_label_by": ""}
        for pid, (_, r, c) in zip(practice_ids, practice_points)]
    key_rows = (
        [{"point_id": pid, "set": "practice", "stratum": s, "block_id": block_of(r, c, blocks),
          "hansen_label": int(labels[r, c])}
         for pid, (s, r, c) in zip(practice_ids, practice_points)]
        + [{"point_id": pid, "set": "main", "stratum": s, "block_id": block_of(r, c, blocks),
            "hansen_label": int(labels[r, c])}
           for pid, s, r, c, _ in main_points]
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(points_csv, main_rows, COORD_COLUMNS + ["assigned_to", "second_label_by"])
    write_csv(args.out_dir / "validation_practice.csv", practice_rows, COORD_COLUMNS)
    write_csv(args.out_dir / "validation_strata.csv", key_rows,
              ["point_id", "set", "stratum", "block_id", "hansen_label"])

    folders = {f"Practice {practice_ids[0]}-{practice_ids[-1]} (both annotators)": practice_rows}
    for annotator in ANNOTATORS:
        own = [r for r in main_rows if r["assigned_to"] == annotator]
        second = [r for r in main_rows if r["second_label_by"] == annotator]
        folders[f"{annotator}: own points {own[0]['point_id']}-{own[-1]['point_id']}"] = own
        folders[f"{annotator}: second labels ({len(second)} points of the other annotator)"] = second
        write_csv(args.out_dir / f"validation_labels_template_{annotator}.csv",
                  [{"point_id": r["point_id"]} for r in practice_rows + own + second], LABEL_COLUMNS)
    write_geojson(args.out_dir / "validation_points.geojson", practice_rows + main_rows)
    write_kml(args.out_dir / "validation_points.kml", folders)

    print("Test frame strata:", sizes)
    print("Main sample per stratum:", counts)
    for name, rows in folders.items():
        print(f"  {name}: {len(rows)} points")
    print(f"Files written to {args.out_dir}")


if __name__ == "__main__":
    main()
