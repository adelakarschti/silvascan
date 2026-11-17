"""
verify_rasters.py  (SilvaScan, task T-05)

Checks that the downloaded rasters match the shared data contract
(config/contract.yaml) before anyone trains or evaluates on them.

Checks:
  - AOI file exists and its bounding box matches the contract
  - features and labels exist, use the contract CRS, resolution, size and origin
  - features: 17 bands, float32; labels: 1 band, uint8
  - features and labels share exactly the same grid (CRS, transform, size)
  - label values are only 0 / 1 / 255, and their counts match label_stats_expected
  - no labelled pixel (label != 255) has a NaN / inf feature value

Exits with code 1 if any check fails, so it can be used in scripts.

Usage (from the repository root):
    python src/data/verify_rasters.py
    python src/data/verify_rasters.py --skip-nan     # faster, skips the NaN scan
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import rasterio
import yaml
from rasterio.crs import CRS

ROOT_DIR = Path(__file__).resolve().parents[2]
CONTRACT = ROOT_DIR / "config" / "contract.yaml"

TOL = 1e-6  # tolerance for float comparisons of coordinates (metres / degrees)


class Checker:
    """Collects PASS / FAIL / WARN results and prints them as it goes."""

    def __init__(self):
        self.failed = 0
        self.warned = 0

    def check(self, ok, name, detail=""):
        status = "PASS" if ok else "FAIL"
        if not ok:
            self.failed += 1
        print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
        return ok

    def warn(self, name, detail=""):
        self.warned += 1
        print(f"  [WARN] {name}" + (f"  ({detail})" if detail else ""))


def load_contract(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_aoi(c, contract):
    print("\nAOI")
    aoi_path = ROOT_DIR / contract["study_area"]["aoi_file"]
    if not c.check(aoi_path.exists(), "AOI file exists", str(aoi_path.relative_to(ROOT_DIR))):
        return
    with open(aoi_path, encoding="utf-8") as f:
        gj = json.load(f)

    coords = []

    def collect(obj):
        if isinstance(obj, (list, tuple)) and len(obj) >= 2 and all(isinstance(v, (int, float)) for v in obj[:2]):
            coords.append(obj[:2])
        elif isinstance(obj, (list, tuple)):
            for o in obj:
                collect(o)

    feats = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    geoms = [ft["geometry"] for ft in feats] if feats else [gj]
    for g in geoms:
        collect(g.get("coordinates", []))

    if not c.check(len(coords) > 0, "AOI has coordinates"):
        return
    arr = np.asarray(coords, float)
    bbox = [float(v) for v in (arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max())]
    expected = contract["study_area"]["bbox_lonlat"]
    c.check(np.allclose(bbox, expected, atol=1e-4), "AOI bbox matches contract",
            f"got {[round(v, 4) for v in bbox]}, expected {expected}")


def check_grid(c, ds, grid, label):
    """Checks one raster against the contract grid."""
    expected_crs = CRS.from_string(grid["crs"])
    c.check(ds.crs == expected_crs, f"{label}: CRS is {grid['crs']}", f"got {ds.crs}")

    t = ds.transform
    res = grid["resolution_m"]
    c.check(abs(t.a - res) < TOL and abs(t.e + res) < TOL,
            f"{label}: resolution {res} m", f"got {t.a} x {-t.e}")
    c.check(abs(t.b) < TOL and abs(t.d) < TOL, f"{label}: no rotation in transform", f"b={t.b}, d={t.d}")
    c.check((ds.width, ds.height) == (grid["width"], grid["height"]),
            f"{label}: size {grid['width']} x {grid['height']} px", f"got {ds.width} x {ds.height}")
    c.check(abs(t.c - grid["origin_x"]) < TOL and abs(t.f - grid["origin_y"]) < TOL,
            f"{label}: origin ({grid['origin_x']}, {grid['origin_y']})", f"got ({t.c}, {t.f})")
    b = ds.bounds
    c.check(np.allclose([b.left, b.bottom, b.right, b.top], grid["bounds"], atol=TOL),
            f"{label}: bounds match contract", f"got {[b.left, b.bottom, b.right, b.top]}")


def check_features(c, ds, contract):
    bands = contract["bands"]
    c.check(ds.count == len(bands), f"features: {len(bands)} bands", f"got {ds.count}")
    c.check(all(dt == "float32" for dt in ds.dtypes), "features: all bands float32", f"got {set(ds.dtypes)}")

    # band names are optional in GeoTIFFs exported from Earth Engine; only warn if they disagree
    desc = [d for d in ds.descriptions]
    if any(desc):
        if list(desc) != bands:
            c.warn("features: band descriptions differ from contract order",
                   f"file: {desc}")
        else:
            c.check(True, "features: band descriptions match contract order")


def check_labels(c, ds, contract):
    c.check(ds.count == 1, "labels: 1 band", f"got {ds.count}")
    c.check(ds.dtypes[0] == "uint8", "labels: uint8", f"got {ds.dtypes[0]}")

    lab = ds.read(1)
    values, counts = np.unique(lab, return_counts=True)
    found = {int(v): int(n) for v, n in zip(values, counts)}
    codes = contract["label_codes"]
    allowed = {codes["stable_forest"], codes["clearcut"], codes["ignore"]}
    c.check(set(found) <= allowed, "labels: values only 0 / 1 / 255", f"found {sorted(found)}")

    expected = {int(k): int(v) for k, v in contract["label_stats_expected"].items() if k != "total"}
    total = int(contract["label_stats_expected"]["total"])
    c.check(lab.size == total, f"labels: {total} pixels in total", f"got {lab.size}")
    for code, n_exp in expected.items():
        n = found.get(code, 0)
        c.check(n == n_exp, f"labels: {n_exp} pixels with value {code}", f"got {n}, diff {n - n_exp:+d}")

    n_lab = found.get(codes["stable_forest"], 0) + found.get(codes["clearcut"], 0)
    if n_lab:
        print(f"         clear-cut share of labelled pixels: {found.get(codes['clearcut'], 0) / n_lab:.2%}")
    return lab


def check_nan(c, ds, lab, ignore):
    """Reads one band at a time to keep memory low (~17 MB per band)."""
    labelled = lab != ignore
    bad_bands = []
    for i in range(1, ds.count + 1):
        band = ds.read(i)
        n_bad = int(np.count_nonzero(~np.isfinite(band[labelled])))
        if n_bad:
            bad_bands.append(f"band {i}: {n_bad}")
    c.check(not bad_bands, "features: no NaN / inf on labelled pixels", "; ".join(bad_bands))


def main():
    ap = argparse.ArgumentParser(description="Check SilvaScan rasters against config/contract.yaml")
    ap.add_argument("--contract", default=str(CONTRACT))
    ap.add_argument("--features", help="override the features path from the contract")
    ap.add_argument("--labels", help="override the labels path from the contract")
    ap.add_argument("--skip-nan", action="store_true", help="skip the NaN scan (faster)")
    a = ap.parse_args()

    contract = load_contract(a.contract)
    grid = contract["grid"]
    features_path = Path(a.features) if a.features else ROOT_DIR / contract["files"]["features"]
    labels_path = Path(a.labels) if a.labels else ROOT_DIR / contract["files"]["labels"]

    c = Checker()
    print(f"Contract: {a.contract}")
    check_aoi(c, contract)

    print("\nFiles")
    ok_f = c.check(features_path.exists(), "features file exists", str(features_path))
    ok_l = c.check(labels_path.exists(), "labels file exists", str(labels_path))

    if ok_f and ok_l:
        with rasterio.open(features_path) as fs, rasterio.open(labels_path) as ls:
            print("\nFeatures")
            check_grid(c, fs, grid, "features")
            check_features(c, fs, contract)

            print("\nLabels")
            check_grid(c, ls, grid, "labels")
            lab = check_labels(c, ls, contract)

            print("\nFeatures vs labels")
            c.check(fs.crs == ls.crs, "same CRS")
            c.check(fs.transform == ls.transform, "same transform")
            c.check((fs.width, fs.height) == (ls.width, ls.height), "same size")

            if a.skip_nan:
                print("  [SKIP] NaN scan (--skip-nan)")
            else:
                check_nan(c, fs, lab, contract["label_codes"]["ignore"])

    print(f"\nSummary: {c.failed} failed, {c.warned} warnings")
    if c.failed:
        print("Rasters do NOT match the contract. Re-download or re-export before training.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
