"""Accuracy of every map against the manual reference labels (analysis of P3-02).

Run from the repository root:

    python -m src.validation.assess_accuracy

What it does:
  1. Builds the final reference label of the 300 validation points: the label of
     the point's own annotator (A = David for V001-V150, B = Adela for V151-V300),
     replaced by the agreed label where the two annotators disagreed on a
     double-labelled point (config/validation_labels_agreed.csv).
  2. Measures agreement between the annotators on the 60 double-labelled points
     (percentage agreement and Cohen's kappa).
  3. Rebuilds the sampling frame and the strata from the rasters, as
     sample_points.py does, and checks that the stratum sizes and the stratum of
     every point are the ones the points were drawn with.
  4. Reads the class of every map at every point: each prediction listed in a
     per_model.csv (default: the fixed-seed comparison, 11 maps) and the Hansen
     label raster itself, so the paper can also report how good the training
     labels are. The checksum of every prediction must match the one recorded.
  5. Estimates accuracy with the stratified estimators of Olofsson et al. (2014)
     in src/validation/olofsson.py: overall, user's and producer's accuracy with
     standard errors, F1 and IoU, stratified-bootstrap 95% intervals, and the
     clear-cut area of the test blocks with its standard error.
  6. Repeats every estimate without the points whose reference label has
     confidence "low", as a sensitivity check: if the ranking of the methods is
     the same, the conclusions do not depend on the uncertain labels. Leaving
     points out is not part of the sampling design, so these numbers do not
     replace the main ones.
  7. Compares every two methods with a paired bootstrap: the difference in mean
     F1 (over seeds), with a 95% interval, computed on the same resamples of the
     points for both methods. If the interval is above 0, the first method is
     better on these points.
  8. Writes outputs/accuracy_assessment_<timestamp>/:
       per_map.csv               one row per map (method, seed)
       summary.csv               mean, SD, min and max over the seeds of each method
       per_map_without_low.csv   the same two tables for the sensitivity check
       summary_without_low.csv
       f1_differences.csv        paired F1 differences, with all points and without low
       points.csv                reference label and the class of every map at each point
       report.json               all of the above, plus inputs, agreement and notes

Points labelled 9 ("cannot decide") are left out of the estimates and counted.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.validation.metrics import LABELS_PATH, ROOT_DIR
from src.validation.olofsson import BOOTSTRAP_METRICS, bootstrap, bootstrap_draws, estimate
from src.validation.sample_points import (ANNOTATORS, CONFIG_DIR, EXPECTED_TEST_SIZES,
                                          FEATURES_PATH, STRATA, build_strata, read_inputs,
                                          write_csv)

POINTS_CSV = CONFIG_DIR / "validation_points.csv"
STRATA_CSV = CONFIG_DIR / "validation_strata.csv"
LABEL_SHEETS = {"A": CONFIG_DIR / "validation_labels_A_david.csv",
                "B": CONFIG_DIR / "validation_labels_B_adela.csv"}
AGREED_CSV = CONFIG_DIR / "validation_labels_agreed.csv"
AGREED_COLUMNS = {"A": "label_david", "B": "label_adela"}   # column of each annotator's original label
MAPS_CSV = ROOT_DIR / "outputs" / "comparison_fixedseed_20261201_192448_387691" / "per_model.csv"

PIXEL_AREA_HA = 0.01        # 10 m x 10 m
CANNOT_DECIDE = 9
VALID_LABELS = (0, 1, CANNOT_DECIDE)
LOW_CONFIDENCE = "low"
HANSEN = "hansen_labels"
METHOD_ORDER = (HANSEN, "threshold", "random_forest", "unet")
METRICS = ("overall_accuracy", "users_accuracy", "producers_accuracy", "f1", "iou")
WITH_SE = ("overall_accuracy", "users_accuracy", "producers_accuracy")
WITH_CI = ("users_accuracy", "producers_accuracy", "f1", "iou")
F1_DRAW = BOOTSTRAP_METRICS.index("f1")

PER_MAP_COLUMNS = (
    ["method", "seed", "prediction", "prediction_sha256", "n_points", "n_map_clearcut",
     "n_ref_clearcut", "n_agree"]
    + [c for m in METRICS for c in
       ([m] + ([f"{m}_se"] if m in WITH_SE else []) + ([f"{m}_ci_low", f"{m}_ci_high"] if m in WITH_CI else []))]
    + ["map_area_ha", "f1_vs_hansen_labels", "confusion_proportions"])


# ---------------------------------------------------------------------------
# 1. Reference labels
# ---------------------------------------------------------------------------
def read_sheet(path):
    """One annotator's labelling sheet, indexed by point_id, with ref_label checked."""
    sheet = pd.read_csv(path, dtype={"point_id": str})
    if sheet["point_id"].duplicated().any():
        raise ValueError(f"{path} lists a point more than once.")
    if not sheet["ref_label"].isin(VALID_LABELS).all():
        raise ValueError(f"{path}: ref_label must be 0, 1 or 9.")
    sheet["ref_label"] = sheet["ref_label"].astype(int)
    return sheet.set_index("point_id")


def _sheet_row(sheets, annotator, point_id):
    if point_id not in sheets[annotator].index:
        raise ValueError(f"{point_id} has no label in the sheet of annotator {annotator}.")
    return sheets[annotator].loc[point_id]


def cohen_kappa(a, b):
    """Observed agreement, agreement expected by chance, and Cohen's kappa."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("Cohen's kappa needs two label lists of the same, non-zero length.")
    observed = float(np.mean(a == b))
    expected = float(sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b)))
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    return observed, expected, kappa


def build_reference(points, strata, sheets, agreed):
    """Final reference label of every main point, and the agreement between annotators.

    points : validation_points.csv (point_id, row, col, assigned_to, second_label_by)
    strata : validation_strata.csv (point_id, set, stratum, hansen_label)
    sheets : {annotator: sheet from read_sheet}
    agreed : validation_labels_agreed.csv, indexed by point_id
    Returns (DataFrame with one row per point, agreement dict)."""
    main = strata[strata["set"] == "main"].set_index("point_id")
    points = points.set_index("point_id").sort_index()
    if set(points.index) != set(main.index):
        raise ValueError("validation_points.csv and the main set of validation_strata.csv list different points.")

    first, second = ANNOTATORS
    rows, pairs, disagreements = [], [], []
    resolved = set()
    for point_id, point in points.iterrows():
        owner = point["assigned_to"]
        own = _sheet_row(sheets, owner, point_id)
        row = {"point_id": point_id, "row": int(point["row"]), "col": int(point["col"]),
               "stratum": main.at[point_id, "stratum"],
               "hansen_label": int(main.at[point_id, "hansen_label"]),
               "owner": owner, "second_label_by": "",
               "ref_label": int(own["ref_label"]), "confidence": own["confidence"],
               "label_origin": "owner"}
        other = point["second_label_by"]
        if pd.notna(other) and other != "":
            labels = {owner: int(own["ref_label"]),
                      other: int(_sheet_row(sheets, other, point_id)["ref_label"])}
            row["second_label_by"] = other
            pairs.append((labels[first], labels[second]))
            if labels[first] != labels[second]:
                if point_id not in agreed.index:
                    raise ValueError(f"{point_id}: the annotators disagree ({labels}) "
                                     f"and {AGREED_CSV.name} has no agreed label for it.")
                decision = agreed.loc[point_id]
                for annotator, label in labels.items():
                    if int(decision[AGREED_COLUMNS[annotator]]) != label:
                        raise ValueError(f"{point_id}: {AGREED_COLUMNS[annotator]} in {AGREED_CSV.name} "
                                         f"is {decision[AGREED_COLUMNS[annotator]]}, but the sheet "
                                         f"of annotator {annotator} says {label}.")
                if int(decision["ref_label"]) not in VALID_LABELS:
                    raise ValueError(f"{point_id}: the agreed ref_label must be 0, 1 or 9.")
                row.update(ref_label=int(decision["ref_label"]),
                           confidence=decision["confidence"], label_origin="agreed")
                resolved.add(point_id)
                disagreements.append({"point_id": point_id, f"label_{first}": labels[first],
                                      f"label_{second}": labels[second],
                                      "agreed_label": row["ref_label"]})
        rows.append(row)

    stale = sorted(set(agreed.index) - resolved)
    if stale:
        raise ValueError(f"{AGREED_CSV.name} lists points the annotators did not disagree on: {stale}.")

    agreement = None
    if pairs:
        observed, expected, kappa = cohen_kappa(*zip(*pairs))
        agreement = {"n_points": len(pairs),
                     "n_agree": len(pairs) - len(disagreements),
                     "percent_agreement": 100 * observed,
                     "expected_agreement": expected,
                     "cohen_kappa": kappa,
                     "disagreements": disagreements}
    return pd.DataFrame(rows), agreement


# ---------------------------------------------------------------------------
# 2. Sampling frame and maps
# ---------------------------------------------------------------------------
def sampling_frame(labels_path, features_path, reference):
    """Rebuild the strata of the test blocks and check them against the points.

    Returns (label raster, frame mask, {stratum: N_h}, grid)."""
    labels, finite, transform, crs = read_inputs(labels_path, features_path)
    masks = build_strata(labels, finite, "test")
    sizes = {s: int(m.sum()) for s, m in masks.items()}
    if sizes != EXPECTED_TEST_SIZES:
        raise ValueError(f"Stratum sizes {sizes} differ from the ones the points were drawn "
                         f"with {EXPECTED_TEST_SIZES}; the rasters have changed.")
    rows, cols = reference["row"].to_numpy(), reference["col"].to_numpy()
    for stratum, mask in masks.items():
        chosen = (reference["stratum"] == stratum).to_numpy()
        if not mask[rows[chosen], cols[chosen]].all():
            raise ValueError(f"Some points of stratum {stratum} are outside that stratum on the rasters.")
    if not (labels[rows, cols] == reference["hansen_label"].to_numpy()).all():
        raise ValueError("The Hansen label raster does not match hansen_label in validation_strata.csv.")
    frame = masks["clearcut"] | masks["edge"] | masks["stable"]
    return labels, frame, sizes, (labels.shape, crs, transform)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_map(path, frame, grid, expected_sha256=None):
    """A prediction raster, checked: recorded checksum, same grid as the labels,
    and only 0 or 1 inside the sampling frame."""
    if expected_sha256 and sha256(path) != expected_sha256:
        raise ValueError(f"{path} is not the file that was evaluated (SHA-256 differs).")
    with rasterio.open(path) as src:
        if (src.shape, src.crs, src.transform) != grid:
            raise ValueError(f"{path} is not on the grid of the label raster.")
        values = src.read(1)
    if not np.isin(values[frame], (0, 1)).all():
        raise ValueError(f"{path} has values other than 0 and 1 inside the sampling frame.")
    return values


# ---------------------------------------------------------------------------
# 3. Estimates
# ---------------------------------------------------------------------------
def assess_map(map_label, ref_label, stratum, N_h, n_boot=2000, seed=42):
    """Olofsson estimates and bootstrap intervals for one map at the reference points."""
    est = estimate(map_label, ref_label, stratum, N_h, PIXEL_AREA_HA)
    boot = bootstrap(map_label, ref_label, stratum, N_h, n_boot=n_boot, seed=seed)
    result = {name: est[name] for name in METRICS}
    result.update({f"{name}_se": est[f"{name}_se"] for name in WITH_SE})
    for name in WITH_CI:
        _, result[f"{name}_ci_low"], result[f"{name}_ci_high"] = boot[name]
    result["confusion_proportions"] = est["confusion_proportions"]
    result["area_ref_ha"], result["area_ref_ha_se"] = est["area_ref_ha"], est["area_ref_ha_se"]
    return result


def assess_maps(reference, maps, N_h, n_boot=2000, seed=42):
    """One result per map, on the points not labelled 9.

    maps: list of dicts with 'values' (raster indexable by [row, col]) and any
    other fields (method, seed, ...), which are copied to the result."""
    used = reference[reference["ref_label"] != CANNOT_DECIDE]
    rows, cols = used["row"].to_numpy(), used["col"].to_numpy()
    ref, stratum = used["ref_label"].to_numpy(), used["stratum"].to_numpy()
    results = []
    for m in maps:
        at_points = np.asarray(m["values"][rows, cols])
        result = {k: v for k, v in m.items() if k != "values"}
        result.update(n_points=len(used), n_map_clearcut=int((at_points == 1).sum()),
                      n_ref_clearcut=int((ref == 1).sum()), n_agree=int((at_points == ref).sum()))
        result.update(assess_map(at_points, ref, stratum, N_h, n_boot, seed))
        results.append(result)
    return results


def summarize(results):
    """Mean, SD (over seeds), min and max of every metric, per method."""
    rows = []
    for method in dict.fromkeys(r["method"] for r in results):
        group = [r for r in results if r["method"] == method]
        row = {"method": method, "n_maps": len(group),
               "seeds": " ".join(str(r["seed"]) for r in group if r.get("seed") is not None)}
        for name in METRICS + ("map_area_ha",):
            values = np.array([r[name] for r in group], dtype=float)
            row[f"{name}_mean"] = values.mean()
            row[f"{name}_sd"] = values.std(ddof=1) if len(values) > 1 else None
            row[f"{name}_min"], row[f"{name}_max"] = values.min(), values.max()
        rows.append(row)
    return rows


def ranking(summary, metric="f1_mean"):
    """Methods from best to worst by a summary metric; the Hansen labels are left out."""
    rows = [r for r in summary if r["method"] != HANSEN]
    return [r["method"] for r in sorted(rows, key=lambda r: r[metric], reverse=True)]


def compare_methods(reference, maps, N_h, n_boot=2000, seed=42):
    """Paired bootstrap of the difference in F1 between every two methods.

    The F1 of a method is the mean over its seeds. All maps are scored on the same
    resamples of the points (bootstrap_draws with one seed), so in every resample
    both methods are judged on the same points. One row per pair: the method later
    in METHOD_ORDER minus the earlier one, with a 95% percentile interval and the
    share of resamples in which the first method has the higher F1."""
    used = reference[reference["ref_label"] != CANNOT_DECIDE]
    rows, cols = used["row"].to_numpy(), used["col"].to_numpy()
    ref, stratum = used["ref_label"].to_numpy(), used["stratum"].to_numpy()
    f1, draws = {}, {}
    for m in maps:
        at_points = np.asarray(m["values"][rows, cols])
        f1.setdefault(m["method"], []).append(estimate(at_points, ref, stratum, N_h)["f1"])
        draws.setdefault(m["method"], []).append(
            bootstrap_draws(at_points, ref, stratum, N_h, n_boot, seed)[:, F1_DRAW])
    methods = sorted(f1, key=_method_rank)
    out = []
    for i, earlier in enumerate(methods):
        for later in methods[i + 1:]:
            diff = np.mean(draws[later], axis=0) - np.mean(draws[earlier], axis=0)
            diff = diff[~np.isnan(diff)]
            out.append({"method": later, "compared_with": earlier,
                        "f1_difference": np.mean(f1[later]) - np.mean(f1[earlier]),
                        "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                        "share_resamples_higher": float(np.mean(diff > 0)),
                        "n_seeds": len(f1[later]), "n_seeds_compared_with": len(f1[earlier])})
    return out


def evaluate(reference, maps, N_h, n_boot=2000, seed=42):
    """Estimates on all points, and the same estimates without low-confidence points."""
    subsets = {"all_points": reference,
               "without_low_confidence": reference[reference["confidence"] != LOW_CONFIDENCE]}
    out = {}
    for name, subset in subsets.items():
        results = assess_maps(subset, maps, N_h, n_boot, seed)
        summary = summarize(results)
        out[name] = {"results": results, "summary": summary, "f1_ranking": ranking(summary),
                     "f1_differences": compare_methods(subset, maps, N_h, n_boot, seed)}
    return out


# ---------------------------------------------------------------------------
# 4. Run
# ---------------------------------------------------------------------------
def _relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _method_rank(method):
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)


def run(maps_csv=MAPS_CSV, labels_path=LABELS_PATH, features_path=FEATURES_PATH,
        output_dir=None, n_boot=2000, seed=42):
    sheets = {a: read_sheet(path) for a, path in LABEL_SHEETS.items()}
    agreed = pd.read_csv(AGREED_CSV, dtype={"point_id": str}).set_index("point_id")
    reference, agreement = build_reference(
        pd.read_csv(POINTS_CSV, dtype={"point_id": str}),
        pd.read_csv(STRATA_CSV, dtype={"point_id": str}), sheets, agreed)
    labels, frame, N_h, grid = sampling_frame(labels_path, features_path, reference)

    maps = [{"method": HANSEN, "seed": None, "prediction": _relative(labels_path),
             "prediction_sha256": sha256(labels_path), "values": labels,
             "map_area_ha": float((labels[frame] == 1).sum()) * PIXEL_AREA_HA,
             "f1_vs_hansen_labels": None}]
    table = pd.read_csv(maps_csv)
    table = table.assign(rank=table["method"].map(_method_rank)).sort_values(["rank", "seed"])
    for _, entry in table.iterrows():
        path = Path(entry["prediction"])
        path = path if path.is_absolute() else ROOT_DIR / path
        values = read_map(path, frame, grid, entry["prediction_sha256"])
        maps.append({"method": entry["method"], "seed": int(entry["seed"]),
                     "prediction": _relative(path), "prediction_sha256": entry["prediction_sha256"],
                     "values": values,
                     "map_area_ha": float((values[frame] == 1).sum()) * PIXEL_AREA_HA,
                     "f1_vs_hansen_labels": float(entry["f1"])})

    evaluation = evaluate(reference, maps, N_h, n_boot, seed)
    main_set, check = evaluation["all_points"], evaluation["without_low_confidence"]
    results, summary = main_set["results"], main_set["summary"]

    points = reference.drop(columns=["row", "col"]).copy()
    points["used"] = points["ref_label"] != CANNOT_DECIDE
    points["used_without_low"] = points["used"] & (points["confidence"] != LOW_CONFIDENCE)
    for m in maps:
        column = m["method"] if m["seed"] is None else f"{m['method']}_{m['seed']}"
        points[column] = m["values"][reference["row"].to_numpy(), reference["col"].to_numpy()]

    used = reference[reference["ref_label"] != CANNOT_DECIDE]
    confident = used[used["confidence"] != LOW_CONFIDENCE]
    excluded = reference.loc[reference["ref_label"] == CANNOT_DECIDE, "point_id"].tolist()
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "method": "Olofsson et al. (2014) stratified estimators, src/validation/olofsson.py",
        "settings": {"n_boot": n_boot, "bootstrap_seed": seed, "pixel_area_ha": PIXEL_AREA_HA,
                     "positive_class": 1, "split": "test"},
        "inputs": {_relative(p): sha256(p) for p in
                   [POINTS_CSV, STRATA_CSV, *LABEL_SHEETS.values(), AGREED_CSV, maps_csv]},
        "strata": {s: {"N_h": N_h[s],
                       "n_points": int((reference["stratum"] == s).sum()),
                       "n_used": int((used["stratum"] == s).sum()),
                       "n_ref_clearcut": int(((used["stratum"] == s) & (used["ref_label"] == 1)).sum())}
                   for s in STRATA},
        "reference": {
            "n_points": len(reference), "n_used": len(used),
            "n_excluded_cannot_decide": len(excluded), "excluded_points": excluded,
            "n_clearcut": int((used["ref_label"] == 1).sum()),
            "n_not_clearcut": int((used["ref_label"] == 0).sum()),
            "n_agreed_labels": int((reference["label_origin"] == "agreed").sum()),
            "confidence_by_label": {str(k): v for k, v in
                                    used.groupby("ref_label")["confidence"].value_counts()
                                    .unstack(fill_value=0).to_dict(orient="index").items()},
            "clearcut_area_ha": results[0]["area_ref_ha"],
            "clearcut_area_ha_se": results[0]["area_ref_ha_se"],
            "frame_area_ha": sum(N_h.values()) * PIXEL_AREA_HA,
        },
        "annotator_agreement": agreement,
        "results": results,
        "summary": summary,
        "f1_ranking": main_set["f1_ranking"],
        "f1_differences": main_set["f1_differences"],
        "sensitivity_without_low_confidence": {
            "n_points_left_out": len(used) - len(confident),
            "n_used": len(confident),
            "n_clearcut": int((confident["ref_label"] == 1).sum()),
            "n_not_clearcut": int((confident["ref_label"] == 0).sum()),
            "n_used_by_stratum": {s: int((confident["stratum"] == s).sum()) for s in STRATA},
            "clearcut_area_ha": check["results"][0]["area_ref_ha"],
            "clearcut_area_ha_se": check["results"][0]["area_ref_ha_se"],
            "f1_ranking": check["f1_ranking"],
            "f1_ranking_unchanged": check["f1_ranking"] == main_set["f1_ranking"],
            "f1_differences": check["f1_differences"],
            "results": check["results"],
            "summary": check["summary"],
        },
        "notes": [
            "Estimates describe the test blocks only (the sampling frame), not the whole study area.",
            "Strata come from the Hansen labels, so every map is evaluated on the same 300 points; "
            "user's and producer's accuracy use ratio estimators that allow map classes to cut across strata.",
            "Intervals for F1 and IoU are percentile intervals of a stratified bootstrap; "
            "the bootstrap uses the same resamples for every map.",
            "clearcut_area_ha is the reference (adjusted) clear-cut area; it depends only on the "
            "reference labels and the strata, so it is the same for every map.",
            "f1_vs_hansen_labels is the pixel-level F1 against the Hansen labels on the whole "
            "test split, copied from the maps CSV, for comparison.",
            "sensitivity_without_low_confidence repeats every estimate without the points whose "
            "final confidence is low. Leaving points out is not part of the sampling design, so "
            "these numbers show how much the conclusions depend on uncertain labels; they do not "
            "replace the main estimates.",
            "f1_differences come from a paired stratified bootstrap: every map is scored on the "
            "same resamples of the points, and a method's F1 is the mean over its seeds. The "
            "interval shows the uncertainty from the sample of points, not from training "
            "randomness; the SD over seeds in the summary shows the latter.",
        ],
    }

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = ROOT_DIR / "outputs" / f"accuracy_assessment_{stamp}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for suffix, part in (("", main_set), ("_without_low", check)):
        write_csv(output_dir / f"per_map{suffix}.csv",
                  [{**r, "confusion_proportions": json.dumps(_jsonable(r["confusion_proportions"]))}
                   for r in part["results"]], PER_MAP_COLUMNS)
        write_csv(output_dir / f"summary{suffix}.csv", part["summary"], list(part["summary"][0]))
    differences = [{"points": points_used, **row}
                   for points_used, part in (("all", main_set), ("without_low", check))
                   for row in part["f1_differences"]]
    write_csv(output_dir / "f1_differences.csv", differences, list(differences[0]))
    points.to_csv(output_dir / "points.csv", index=False, lineterminator="\n")
    (output_dir / "report.json").write_text(
        json.dumps(_jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output_dir, results, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=Path, default=MAPS_CSV,
                        help="per_model.csv listing the prediction maps (method, seed, prediction, prediction_sha256, f1)")
    parser.add_argument("--labels", type=Path, default=LABELS_PATH, help="Hansen label raster")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature raster (defines the frame)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42, help="bootstrap seed")
    args = parser.parse_args(argv)

    output_dir, results, report = run(args.maps, args.labels, args.features,
                                      args.output_dir, args.n_boot, args.seed)
    ref = report["reference"]
    print(f"Reference: {ref['n_used']} points ({ref['n_clearcut']} clear-cut), "
          f"{ref['n_excluded_cannot_decide']} labelled 9 left out.")
    if report["annotator_agreement"]:
        a = report["annotator_agreement"]
        print(f"Annotators: {a['n_agree']}/{a['n_points']} agree, kappa {a['cohen_kappa']:.2f}.")
    print(f"Clear-cut area in the test blocks: {ref['clearcut_area_ha']:.0f} "
          f"+/- {1.96 * ref['clearcut_area_ha_se']:.0f} ha (95%).")
    check = report["sensitivity_without_low_confidence"]
    print(f"Without low-confidence points: {check['n_used']} points ({check['n_clearcut']} clear-cut), "
          f"area {check['clearcut_area_ha']:.0f} +/- {1.96 * check['clearcut_area_ha_se']:.0f} ha.")
    print(f"{'method':<15}{'seed':>5}  {'F1 [95% CI]':<22}{'UA':>7}{'PA':>7}{'OA':>7}  {'F1 no low':>9}")
    for r, c in zip(results, check["results"]):
        seed = "-" if r["seed"] is None else r["seed"]
        f1 = f"{r['f1']:.3f} [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]"
        print(f"{r['method']:<15}{seed:>5}  {f1:<22}{r['users_accuracy']:>7.3f}"
              f"{r['producers_accuracy']:>7.3f}{r['overall_accuracy']:>7.3f}  {c['f1']:>9.3f}")
    print(f"Ranking by mean F1: {' > '.join(report['f1_ranking'])}; without low-confidence points: "
          f"{' > '.join(check['f1_ranking'])}.")
    print("Paired F1 differences (mean over seeds), 95% CI; all points | without low:")
    for a, c in zip(report["f1_differences"], check["f1_differences"]):
        print(f"  {a['method'] + ' - ' + a['compared_with']:<32}"
              f"{a['f1_difference']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}]  |  "
              f"{c['f1_difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
    print(f"Saved to {_relative(output_dir)}")


if __name__ == "__main__":
    main()
