"""P3-09: final energy table, and energy extrapolated from the study area to larger forest areas.

Run from the repository root:

    python -m src.validation.energy_scenarios

What it does:
  1. Builds one row per method with its accuracy (F1 against the Hansen labels on
     the test split, and F1 against the manual reference) and its measured
     CPU+GPU energy: tuning, training and inference, inference per km2 of forest.
  2. Scales the energy to larger forest areas. Tuning and training are one-off
     costs: the model trained in the study area is reused. Inference grows with the
     forest area and with the number of maps made (for example one map per year).
       study area   the eligible forest of the study area (243 km2), as measured
       Romania      6 981.62 thousand ha of forest (2020)
       EU-27        159 558.29 thousand ha of forest (2020)
     Both areas come from the European Parliament fact sheet "The European Union
     and forests" (04-2026), table "Basic data on EU forests (EU-27, 2020)",
     source Eurostat and DG AGRI.
  3. Finds, for every two methods, the forest area above which the method with
     the larger one-off cost becomes cheaper in total, because its inference
     costs less per km2. This is done with the inference energy of the main
     campaign and, as a check, with the other measurement campaign.
  4. Writes outputs/energy_scenarios_<timestamp>/:
       methods.csv     the final table, one row per method
       scenarios.csv   energy per method, forest area and number of maps
       crossover.csv   forest area at which two methods cost the same
       report.json     all of the above, plus inputs, area sources and notes
"""
import argparse
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.validation.assess_accuracy import _jsonable, _relative, sha256
from src.validation.metrics import ROOT_DIR
from src.validation.sample_points import write_csv

COMPARISON_DIR = ROOT_DIR / "outputs" / "comparison_fixedseed_20261201_192448_387691"
ACCURACY_DIR = ROOT_DIR / "outputs" / "accuracy_assessment_20261203_204438_255994"
METHODS = ("threshold", "random_forest", "unet")
MAIN_PROTOCOL = "fixed_seed_42_energy_repeats"
KM2_PER_THOUSAND_HA = 10.0
REGIONS_KM2 = {"romania": 6981.62 * KM2_PER_THOUSAND_HA,
               "eu27": 159558.29 * KM2_PER_THOUSAND_HA}
AREA_SOURCE = ("European Parliament, fact sheet 'The European Union and forests' (04-2026), "
               "table 'Basic data on EU forests (EU-27, 2020)', column 'Forests/Wooded land area "
               "(1 000 hectare, 2020)'; source Eurostat and DG AGRI. "
               "https://www.europarl.europa.eu/factsheets/en/sheet/105/the-european-union-and-forests")
N_MAPS = (1, 10)
INFERENCE_SOURCES = {"main_campaign": "inference_wh_per_km2",
                     "other_campaign": "inference_wh_per_km2_other_campaign"}


# ---------------------------------------------------------------------------
# 1. Final table
# ---------------------------------------------------------------------------
def method_table(comparison, energy_by_phase, accuracy, accuracy_without_low):
    """One row per method: accuracy and measured energy (Wh, system CPU+GPU)."""
    comparison = comparison.set_index("method")
    accuracy = accuracy.set_index("method")
    accuracy_without_low = accuracy_without_low.set_index("method")
    rows = []
    for method in METHODS:
        c = comparison.loc[method]
        other = energy_by_phase[(energy_by_phase["method"] == method)
                                & (energy_by_phase["phase"] == "inference")
                                & (energy_by_phase["protocol"] != MAIN_PROTOCOL)]
        if len(other) > 1:
            raise ValueError(f"{method}: more than one other inference campaign.")
        tuning, training = float(c["tuning_cpu_gpu_wh"]), float(c["training_cpu_gpu_wh"])
        rows.append({
            "method": method,
            "f1_hansen_test": float(c["test_f1"]),
            "f1_manual_reference": float(accuracy.at[method, "f1_mean"]),
            "f1_manual_reference_without_low": float(accuracy_without_low.at[method, "f1_mean"]),
            "tuning_wh": tuning,
            "training_wh": training,
            "one_off_wh": tuning + training,
            "inference_wh": float(c["inference_cpu_gpu_wh"]),
            "inference_wh_per_km2": float(c["inference_cpu_gpu_wh_per_km2"]),
            "inference_wh_per_km2_other_campaign":
                float(other["inference_cpu_gpu_wh_per_km2"].iloc[0]) if len(other) else float("nan"),
            "total_wh": float(c["total_cpu_gpu_wh"]),
            "energy_protocol": c["energy_protocol"],
            "tuning_protocol": c["tuning_protocol"],
        })
    for row in rows:
        if not np.isclose(row["one_off_wh"] + row["inference_wh"], row["total_wh"]):
            raise ValueError(f"{row['method']}: phases do not add up to the total.")
    return rows


# ---------------------------------------------------------------------------
# 2. Scenarios
# ---------------------------------------------------------------------------
def scenarios(methods, areas_km2, n_maps=N_MAPS):
    """Energy of each method for each forest area and number of maps (model trained once)."""
    rows = []
    for area, km2 in areas_km2.items():
        for n in n_maps:
            for m in methods:
                inference = m["inference_wh_per_km2"] * km2 * n
                total = m["one_off_wh"] + inference
                rows.append({"area": area, "forest_area_km2": km2, "n_maps": n, "method": m["method"],
                             "one_off_wh": m["one_off_wh"], "inference_wh": inference,
                             "total_wh": total, "total_kwh": total / 1000,
                             "one_off_share": m["one_off_wh"] / total})
    return rows


def crossover(methods, per_km2_key="inference_wh_per_km2"):
    """Forest area mapped (km2, for one map) at which two methods cost the same in total.

    The method with the larger one-off cost is cheaper above that area only if its
    inference also costs less per km2; otherwise one method is cheaper at every area."""
    rows = []
    for a, b in combinations(methods, 2):
        one_off = a["one_off_wh"] - b["one_off_wh"]          # total_a - total_b = one_off - area * per_km2
        per_km2 = b[per_km2_key] - a[per_km2_key]
        row = {"method": a["method"], "compared_with": b["method"]}
        if not (np.isfinite(one_off) and np.isfinite(per_km2)):
            row.update(crossover_forest_km2=None, cheaper_below=None, cheaper_above=None)
        elif one_off * per_km2 > 0:
            larger, smaller = (a, b) if one_off > 0 else (b, a)
            row.update(crossover_forest_km2=one_off / per_km2,
                       cheaper_below=smaller["method"], cheaper_above=larger["method"])
        else:
            cheaper = a if one_off <= 0 and per_km2 >= 0 else b
            row.update(crossover_forest_km2=None,
                       cheaper_below=cheaper["method"], cheaper_above=cheaper["method"])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3. Run
# ---------------------------------------------------------------------------
def run(comparison_dir=COMPARISON_DIR, accuracy_dir=ACCURACY_DIR, output_dir=None, n_maps=N_MAPS):
    comparison_dir, accuracy_dir = Path(comparison_dir), Path(accuracy_dir)
    inputs = [comparison_dir / "comparison.csv", comparison_dir / "energy_by_phase.csv",
              comparison_dir / "report.json", accuracy_dir / "summary.csv",
              accuracy_dir / "summary_without_low.csv"]
    methods = method_table(*(pd.read_csv(p) for p in (inputs[0], inputs[1], inputs[3], inputs[4])))
    study_km2 = json.loads(inputs[2].read_text())["eligible_area_km2"]
    areas = {"study_area": study_km2, **REGIONS_KM2}
    table = scenarios(methods, areas, n_maps)
    cross = [{"inference_source": name, **row}
             for name, key in INFERENCE_SOURCES.items() for row in crossover(methods, key)]

    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "inputs": {_relative(p): sha256(p) for p in inputs},
        "forest_area_km2": areas,
        "forest_area_sources": {"study_area": "eligible forest pixels of the study area "
                                              "(comparison report.json, eligible_area_km2)",
                                "romania": AREA_SOURCE, "eu27": AREA_SOURCE},
        "methods": methods,
        "scenarios": table,
        "crossover": cross,
        "notes": [
            "Energy is the system-wide CPU+GPU estimate of powermetrics on one laptop (Apple M2 Max, "
            "32 GB), not wall-plug energy. Idle consumption is not subtracted; loading and saving "
            "files are excluded.",
            "Building the Sentinel-2 composites in Google Earth Engine and downloading them are not "
            "measured and not included; over large areas they may cost more than the models.",
            "Inference energy is assumed to grow in proportion to the forest area, on the same "
            "hardware and settings (RF with n_jobs=2 on the CPU, U-Net on the GPU through MPS).",
            "Tuning and training are counted once: the model trained in the study area is reused "
            "elsewhere without retraining. How accurate it would be elsewhere is not tested.",
            "Romania and EU-27 areas are forest areas in national statistics, whose definition of "
            "forest differs from the Hansen tree cover >= 30% mask used in the study area.",
            "The inference energy of RF and U-Net differed by -33% and -27% between measurement "
            "sessions; crossover areas are given for both campaigns.",
        ],
    }

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = ROOT_DIR / "outputs" / f"energy_scenarios_{stamp}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "methods.csv", methods, list(methods[0]))
    write_csv(output_dir / "scenarios.csv", table, list(table[0]))
    write_csv(output_dir / "crossover.csv", cross, list(cross[0]))
    (output_dir / "report.json").write_text(
        json.dumps(_jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output_dir, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison-dir", type=Path, default=COMPARISON_DIR)
    parser.add_argument("--accuracy-dir", type=Path, default=ACCURACY_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-maps", type=int, nargs="+", default=list(N_MAPS),
                        help="numbers of maps made with one trained model (default: 1 10)")
    args = parser.parse_args(argv)
    output_dir, report = run(args.comparison_dir, args.accuracy_dir, args.output_dir, tuple(args.n_maps))

    print(f"{'method':<15}{'F1 Hansen':>10}{'F1 manual':>10}{'one-off Wh':>12}{'Wh/km2':>12}")
    for m in report["methods"]:
        print(f"{m['method']:<15}{m['f1_hansen_test']:>10.3f}{m['f1_manual_reference']:>10.3f}"
              f"{m['one_off_wh']:>12.4f}{m['inference_wh_per_km2']:>12.2e}")
    print("Total Wh for one map (model trained once):")
    for area, km2 in report["forest_area_km2"].items():
        totals = [r for r in report["scenarios"] if r["area"] == area and r["n_maps"] == 1]
        print(f"  {area:<11}{km2:>12,.0f} km2  " + "  ".join(f"{r['method']} {r['total_wh']:.3f}" for r in totals))
    print("Crossover (forest km2 per map at which two methods cost the same):")
    for r in report["crossover"]:
        where = (f"{r['crossover_forest_km2']:,.0f} km2: {r['cheaper_below']} cheaper below, "
                 f"{r['cheaper_above']} above" if r["crossover_forest_km2"] is not None
                 else f"none, {r['cheaper_below']} always cheaper" if r["cheaper_below"] else "not measured")
        print(f"  [{r['inference_source']}] {r['method']} vs {r['compared_with']}: {where}")
    print(f"Saved to {_relative(output_dir)}")


if __name__ == "__main__":
    main()
