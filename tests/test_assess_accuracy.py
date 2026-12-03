"""Reference labels, map checks and stratified estimates of the accuracy assessment."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from sklearn.metrics import cohen_kappa_score

from src.validation.assess_accuracy import (HANSEN, assess_map, assess_maps, build_reference, cohen_kappa,
                                            compare_methods, evaluate, read_map, sha256, summarize)
from src.validation.olofsson import bootstrap, bootstrap_draws


def sheet(rows):
    return pd.DataFrame(rows, columns=["point_id", "ref_label", "confidence"]).set_index("point_id")


def small_design():
    """Four main points (two double-labelled) and one practice point."""
    points = pd.DataFrame({
        "point_id": ["V1", "V2", "V3", "V4"], "row": [0, 0, 1, 1], "col": [0, 1, 0, 1],
        "assigned_to": ["A", "A", "B", "B"], "second_label_by": ["B", None, "A", None]})
    strata = pd.DataFrame({
        "point_id": ["P1", "V1", "V2", "V3", "V4"],
        "set": ["practice", "main", "main", "main", "main"],
        "stratum": ["edge", "clearcut", "stable", "clearcut", "stable"],
        "hansen_label": [0, 1, 0, 1, 0]})
    sheets = {
        "A": sheet([("P1", 1, "high"), ("V1", 1, "high"), ("V2", 0, "high"), ("V3", 1, "medium")]),
        "B": sheet([("P1", 0, "high"), ("V1", 0, "medium"), ("V3", 1, "high"), ("V4", 9, "low")])}
    agreed = pd.DataFrame({"point_id": ["V1"], "label_david": [1], "label_adela": [0],
                           "ref_label": [0], "confidence": ["low"]}).set_index("point_id")
    return points, strata, sheets, agreed


class ReferenceTests(unittest.TestCase):
    def test_owner_label_unless_agreed(self):
        reference, agreement = build_reference(*small_design())
        reference = reference.set_index("point_id")
        self.assertEqual(list(reference.index), ["V1", "V2", "V3", "V4"])   # practice point left out
        self.assertEqual(reference.loc["V1", "ref_label"], 0)                # agreed label, not A's 1
        self.assertEqual(reference.loc["V1", "confidence"], "low")
        self.assertEqual(reference.loc["V1", "label_origin"], "agreed")
        self.assertEqual(reference.loc["V3", "ref_label"], 1)                # B owns it, A agreed
        self.assertEqual(reference.loc["V3", "confidence"], "high")          # owner's confidence
        self.assertEqual(reference.loc["V4", "ref_label"], 9)
        self.assertEqual(agreement["n_points"], 2)
        self.assertEqual(agreement["n_agree"], 1)
        self.assertEqual(agreement["disagreements"],
                         [{"point_id": "V1", "label_A": 1, "label_B": 0, "agreed_label": 0}])

    def test_unresolved_disagreement_fails(self):
        points, strata, sheets, agreed = small_design()
        with self.assertRaisesRegex(ValueError, "no agreed label"):
            build_reference(points, strata, sheets, agreed.drop(index="V1"))

    def test_agreed_file_must_match_the_sheets(self):
        points, strata, sheets, agreed = small_design()
        wrong = agreed.copy()
        wrong.loc["V1", "label_adela"] = 1
        with self.assertRaisesRegex(ValueError, "label_adela"):
            build_reference(points, strata, sheets, wrong)
        extra = pd.concat([agreed, pd.DataFrame(
            {"label_david": [1], "label_adela": [1], "ref_label": [1], "confidence": ["high"]},
            index=pd.Index(["V3"], name="point_id"))])
        with self.assertRaisesRegex(ValueError, "did not disagree"):
            build_reference(points, strata, sheets, extra)

    def test_missing_label_fails(self):
        points, strata, sheets, agreed = small_design()
        sheets["B"] = sheets["B"].drop(index="V4")
        with self.assertRaisesRegex(ValueError, "V4 has no label"):
            build_reference(points, strata, sheets, agreed)

    def test_kappa_matches_sklearn(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2, 60)
        b = np.where(rng.random(60) < 0.8, a, 1 - a)
        observed, _, kappa = cohen_kappa(a, b)
        self.assertAlmostEqual(observed, np.mean(a == b))
        self.assertAlmostEqual(kappa, cohen_kappa_score(a, b))


class EstimateTests(unittest.TestCase):
    def test_points_are_weighted_by_stratum_size(self):
        # Stratum "a" (100 px) is mapped clear-cut, stratum "b" (900 px) is not.
        # Simple counting would give producer's accuracy 3/4; weighting gives
        # 0.1*0.75 / (0.1*0.75 + 0.9*0.25) = 0.25.
        map_label = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        ref_label = np.array([1, 1, 1, 0, 0, 0, 0, 1])
        stratum = np.array(["a"] * 4 + ["b"] * 4)
        result = assess_map(map_label, ref_label, stratum, {"a": 100, "b": 900}, n_boot=200)
        self.assertAlmostEqual(result["users_accuracy"], 0.75)
        self.assertAlmostEqual(result["producers_accuracy"], 0.25)
        self.assertAlmostEqual(result["f1"], 0.375)
        self.assertAlmostEqual(result["overall_accuracy"], 0.75)
        self.assertAlmostEqual(result["area_ref_ha"], 0.3 * 1000 * 0.01)
        self.assertLessEqual(result["f1_ci_low"], result["f1"])
        self.assertGreaterEqual(result["f1_ci_high"], result["f1"])

    def test_cannot_decide_points_are_left_out(self):
        reference = pd.DataFrame({
            "row": [0, 0, 0, 0, 1, 1, 1, 1, 1], "col": [0, 1, 2, 3, 0, 1, 2, 3, 4],
            "stratum": ["a"] * 4 + ["b"] * 5,
            "ref_label": [1, 1, 1, 0, 0, 0, 0, 1, 9]})
        raster = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 1]])
        N_h = {"a": 100, "b": 900}
        [result] = assess_maps(reference, [{"method": "m", "seed": 1, "values": raster}], N_h, n_boot=50)
        self.assertEqual(result["n_points"], 8)
        self.assertEqual(result["method"], "m")
        self.assertNotIn("values", result)
        self.assertAlmostEqual(result["producers_accuracy"], 0.25)   # same as without the 9 point
        self.assertEqual(result["n_map_clearcut"], 4)
        self.assertEqual(result["n_agree"], 6)

    def test_sensitivity_check_leaves_out_low_confidence_points(self):
        reference = pd.DataFrame({
            "row": [0] * 6 + [1] * 6, "col": list(range(6)) * 2,
            "stratum": ["a"] * 6 + ["b"] * 6,
            "ref_label": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
            "confidence": ["high"] * 5 + ["low"] + ["high"] * 5 + ["low"]})
        good = np.array([[1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0]])   # misses only the low point in b
        weak = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]])   # finds only the low point in b
        maps = [{"method": HANSEN, "seed": None, "values": good, "map_area_ha": 1.0},
                {"method": "weak", "seed": 1, "values": weak, "map_area_ha": 1.0},
                {"method": "good", "seed": 1, "values": good, "map_area_ha": 1.0}]
        out = evaluate(reference, maps, {"a": 100, "b": 900}, n_boot=50)
        self.assertEqual([r["n_points"] for r in out["all_points"]["results"]], [12, 12, 12])
        self.assertEqual([r["n_points"] for r in out["without_low_confidence"]["results"]], [10, 10, 10])
        self.assertEqual(out["all_points"]["f1_ranking"], ["good", "weak"])   # Hansen left out
        self.assertEqual(out["without_low_confidence"]["f1_ranking"], ["good", "weak"])
        # With all points, "good" misses the low-confidence clear-cut in b:
        # (0.1*4/6 + 0.9*1/6) / (0.1*4/6 + 0.9*2/6) = 1.3 / 2.2. Without it, "good" is right everywhere.
        self.assertAlmostEqual(out["all_points"]["results"][2]["producers_accuracy"], 1.3 / 2.2)
        good_check = out["without_low_confidence"]["results"][2]
        self.assertAlmostEqual(good_check["producers_accuracy"], 1.0)
        self.assertAlmostEqual(good_check["users_accuracy"], 1.0)

    def paired_design(self):
        """Clear-cuts at a0-a3, b4, b5. U-Net finds everything the threshold finds, and more."""
        reference = pd.DataFrame({
            "row": [0] * 6 + [1] * 6, "col": list(range(6)) * 2, "stratum": ["a"] * 6 + ["b"] * 6,
            "ref_label": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1], "confidence": ["high"] * 12})
        threshold = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        unet_1 = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]])
        unet_2 = np.array([[1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0]])
        maps = [{"method": "unet", "seed": 1, "values": unet_1},
                {"method": "threshold", "seed": 1, "values": threshold},
                {"method": "unet", "seed": 2, "values": unet_2}]
        return reference, maps, {"a": 100, "b": 900}

    def test_maps_share_bootstrap_resamples(self):
        reference, maps, N_h = self.paired_design()
        args = (reference["ref_label"].to_numpy(), reference["stratum"].to_numpy(), N_h, 300, 7)
        rows, cols = reference["row"].to_numpy(), reference["col"].to_numpy()
        weak = bootstrap_draws(maps[1]["values"][rows, cols], *args)
        strong = bootstrap_draws(maps[0]["values"][rows, cols], *args)
        # Same points in every resample: the map with more hits and no extra
        # false alarms can never have the lower F1.
        self.assertTrue(np.all(strong[:, 2] >= weak[:, 2] - 1e-12))
        self.assertTrue(np.any(strong[:, 2] > weak[:, 2]))
        summary = bootstrap(maps[0]["values"][rows, cols], *args)
        self.assertAlmostEqual(summary["f1"][1], np.nanpercentile(strong[:, 2], 2.5))

    def test_paired_difference_between_methods(self):
        reference, maps, N_h = self.paired_design()
        [row] = compare_methods(reference, maps, N_h, n_boot=300)
        self.assertEqual((row["method"], row["compared_with"]), ("unet", "threshold"))
        self.assertEqual((row["n_seeds"], row["n_seeds_compared_with"]), (2, 1))
        results = {(r["method"], r["seed"]): r["f1"] for r in assess_maps(reference, maps, N_h, n_boot=10)}
        expected = (results[("unet", 1)] + results[("unet", 2)]) / 2 - results[("threshold", 1)]
        self.assertAlmostEqual(row["f1_difference"], expected)
        self.assertGreaterEqual(row["ci_low"], 0)
        self.assertGreater(row["share_resamples_higher"], 0.9)

    def test_summary_over_seeds(self):
        results = [{"method": "rf", "seed": s, "overall_accuracy": 0.9, "users_accuracy": 0.5,
                    "producers_accuracy": 0.8, "f1": f, "iou": 0.4, "map_area_ha": 10.0}
                   for s, f in [(42, 0.6), (43, 0.7)]]
        results.append({**results[0], "method": "threshold"})
        rf, threshold = summarize(results)
        self.assertEqual(rf["seeds"], "42 43")
        self.assertAlmostEqual(rf["f1_mean"], 0.65)
        self.assertAlmostEqual(rf["f1_sd"], np.std([0.6, 0.7], ddof=1))
        self.assertIsNone(threshold["f1_sd"])


class MapTests(unittest.TestCase):
    def write(self, path, values, transform=from_origin(0, 30, 10, 10)):
        with rasterio.open(path, "w", driver="GTiff", width=3, height=3, count=1, dtype="uint8",
                           crs="EPSG:32635", transform=transform) as dst:
            dst.write(np.asarray(values, dtype="uint8"), 1)

    def test_checks_checksum_grid_and_frame(self):
        frame = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
        grid = ((3, 3), rasterio.crs.CRS.from_epsg(32635), from_origin(0, 30, 10, 10))
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / "good.tif"
            self.write(good, [[1, 0, 255], [0, 1, 255], [255, 255, 255]])   # 255 only outside the frame
            values = read_map(good, frame, grid, sha256(good))
            self.assertEqual(values[1, 1], 1)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_map(good, frame, grid, "0" * 64)
            moved = Path(directory) / "moved.tif"
            self.write(moved, np.zeros((3, 3)), from_origin(10, 30, 10, 10))
            with self.assertRaisesRegex(ValueError, "grid"):
                read_map(moved, frame, grid)
            holes = Path(directory) / "holes.tif"
            self.write(holes, [[1, 255, 0], [0, 1, 0], [0, 0, 0]])
            with self.assertRaisesRegex(ValueError, "other than 0 and 1"):
                read_map(holes, frame, grid)


if __name__ == "__main__":
    unittest.main()
