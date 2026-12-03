"""Final energy table, area scaling and crossover areas of the energy scenarios."""
import unittest

import numpy as np
import pandas as pd

from src.validation.energy_scenarios import crossover, method_table, scenarios


def method(name, one_off, per_km2, other=float("nan")):
    return {"method": name, "one_off_wh": one_off, "inference_wh_per_km2": per_km2,
            "inference_wh_per_km2_other_campaign": other}


class ScenarioTests(unittest.TestCase):
    def test_inference_scales_with_area_and_maps(self):
        rows = scenarios([method("cheap", 1.0, 0.01)], {"small": 100.0, "large": 1000.0}, n_maps=(1, 3))
        by_key = {(r["area"], r["n_maps"]): r for r in rows}
        self.assertAlmostEqual(by_key[("small", 1)]["total_wh"], 1.0 + 1.0)
        self.assertAlmostEqual(by_key[("large", 3)]["inference_wh"], 30.0)
        self.assertAlmostEqual(by_key[("large", 3)]["total_kwh"], 0.031)
        self.assertAlmostEqual(by_key[("small", 1)]["one_off_share"], 0.5)

    def test_crossover_where_totals_are_equal(self):
        # "deep" costs 10 Wh more once but 0.02 Wh/km2 less: equal at 500 km2.
        deep, forest = method("deep", 12.0, 0.01), method("forest", 2.0, 0.03)
        [row] = crossover([forest, deep])
        self.assertAlmostEqual(row["crossover_forest_km2"], 500.0)
        self.assertEqual((row["cheaper_below"], row["cheaper_above"]), ("forest", "deep"))
        totals = {r["method"]: r["total_wh"] for r in scenarios([forest, deep], {"a": 500.0}, (1,))}
        self.assertAlmostEqual(totals["deep"], totals["forest"])
        [swapped] = crossover([deep, forest])
        self.assertAlmostEqual(swapped["crossover_forest_km2"], 500.0)
        self.assertEqual(swapped["cheaper_above"], "deep")

    def test_no_crossover_when_one_method_is_cheaper_everywhere(self):
        rows = crossover([method("simple", 0.1, 0.001), method("heavy", 5.0, 0.01),
                          method("missing", 1.0, 0.001, other=0.002)], "inference_wh_per_km2_other_campaign")
        self.assertIsNone(rows[0]["cheaper_below"])          # simple has no other campaign
        [simple_heavy] = crossover([method("simple", 0.1, 0.001), method("heavy", 5.0, 0.01)])
        self.assertIsNone(simple_heavy["crossover_forest_km2"])
        self.assertEqual((simple_heavy["cheaper_below"], simple_heavy["cheaper_above"]), ("simple", "simple"))

    def test_method_table_reads_both_campaigns(self):
        comparison = pd.DataFrame({
            "method": ["threshold", "random_forest", "unet"], "test_f1": [0.5, 0.51, 0.76],
            "tuning_cpu_gpu_wh": [0.3, 0.17, 0.47], "training_cpu_gpu_wh": [0.0, 0.04, 0.03],
            "inference_cpu_gpu_wh": [0.01, 0.02, 0.002], "inference_cpu_gpu_wh_per_km2": [1e-4, 1e-3, 1e-5],
            "total_cpu_gpu_wh": [0.31, 0.23, 0.502], "energy_protocol": ["fixed_seed_42_energy_repeats"] * 3,
            "tuning_protocol": ["x"] * 3})
        energy = pd.DataFrame({
            "method": ["random_forest", "random_forest", "unet"], "phase": ["inference"] * 3,
            "protocol": ["fixed_seed_42_energy_repeats", "different_seeds", "different_seeds"],
            "inference_cpu_gpu_wh_per_km2": [1e-3, 7e-4, 2e-5]})
        accuracy = pd.DataFrame({"method": ["hansen_labels", "threshold", "random_forest", "unet"],
                                 "f1_mean": [0.58, 0.36, 0.42, 0.53]})
        rows = {r["method"]: r for r in method_table(comparison, energy, accuracy, accuracy)}
        self.assertAlmostEqual(rows["random_forest"]["one_off_wh"], 0.21)
        self.assertAlmostEqual(rows["random_forest"]["inference_wh_per_km2_other_campaign"], 7e-4)
        self.assertTrue(np.isnan(rows["threshold"]["inference_wh_per_km2_other_campaign"]))
        self.assertAlmostEqual(rows["unet"]["f1_manual_reference"], 0.53)
        broken = comparison.assign(total_cpu_gpu_wh=[1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "do not add up"):
            method_table(broken, energy, accuracy, accuracy)


if __name__ == "__main__":
    unittest.main()
