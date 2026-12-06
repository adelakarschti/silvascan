"""Helpers of the paper figures: choice of the example window and class coding."""
import unittest

import numpy as np

from src.figures.before_after import as_classes, choose_window


class ChooseWindowTests(unittest.TestCase):
    def test_window_with_most_clearcut_fully_inside_test(self):
        labels = np.zeros((6, 6), dtype=np.uint8)
        labels[0:2, 4:6] = 1                       # 4 px, but the window would cross column 5
        labels[3, 1] = labels[3, 2] = labels[4, 2] = 1
        test = np.ones((6, 6), dtype=bool)
        test[:, 5] = False
        self.assertEqual(choose_window(labels, test, size=2, step=1), (3, 1))
        self.assertEqual(choose_window(labels, np.ones((6, 6), dtype=bool), size=2, step=1), (0, 4))

    def test_no_window_inside_test(self):
        with self.assertRaisesRegex(ValueError, "No window"):
            choose_window(np.zeros((4, 4)), np.zeros((4, 4), dtype=bool), size=2, step=1)


class ClassTests(unittest.TestCase):
    def test_other_values_are_excluded(self):
        values = np.array([[0, 1], [255, 9]], dtype=np.uint8)
        np.testing.assert_array_equal(as_classes(values), [[0, 1], [2, 2]])


if __name__ == "__main__":
    unittest.main()
