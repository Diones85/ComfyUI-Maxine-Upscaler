from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.benchmark as benchmark  # noqa: E402


class BenchmarkHelperTests(unittest.TestCase):
    def test_make_image_shape_and_range(self):
        image = benchmark.make_image(90, 90)
        self.assertEqual(image.shape, (90, 90, 3))
        self.assertEqual(image.dtype, np.float32)
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)

    def test_make_image_is_deterministic(self):
        first = benchmark.make_image(64, 64, seed=7)
        second = benchmark.make_image(64, 64, seed=7)
        np.testing.assert_array_equal(first, second)

    def test_to_rgba_sets_opaque_alpha(self):
        rgba = benchmark.to_rgba(np.zeros((4, 5, 3), dtype=np.float32))
        self.assertEqual(rgba.shape, (4, 5, 4))
        self.assertTrue(np.all(rgba[..., 3] == 255))
        self.assertTrue(np.all(rgba[..., :3] == 0))

    def test_summarize_uses_median(self):
        summary = benchmark.summarize([10.0, 30.0, 20.0])
        self.assertEqual(summary["median_ms"], 20.0)
        self.assertEqual(summary["min_ms"], 10.0)
        self.assertEqual(summary["max_ms"], 30.0)


if __name__ == "__main__":
    unittest.main()
