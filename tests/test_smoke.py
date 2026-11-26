from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.smoke_test import make_frame  # noqa: E402


class SmokeFrameTests(unittest.TestCase):
    def test_frame_is_rgba8_and_deterministic(self):
        first = make_frame(64, 48)
        second = make_frame(64, 48)
        self.assertEqual(first.shape, (48, 64, 4))
        self.assertEqual(first.dtype, np.uint8)
        np.testing.assert_array_equal(first, second)

    def test_frame_has_signal_and_opaque_alpha(self):
        frame = make_frame(64, 48)
        self.assertTrue(np.all(frame[..., 3] == 255))
        self.assertGreater(float(frame[..., :3].std()), 1.0)


if __name__ == "__main__":
    unittest.main()
