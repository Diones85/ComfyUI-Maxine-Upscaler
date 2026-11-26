from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import image_utils as iu  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_two_times_keeps_ratio(self):
        geometry = iu.compute_geometry(1920, 1080, "2x")
        self.assertEqual((geometry.width_out, geometry.height_out), (3840, 2160))

    def test_four_thirds_uses_exact_rational(self):
        geometry = iu.compute_geometry(1920, 1080, "4/3x")
        self.assertEqual((geometry.width_out, geometry.height_out), (2560, 1440))

    def test_rejects_indivisible_width(self):
        with self.assertRaises(iu.ImageValidationError):
            iu.compute_geometry(1919, 1080, "4/3x")

    def test_rejects_unknown_scale(self):
        with self.assertRaises(iu.ImageValidationError):
            iu.compute_geometry(64, 64, "8x")

    def test_super_resolution_minimum_size(self):
        geometry = iu.compute_geometry(64, 64, "2x")
        with self.assertRaises(iu.ImageValidationError):
            iu.check_super_resolution_limits(geometry, 0)

    def test_super_resolution_rejects_large_three_x(self):
        geometry = iu.compute_geometry(1920, 1080, "3x")
        with self.assertRaises(iu.ImageValidationError):
            iu.check_super_resolution_limits(geometry, 0)


class ImageConversionTests(unittest.TestCase):
    def test_to_rgba_does_not_modify_input(self):
        source = torch.tensor(
            [
                [[1.5, -0.5, 0.25], [0.0, 1.0, 0.5]],
                [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
            ],
            dtype=torch.float32,
        ).unsqueeze(0)
        snapshot = source.clone()
        rgba = iu.to_rgba_u8(source[0])
        self.assertEqual(rgba.shape, (2, 2, 4))
        self.assertEqual(int(rgba[0, 0, 0]), 255)
        self.assertEqual(int(rgba[0, 0, 1]), 0)
        self.assertEqual(int(rgba[0, 0, 3]), 255)
        self.assertTrue(torch.equal(source, snapshot))

    def test_rgba_round_trip(self):
        rgba = torch.tensor(
            [[[[255, 0, 0, 255], [0, 128, 255, 255]]]], dtype=torch.uint8
        ).numpy()[0]
        output = torch.zeros((1, 1, 2, 3), dtype=torch.float32)
        iu.rgba_u8_to_tensor(rgba, output, 0)
        self.assertAlmostEqual(float(output[0, 0, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(output[0, 0, 1, 2]), 1.0, places=6)
        self.assertAlmostEqual(float(output[0, 0, 1, 1]), 128 / 255, places=6)

    def test_validate_image_moves_and_casts(self):
        source = torch.rand((2, 8, 8, 3), dtype=torch.float64)
        tensor = iu.validate_image(source)
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(tensor.is_contiguous())

    def test_validate_image_rejects_bad_channels(self):
        with self.assertRaises(iu.ImageValidationError):
            iu.validate_image(torch.zeros((1, 8, 8, 4)))

    def test_validate_image_rejects_nan(self):
        tensor = torch.zeros((1, 8, 8, 3))
        tensor[0, 0, 0, 0] = float("nan")
        with self.assertRaises(iu.ImageValidationError):
            iu.validate_image(tensor)


if __name__ == "__main__":
    unittest.main()
