from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import image_utils as iu  # noqa: E402
import maxine_backend as backend  # noqa: E402
from memory_manager import estimate_session_bytes  # noqa: E402


class ArtifactReductionGeometryTests(unittest.TestCase):
    def test_same_size_geometry_preserves_resolution(self):
        geometry = iu.same_size_geometry(320, 180)
        self.assertEqual((geometry.width_out, geometry.height_out), (320, 180))
        self.assertEqual(geometry.scale_label, "1x")
        iu.check_artifact_reduction_limits(geometry)

    def test_rejects_too_small_input(self):
        with self.assertRaises(iu.ImageValidationError):
            iu.check_artifact_reduction_limits(iu.same_size_geometry(64, 64))

    def test_rejects_above_1080p(self):
        with self.assertRaises(iu.ImageValidationError):
            iu.check_artifact_reduction_limits(iu.same_size_geometry(2560, 1440))


class LegacySelectorTests(unittest.TestCase):
    def test_effect_selectors_match_installed_runtime(self):
        self.assertEqual(backend.EFFECT_SELECTORS["super_res"], "SuperRes")
        self.assertEqual(
            backend.EFFECT_SELECTORS["artifact_reduction"], "ArtifactReduction"
        )
        self.assertIn("SuperRes", backend.BGR_PLANAR_F32_SELECTORS)
        self.assertIn("ArtifactReduction", backend.BGR_PLANAR_F32_SELECTORS)
        self.assertNotIn("Upscale", backend.BGR_PLANAR_F32_SELECTORS)

    def test_enum_values_match_public_header(self):
        self.assertEqual(backend.NVCV_BGR, 5)
        self.assertEqual(backend.NVCV_F32, 7)
        self.assertEqual(backend.NVCV_PLANAR, 1)

    def test_planar_float_buffers_increase_gpu_estimate(self):
        rgba = estimate_session_bytes(320, 180, 640, 360)
        planar = estimate_session_bytes(320, 180, 640, 360, planar_f32=True)
        expected_extra = 12 * (320 * 180 + 640 * 360)
        self.assertEqual(planar.gpu_bytes - rgba.gpu_bytes, expected_extra)
        self.assertEqual(planar.cpu_bytes, rgba.cpu_bytes)


if __name__ == "__main__":
    unittest.main()
