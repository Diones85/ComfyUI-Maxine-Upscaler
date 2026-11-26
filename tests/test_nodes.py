from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nodes  # noqa: E402
from maxine_backend import backend_status  # noqa: E402


@unittest.skipIf(
    backend_status()["installed"],
    "Maxine SDK is installed; the missing-SDK path is not applicable.",
)
class MissingSdkTests(unittest.TestCase):
    def test_upscale_reports_actionable_error(self):
        node = nodes.MaxineFastUpscale()
        image = torch.rand((1, 64, 64, 3), dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            node.upscale(image, "2x", 0.4)
        self.assertIn("Maxine", str(context.exception))

    def test_super_resolution_reports_actionable_error(self):
        node = nodes.MaxineSuperResolution()
        image = torch.rand((1, 96, 96, 3), dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            node.super_resolution(image, "2x", "1")
        self.assertIn("Maxine", str(context.exception))

    def test_artifact_reduction_reports_actionable_error(self):
        node = nodes.MaxineArtifactReduction()
        image = torch.rand((1, 96, 96, 3), dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            node.artifact_reduction(image, "0")
        self.assertIn("Maxine", str(context.exception))



class RegistrationTests(unittest.TestCase):
    """Independent of the SDK: mappings must exist on every machine."""

    def test_mappings_are_registered(self):
        self.assertIn("MaxineFastUpscale", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MaxineSuperResolution", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MaxineArtifactReduction", nodes.NODE_CLASS_MAPPINGS)

    def test_display_names_cover_every_node(self):
        for name in nodes.NODE_CLASS_MAPPINGS:
            self.assertIn(name, nodes.NODE_DISPLAY_NAME_MAPPINGS)

    def test_legacy_modes_are_documented_pair(self):
        self.assertEqual(nodes.SUPER_RES_MODE_CHOICES, ("0", "1"))


if __name__ == "__main__":
    unittest.main()
