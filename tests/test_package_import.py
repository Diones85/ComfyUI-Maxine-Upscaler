from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_as_package():
    """Load __init__.py the way ComfyUI loads a custom node package."""

    name = "maxine_upscaler_import_test"
    spec = importlib.util.spec_from_file_location(
        name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not create the package spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PackageImportTests(unittest.TestCase):
    def test_package_imports_without_sdk(self):
        module = load_as_package()
        self.assertIn("MaxineFastUpscale", module.NODE_CLASS_MAPPINGS)
        self.assertIn("MaxineSuperResolution", module.NODE_CLASS_MAPPINGS)
        self.assertIn("MaxineArtifactReduction", module.NODE_CLASS_MAPPINGS)
        self.assertIn("MaxineFastUpscale", module.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("MaxineArtifactReduction", module.NODE_DISPLAY_NAME_MAPPINGS)

    def test_display_names(self):
        module = load_as_package()
        self.assertEqual(
            module.NODE_DISPLAY_NAME_MAPPINGS["MaxineFastUpscale"],
            "Maxine Fast Upscale",
        )
        self.assertEqual(
            module.NODE_DISPLAY_NAME_MAPPINGS["MaxineSuperResolution"],
            "Maxine Super Resolution",
        )


if __name__ == "__main__":
    unittest.main()
