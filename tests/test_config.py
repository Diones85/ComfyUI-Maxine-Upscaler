from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


class SdkDiscoveryTests(unittest.TestCase):
    def test_resolve_layout_for_flat_install(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "NVVideoEffects.dll").write_bytes(b"not a real dll")
            (root / "NVCVImage.dll").write_bytes(b"not a real dll")
            (root / "models").mkdir()
            layout = config.resolve_layout(root, config.Config())
            self.assertEqual(layout.bin_dir, root.resolve())
            self.assertEqual(layout.model_dir, (root / "models").resolve())
            self.assertTrue(layout.main_dll.is_file())

    def test_resolve_layout_for_bin_install(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "bin").mkdir()
            (root / "bin" / "NVVideoEffects.dll").write_bytes(b"x")
            (root / "bin" / "models").mkdir()
            layout = config.resolve_layout(root, config.Config())
            self.assertEqual(layout.bin_dir, (root / "bin").resolve())
            self.assertEqual(layout.model_dir, (root / "bin" / "models").resolve())

    def test_status_never_raises(self):
        status = config.sdk_status()
        self.assertIn("installed", status)
        self.assertIsInstance(status["installed"], bool)


if __name__ == "__main__":
    unittest.main()
