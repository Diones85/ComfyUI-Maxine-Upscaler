"""Regression test: ModelDir must reach the SDK session.

On the real runtime 0.7.6 the TRT filters failed with "file could not be found"
because the backend passed config.model_dir (None) instead of the directory
discovered next to NVVideoEffects.dll.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import maxine_backend as backend  # noqa: E402
from config import Config  # noqa: E402


def run_with_fake_libs(config: Config) -> dict:
    instance = backend.Backend(config)
    fake_libs = SimpleNamespace(
        version="0.7.6.0", model_dir=Path("discovered/models")
    )
    with (
        mock.patch.object(backend, "_load_libraries", return_value=fake_libs),
        mock.patch.object(backend, "find_sdk_root", return_value=Path("sdk")),
        mock.patch.object(backend, "ensure_capacity"),
        mock.patch.object(backend, "_Session") as session_cls,
    ):
        session_cls.return_value.process.return_value = np.zeros(
            (2, 2, 4), dtype=np.uint8
        )
        instance.run("super_res", np.zeros((2, 2, 4), dtype=np.uint8), 4, 4, mode=1)
    return session_cls.call_args.kwargs


class ModelDirPropagationTests(unittest.TestCase):
    def test_discovered_model_dir_reaches_session(self):
        kwargs = run_with_fake_libs(Config())
        self.assertEqual(kwargs["model_dir"], Path("discovered/models"))

    def test_explicit_model_dir_wins(self):
        kwargs = run_with_fake_libs(Config(model_dir=Path("custom/models")))
        self.assertEqual(kwargs["model_dir"], Path("custom/models"))


if __name__ == "__main__":
    unittest.main()
