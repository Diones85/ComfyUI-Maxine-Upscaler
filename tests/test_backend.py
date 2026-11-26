from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import maxine_backend as backend  # noqa: E402


class StructLayoutTests(unittest.TestCase):
    def test_struct_size_is_64_bytes_on_x64(self):
        self.assertEqual(ctypes.sizeof(backend.NvCVImage), 64)

    def test_field_offsets_match_header(self):
        image = backend.NvCVImage()
        self.assertEqual(backend.NvCVImage.pixels.offset, 32)
        self.assertEqual(backend.NvCVImage.deletePtr.offset, 40)
        self.assertEqual(backend.NvCVImage.deleteProc.offset, 48)
        self.assertEqual(backend.NvCVImage.bufferBytes.offset, 56)
        self.assertEqual(backend.NvCVImage.gpuMem.offset, 24)
        self.assertEqual(backend.NvCVImage.colorspace.offset, 25)
        self.assertEqual(backend.NvCVImage.reserved.offset, 26)
        self.assertEqual(image.width, 0)


class RowCopyTests(unittest.TestCase):
    def _image(self, width: int, height: int, pitch: int):
        buffer = (ctypes.c_ubyte * (pitch * height))()
        image = backend.NvCVImage()
        image.width = width
        image.height = height
        image.pitch = pitch
        image.pixels = ctypes.cast(buffer, ctypes.c_void_p)
        return image, buffer

    def test_tight_copy_round_trip(self):
        width, height = 4, 3
        image, _buffer = self._image(width, height, width * 4)
        rgba = np.arange(width * height * 4, dtype=np.uint8).reshape(height, width, 4)
        backend._copy_rows_into(image, rgba)
        result = backend._read_rows(image)
        np.testing.assert_array_equal(result, rgba)

    def test_padded_pitch_round_trip(self):
        width, height = 3, 2
        pitch = width * 4 + 8
        image, _buffer = self._image(width, height, pitch)
        rgba = np.arange(width * height * 4, dtype=np.uint8).reshape(height, width, 4)
        backend._copy_rows_into(image, rgba)
        result = backend._read_rows(image)
        np.testing.assert_array_equal(result, rgba)

    def test_rejects_mismatched_shape(self):
        image, _buffer = self._image(4, 4, 16)
        with self.assertRaises(ValueError):
            backend._copy_rows_into(image, np.zeros((2, 2, 4), dtype=np.uint8))

    def test_non_contiguous_input_is_accepted(self):
        width, height = 3, 2
        image, _buffer = self._image(width, height, width * 4)
        source = np.zeros((height, width * 2, 4), dtype=np.uint8)
        source[:, ::2] = np.arange(
            width * height * 4, dtype=np.uint8
        ).reshape(height, width, 4)
        view = source[:, ::2]
        self.assertFalse(view.flags.c_contiguous)
        backend._copy_rows_into(image, view)
        np.testing.assert_array_equal(backend._read_rows(image), view)


class StatusTests(unittest.TestCase):
    def test_backend_status_does_not_load_dll(self):
        status = backend.backend_status()
        self.assertIn("installed", status)
        self.assertFalse(status["loaded"])


if __name__ == "__main__":
    unittest.main()
