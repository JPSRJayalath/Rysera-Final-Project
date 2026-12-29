import unittest

import numpy as np

from src.camera_preview import PREVIEW_SIZES, preview_width, rotate_preview


class CameraPreviewTests(unittest.TestCase):
    def test_rotation_preserves_pixels_and_cycles(self):
        frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        rotated = rotate_preview(frame, 90)
        self.assertEqual(rotated.shape, (3, 2, 3))
        np.testing.assert_array_equal(rotate_preview(rotated, 270), frame)
        np.testing.assert_array_equal(rotate_preview(frame, 180), frame[::-1, ::-1])
        with self.assertRaises(ValueError):
            rotate_preview(frame, 45)

    def test_preview_width_respects_orientation(self):
        landscape = np.zeros((1080, 1920, 3), dtype=np.uint8)
        portrait = rotate_preview(landscape, 90)
        for size in PREVIEW_SIZES.values():
            self.assertEqual(preview_width(landscape, size), size)
            self.assertLess(preview_width(portrait, size), size)


if __name__ == '__main__':
    unittest.main()
