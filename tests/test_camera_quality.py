import unittest

import cv2
import numpy as np

from src.camera_quality import assess_document_frame, draw_document_guide


class CameraQualityTests(unittest.TestCase):
    def _clear_document(self) -> np.ndarray:
        image = np.full((400, 600, 3), 35, dtype=np.uint8)
        cv2.rectangle(image, (100, 45), (500, 355), (245, 245, 245), -1)
        cv2.rectangle(image, (100, 45), (500, 355), (0, 0, 0), 5)
        cv2.putText(
            image,
            "INVOICE",
            (150, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            3,
        )
        return image

    def test_clear_document_is_green_and_overlay_marks_its_edges(self):
        image = self._clear_document()

        assessment = assess_document_frame(image)
        overlay = draw_document_guide(image, assessment)

        self.assertEqual(assessment.color, "green")
        self.assertIsNotNone(assessment.document_corners)
        self.assertEqual(overlay.shape, image.shape)
        self.assertFalse(np.array_equal(overlay, image))

    def test_blurry_document_is_yellow(self):
        image = cv2.GaussianBlur(self._clear_document(), (41, 41), 0)

        self.assertEqual(assess_document_frame(image).color, "yellow")

    def test_clear_phone_resolution_document_is_green(self):
        image = cv2.resize(
            self._clear_document(),
            (1920, 1080),
            interpolation=cv2.INTER_CUBIC,
        )

        self.assertEqual(assess_document_frame(image).color, "green")

    def test_scene_without_document_is_red(self):
        image = np.full((300, 400, 3), 80, dtype=np.uint8)

        self.assertEqual(assess_document_frame(image).color, "red")


if __name__ == "__main__":
    unittest.main()
