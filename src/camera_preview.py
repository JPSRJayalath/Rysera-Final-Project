"""Display helpers for external camera previews."""

import cv2
import numpy as np

PREVIEW_SIZES = {"Small": 480, "Medium": 800, "Large": 1200}


def rotate_preview(frame: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate a frame clockwise in 90-degree steps."""
    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if degrees == 0:
        return frame
    if degrees not in rotations:
        raise ValueError("Rotation must be 0, 90, 180 or 270 degrees.")
    return cv2.rotate(frame, rotations[degrees])


def preview_width(frame: np.ndarray, longest_side: int) -> int:
    """Choose a display width that keeps portrait previews manageable."""
    height, width = frame.shape[:2]
    return max(1, round(longest_side * width / max(height, width)))
