"""Document framing and focus assessment for live camera frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

QualityColor = Literal["red", "yellow", "green"]


@dataclass(frozen=True)
class FrameAssessment:
    color: QualityColor
    message: str
    document_corners: tuple[tuple[int, int], ...] | None
    sharpness: float


def assess_document_frame(frame: np.ndarray) -> FrameAssessment:
    """Assess whether a document is framed, visible, and reasonably in focus."""
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Camera frame must be a grayscale or BGR image.")
    if not gray.size:
        raise ValueError("Camera frame must not be empty.")

    height, width = gray.shape
    preview_gray = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(preview_gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < width * height * 0.12:
            continue
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(corners) == 4 and cv2.isContourConvex(corners):
            candidates.append((area, corners.reshape(4, 2)))

    if not candidates:
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        for mask in (binary, cv2.bitwise_not(binary)):
            regions, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for region in regions:
                x, y, region_width, region_height = cv2.boundingRect(region)
                if (
                    x <= 1
                    or y <= 1
                    or x + region_width >= width - 1
                    or y + region_height >= height - 1
                ):
                    continue
                area = cv2.contourArea(region)
                if area < width * height * 0.12:
                    continue
                perimeter = cv2.arcLength(region, True)
                corners = cv2.approxPolyDP(region, 0.02 * perimeter, True)
                if len(corners) == 4 and cv2.isContourConvex(corners):
                    candidates.append((area, corners.reshape(4, 2)))

    if not candidates:
        return FrameAssessment(
            "red", "Move the whole page into the guide.", None, sharpness
        )

    _, corners = max(candidates, key=lambda item: item[0])
    left = int(corners[:, 0].min())
    right = int(corners[:, 0].max())
    top = int(corners[:, 1].min())
    bottom = int(corners[:, 1].max())
    area_ratio = cv2.contourArea(corners.reshape(-1, 1, 2)) / (width * height)
    margin = min(left, top, width - right, height - bottom)
    center_x = float(corners[:, 0].mean()) / width
    center_y = float(corners[:, 1].mean()) / height
    points = tuple((int(x), int(y)) for x, y in corners)

    if margin < min(width, height) * 0.015 or area_ratio > 0.92:
        return FrameAssessment(
            "red", "Keep every edge of the page in view.", points, sharpness
        )
    if not (0.1 <= center_x <= 0.9 and 0.1 <= center_y <= 0.9):
        return FrameAssessment(
            "yellow", "Center the page inside the guide.", points, sharpness
        )
    if sharpness < 80:
        return FrameAssessment(
            "yellow", "Hold still and let the image come into focus.", points, sharpness
        )
    return FrameAssessment("green", "Page is clear and ready.", points, sharpness)


def draw_document_guide(frame: np.ndarray, assessment: FrameAssessment) -> np.ndarray:
    """Return a copy of a camera frame with a color-coded document guide."""
    result = frame.copy()
    height, width = result.shape[:2]
    colors: dict[QualityColor, tuple[int, int, int]] = {
        "red": (0, 0, 255),
        "yellow": (0, 220, 255),
        "green": (0, 255, 0),
    }
    color = colors[assessment.color]
    if assessment.document_corners:
        corners = np.asarray(assessment.document_corners, dtype=np.int32)
        cv2.polylines(result, [corners], True, color, 3, cv2.LINE_AA)
    else:
        cv2.rectangle(
            result,
            (int(width * 0.08), int(height * 0.08)),
            (int(width * 0.92), int(height * 0.92)),
            color,
            3,
            cv2.LINE_AA,
        )
    cv2.putText(
        result,
        assessment.message,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    return result


def encode_jpeg(frame: np.ndarray, quality: int = 98) -> bytes:
    """Encode a BGR camera frame as JPEG bytes."""
    success, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not success:
        raise RuntimeError("Could not encode the camera frame as a JPEG.")
    return encoded.tobytes()
