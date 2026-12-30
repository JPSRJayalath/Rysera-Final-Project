"""QR Code and Barcode detection using OpenCV (built-in detectors).
Includes local heuristics to classify whether scanned data is usable
for invoice/bill records (no cloud AI, runs on any PC).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import cv2
import re


def barcode_candidate_from_text(text: str) -> str:
    """Read a possible printed barcode from OCR for review."""
    match = re.search(r"\*\s*(\d{8,14})\s*\*", text)
    if not match:
        match = re.search(r"(?m)^\s*(\d{8,14})\s*\(\s*[A-Za-z0-9]+\s*\)\s*$", text)
    return match.group(1) if match else ""
import numpy as np


@dataclass
class QRBarcodeResult:
    """Result of QR/Barcode detection."""
    qr_text: str
    barcode_text: str
    all_text: str  # combined human-readable text
    usable: bool  # local AI/heuristic: is the data useful for records?
    data_type: str  # classified type: url, invoice, product, phone, email, text, unknown
    confidence: str  # high, medium, low


def _classify_data(data: str) -> tuple[str, str, bool]:
    """Classify scanned QR/barcode data using local heuristics.

    Returns (data_type, confidence, usable).
    No cloud AI — pure pattern matching that runs on any PC.
    """
    if not data or not data.strip():
        return "unknown", "low", False

    d = data.strip()
    lower = d.lower()

    # --- URL ---
    if re.match(r"^https?://", lower) or re.match(r"^www\.", lower):
        return "url", "high", True

    # --- Email ---
    if re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", d):
        return "email", "high", True

    # --- Phone ---
    if re.match(r"^\+?[\d\s\-\(\)]{7,}$", d):
        return "phone", "medium", True

    # --- Invoice number pattern (alphanumeric with dashes/slashes, 4+ chars) ---
    if re.match(r"^[A-Za-z0-9][A-Za-z0-9\-/]{3,}$", d) and not re.match(r"^https?://", lower):
        return "invoice", "medium", True

    # --- Product / SKU code (alphanumeric, 6+ chars, mixed letters and digits) ---
    if re.match(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9\-]{6,}$", d):
        return "product", "medium", True

    # --- Numeric code (barcode-like, 8+ digits) ---
    if re.match(r"^\d{8,}$", d):
        return "barcode", "medium", True

    # --- Short alphanumeric reference (4-10 chars) ---
    if re.match(r"^[A-Za-z0-9]{4,10}$", d):
        return "reference", "medium", True

    # --- Longer free text (could be useful notes) ---
    if len(d) >= 5:
        return "text", "low", True

    return "unknown", "low", False


def detect_qr_barcode(image: np.ndarray) -> QRBarcodeResult:
    """Detect QR codes and barcodes in an image using OpenCV.

    Uses OpenCV's built-in QRCodeDetector and (when available) the
    barcode_BarcodeDetector. Includes local heuristics to classify
    whether the scanned data is usable for invoice/bill records.
    """
    qr_text = ""
    barcode_text = ""
    qr_usable = False
    barcode_usable = False
    qr_type = "unknown"
    barcode_type = "unknown"
    qr_conf = "low"
    barcode_conf = "low"

    # --- QR Code detection (always available in OpenCV) ---
    try:
        qr_detector = cv2.QRCodeDetector()
        qr_data, _, _ = qr_detector.detectAndDecode(image)
        if qr_data:
            qr_text = qr_data.strip()
            qr_type, qr_conf, qr_usable = _classify_data(qr_text)
    except Exception:
        pass

    # --- Barcode detection (OpenCV contrib module; may be unavailable) ---
    try:
        barcode_detector = cv2.barcode_BarcodeDetector()
        barcode_data, _, _ = barcode_detector.detectAndDecode(image)
        if barcode_data:
            if isinstance(barcode_data, (list, tuple)):
                barcode_text = str(barcode_data[0]).strip()
            else:
                barcode_text = str(barcode_data).strip()
            barcode_type, barcode_conf, barcode_usable = _classify_data(barcode_text)
    except Exception:
        pass

    # --- Build combined human-readable text ---
    parts = []
    if qr_text:
        parts.append(f"QR Code: {qr_text}")
    if barcode_text:
        parts.append(f"Barcode: {barcode_text}")

    # --- Overall usability: usable if either QR or barcode is usable ---
    usable = qr_usable or barcode_usable

    # --- Pick the best data type and confidence ---
    if qr_usable and barcode_usable:
        # Prefer QR if both usable
        data_type = qr_type
        confidence = qr_conf
    elif qr_usable:
        data_type = qr_type
        confidence = qr_conf
    elif barcode_usable:
        data_type = barcode_type
        confidence = barcode_conf
    else:
        data_type = "unknown"
        confidence = "low"

    return QRBarcodeResult(
        qr_text=qr_text,
        barcode_text=barcode_text,
        all_text="\n".join(parts),
        usable=usable,
        data_type=data_type,
        confidence=confidence,
    )
