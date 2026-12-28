"""File upload handling and local image enhancement (deskew, contrast, crop)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"


def ensure_upload_dir() -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOAD_DIR


def save_uploaded_file(uploaded) -> str:
    """Save a Streamlit UploadedFile to the uploads dir and return the path."""
    ensure_upload_dir()
    dest = UPLOAD_DIR / uploaded.name
    # Avoid overwriting: append a suffix if file exists
    if dest.exists():
        stem = dest.stem
        suffix = dest.suffix
        i = 1
        while True:
            cand = UPLOAD_DIR / f"{stem}_{i}{suffix}"
            if not cand.exists():
                dest = cand
                break
            i += 1
    dest.write_bytes(uploaded.getbuffer())
    return str(dest)


def load_document_pages(path: str, dpi: int = 300) -> list[np.ndarray]:
    """Load an image or render every PDF page as a BGR numpy array."""
    img = cv2.imread(path)
    if img is not None:
        return [img]
    if Path(path).suffix.lower() != ".pdf":
        raise FileNotFoundError(f"Could not load image: {path}")
    if dpi <= 0:
        raise ValueError("PDF render DPI must be greater than zero.")

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
    except ImportError:
        raise FileNotFoundError(
            f"Could not load image: {path}. PDF support requires 'pymupdf'."
        )
    except Exception as exc:  # pragma: no cover
        raise FileNotFoundError(f"Could not load PDF: {path} ({exc})") from exc

    try:
        if doc.page_count == 0:
            raise ValueError("The PDF contains no pages.")
        scale = dpi / 72
        matrix = fitz.Matrix(scale, scale)
        pages: list[np.ndarray] = []
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif pix.n == 1:
                img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
            else:
                raise ValueError(f"Unsupported PDF pixel format with {pix.n} channels.")
            pages.append(img)
        return pages
    except Exception as exc:
        raise FileNotFoundError(f"Could not render PDF: {path} ({exc})") from exc
    finally:
        doc.close()


def load_image(path: str) -> np.ndarray:
    """Load an image from disk, or the first page of a PDF, as BGR."""
    return load_document_pages(path)[0]


def enhance_image(img: np.ndarray) -> np.ndarray:
    """Auto image enhancement: grayscale -> denoise -> contrast (CLAHE) -> threshold."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Mild denoise to keep text edges
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    # Contrast-limited adaptive histogram equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    # Otsu binarization for clean OCR input
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def deskew(img: np.ndarray) -> np.ndarray:
    """Deskew a document image using text-line angle detection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    if abs(angle) < 0.5 or abs(angle) > 15:
        return img
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def to_pil(img_bgr: np.ndarray) -> Image.Image:
    """Convert BGR numpy array to RGB PIL Image."""
    if img_bgr.ndim == 2:
        return Image.fromarray(img_bgr)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def resize_for_display(img: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Resize image so the longest side <= max_dim (keeps aspect ratio)."""
    h, w = img.shape[:2]
    scale = min(max_dim / h, max_dim / w, 1.0)
    if scale < 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img
