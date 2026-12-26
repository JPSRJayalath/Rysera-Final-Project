"""Local Surya OCR adapter for surya-ocr 0.24.1."""
from __future__ import annotations

from dataclasses import dataclass
import os
from html.parser import HTMLParser
from typing import Optional

import numpy as np


class _TextReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "div", "tr", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"p", "div", "tr", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    reader = _TextReader()
    reader.feed(html)
    return "\n".join(line.strip() for line in "".join(reader.parts).splitlines() if line.strip())


@dataclass
class SuryaOCRResult:
    text: str
    confidence: Optional[float]
    language: str
    boxes: list


class SuryaOCREngine:
    """Use Surya full page recognition. Language is recorded as a review hint."""
    def __init__(self, languages=None, gpu=False, handwriting=False):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.handwriting = handwriting
        self._predictor = None
        self._initialized = False
        self._adapter = None
        adapter_path = os.environ.get("RYSERA_SURYA_ADAPTER")
        if adapter_path:
            from src.surya_finetune import LocalBlockAdapter
            self._adapter = LocalBlockAdapter(adapter_path)

    @property
    def available(self):
        return self._predictor is not None

    @property
    def initialized(self):
        return self._initialized

    def extract(self, image: np.ndarray) -> SuryaOCRResult:
        import cv2
        from PIL import Image

        if self._predictor is None:
            try:
                from surya.recognition import RecognitionPredictor
                self._predictor = RecognitionPredictor()
                self._initialized = True
            except ImportError as exc:
                self._initialized = True
                raise RuntimeError("Install the pinned surya-ocr dependency before extracting.") from exc

        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.handwriting:
            # Preserve faint pen strokes. Avoid hard binarization and heavy denoising.
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray)
            if max(gray.shape) < 1600:
                gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        page = self._predictor([Image.fromarray(rgb)], full_page=True)[0]
        blocks = sorted(page.blocks, key=lambda block: block.reading_order)
        boxes = []
        texts = []
        confidences = []
        scale_x = image.shape[1] / rgb.shape[1]
        scale_y = image.shape[0] / rgb.shape[0]
        for block in blocks:
            if block.error:
                raise RuntimeError("Surya could not recognize a page block. Check the inference backend.")
            if block.skipped:
                continue
            html = block.html
            if self._adapter is not None:
                x0, y0, x1, y1 = map(int, block.bbox)
                crop = rgb[max(0, y0):y1, max(0, x0):x1]
                if crop.size:
                    html = self._adapter.recognize(Image.fromarray(crop))
            text = html_to_text(html)
            if not text:
                continue
            bbox = list(block.bbox)
            bbox = [bbox[0] * scale_x, bbox[1] * scale_y, bbox[2] * scale_x, bbox[3] * scale_y]
            boxes.append({"bbox": bbox, "text": text, "confidence": block.confidence})
            texts.append(text)
            if block.confidence is not None:
                confidences.append(float(block.confidence))
        return SuryaOCRResult("\n".join(texts),
                              sum(confidences) / len(confidences) if confidences else None,
                              ", ".join(self.languages), boxes)
