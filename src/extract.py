"""Text extraction using Surya OCR (multilingual).

Surya OCR is the sole OCR engine — it handles English, Tamil, Sinhala,
and 90+ languages natively. No other OCR backends are used.

Self-learning: when users correct extracted fields, the image + original
Reviewed fields can teach repeated corrections. Reviewed image blocks can
be used for offline Surya fine tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import re
import numpy as np

# Surya OCR is required
from src.surya_ocr import SuryaOCREngine as _SuryaOCREngine


@dataclass
class OCRResult:
    text: str
    confidence: Optional[float]
    boxes: list  # list of (bbox, text, conf)
    page_texts: list[str] | None = None


class OCREngine:
    def __init__(
        self,
        lang_list: Optional[list[str]] = None,
        gpu: bool = False,
        model_storage_directory: Optional[str] = None,
        handwriting: bool = False,
    ):
        self.lang_list = lang_list or ["en"]
        self.gpu = gpu
        self.model_storage_directory = model_storage_directory or "./models"
        self.handwriting = handwriting
        self._surya = None
        self._available = False
        self._initialized = False
        self._initialization_error: Optional[Exception] = None
        self.last_engine: Optional[str] = None
        self.last_warning: Optional[str] = None
        self.last_boxes: list = []

        # Initialize Surya immediately so it's ready on first extract()
        self._init_reader()

    def _init_reader(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        try:
            self._surya = _SuryaOCREngine(
                languages=self.lang_list,
                gpu=self.gpu,
                handwriting=self.handwriting,
            )
            self._available = True
            self.last_engine = "Surya OCR"
        except Exception as exc:  # pragma: no cover - model/runtime failure
            self._surya = None
            self._initialization_error = exc

    @property
    def available(self) -> bool:
        return self._available

    @property
    def initialized(self) -> bool:
        return self._initialized

    def extract(self, image: np.ndarray) -> OCRResult:
        self.last_engine = None
        self.last_warning = None

        if not self._initialized:
            self._init_reader()
        if self._surya is not None and self._available:
            result = self._surya.extract(image)
            self.last_engine = "Surya OCR"
            self.last_boxes = result.boxes
            return OCRResult(
                text=result.text,
                confidence=result.confidence,
                boxes=result.boxes,
            )

        # No engine available
        if self._initialization_error is not None:
            raise RuntimeError(
                f"Surya OCR could not load for {', '.join(self.lang_list)}: "
                f"{self._initialization_error}"
            ) from self._initialization_error
        return self._extract_fallback(image)

    def _extract_fallback(self, image: np.ndarray) -> OCRResult:
        """No-OCR fallback: returns empty text so the user can type manually."""
        return OCRResult(
            text="",
            confidence=0.0,
            boxes=[],
        )

    def auto_correct_fields(
        self, fields: dict[str, str]
    ) -> dict[str, str]:
        """Apply repeated corrections learned from reviewed fields."""
        from src.self_learning import apply_corrections
        return apply_corrections(fields)


def extract_pages(engine: OCREngine, images: list[np.ndarray]) -> OCRResult:
    """Extract a document page by page, preserving page labels and block locations."""
    if not images:
        raise ValueError("At least one page image is required for OCR.")
    if len(images) == 1:
        result = engine.extract(images[0])
        return OCRResult(
            text=result.text,
            confidence=result.confidence,
            boxes=result.boxes,
            page_texts=[result.text],
        )

    page_results = [engine.extract(image) for image in images]
    text = "\n\n".join(
        f"--- Page {page_number} ---\n{result.text}"
        for page_number, result in enumerate(page_results, start=1)
    )
    confidences = [
        result.confidence
        for result in page_results
        if result.confidence is not None
    ]
    boxes = [
        {**box, "page_index": page_index}
        for page_index, result in enumerate(page_results)
        for box in result.boxes
    ]
    return OCRResult(
        text=text,
        confidence=sum(confidences) / len(confidences) if confidences else None,
        boxes=boxes,
        page_texts=[result.text for result in page_results],
    )


# Field keys the app expects
FIELD_KEYS = [
    "vendor",
    "address",
    "invoice_number",
    "date",
    "subtotal",
    "tax",
    "total",
    "phone_number",
    "qr_code",
    "barcode",
    "notes",
]

DEFAULT_FIELD_CONF = 0.0


def parse_fields_from_text(text: str) -> dict[str, str]:
    """Lightweight regex-based field extraction from raw OCR text.

    Seeds FIELD_KEYS with best-guess values so the reviewer can correct them.
    """
    fields = {key: "" for key in FIELD_KEYS}
    if not text:
        return fields

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not re.fullmatch(r"--- Page \d+ ---", line.strip(), re.IGNORECASE)
    ]
    joined = " ".join(lines)

    # --- Date ---
    date_patterns = [
        r"\b(\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2})\b",
        r"\b(\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4})\b",
        r"\b([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})\b",
        r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
    ]
    for pat in date_patterns:
        m = re.search(pat, joined)
        if m:
            fields["date"] = m.group(1)
            break

    # --- Invoice number ---
    inv_patterns = [
        r"(?i)invoice\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Za-z0-9\-/]+)",
        r"(?i)inv\.?\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Za-z0-9\-/]+)",
        r"(?i)bill\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Za-z0-9\-/]+)",
    ]
    for pat in inv_patterns:
        m = re.search(pat, joined)
        if m:
            fields["invoice_number"] = m.group(1).strip()
            break

    # --- PO number ---
    po_patterns = [
        r"(?i)p\.?o\.?\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Za-z0-9\-/]+)",
        r"(?i)purchase\s+order\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Za-z0-9\-/]+)",
    ]
    for pat in po_patterns:
        m = re.search(pat, joined)
        if m:
            fields["po_number"] = m.group(1).strip()
            break

    # --- Monetary values ---
    money_pattern = r"(?i)(?:total|subtotal|tax|amount|balance|grand\s+total)\s*[:#]?\s*([\d,]+\.\d{2})"
    money_matches = re.findall(money_pattern, joined)

    if money_matches:
        if len(money_matches) == 1:
            fields["total"] = money_matches[0]
        elif len(money_matches) == 2:
            fields["subtotal"] = money_matches[0]
            fields["total"] = money_matches[1]
        else:
            fields["subtotal"] = money_matches[0]
            fields["tax"] = money_matches[1] if len(money_matches) >= 2 else ""
            fields["total"] = money_matches[-1]

    if not fields.get("total"):
        for ln in lines:
            ln_lower = ln.lower()
            if any(k in ln_lower for k in ("total", "amount due", "balance due")):
                m = re.search(r"([\d,]+\.\d{2})", ln)
                if m:
                    fields["total"] = m.group(1)
                    break
    if not fields.get("subtotal"):
        for ln in lines:
            if "subtotal" in ln.lower():
                m = re.search(r"([\d,]+\.\d{2})", ln)
                if m:
                    fields["subtotal"] = m.group(1)
                    break
    if not fields.get("tax"):
        for ln in lines:
            if any(k in ln.lower() for k in ("tax", "vat", "gst")):
                m = re.search(r"([\d,]+\.\d{2})", ln)
                if m:
                    fields["tax"] = m.group(1)
                    break

    # --- Vendor ---
    skip_starts = ("invoice", "bill", "receipt", "tax", "total", "date", "po ", "p.o.")
    vendor = ""
    for ln in lines:
        ln_lower = ln.lower()
        if any(ln_lower.startswith(s) for s in skip_starts):
            continue
        if re.search(r"[\d,]+\.\d{2}", ln):
            continue
        vendor = ln
        break
    if vendor:
        fields["vendor"] = vendor

    # --- Notes ---
    fields["notes"] = text[:500]

    return fields


def parse_line_items_from_text(text: str) -> list[dict]:
    """Extract line items from invoice/bill OCR text.

    Handles common patterns like:
        01 9556 GENTS T-SHIRT 3395.00 X 1 3395.00
        01 GENTS T-SHIRT 3395.00 1 3395.00

    Returns a list of dicts with keys: line_no, product, price, qty, amount.
    """
    import re

    items: list[dict] = []
    if not text:
        return items

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    skip_keywords = (
        "ln", "product", "price", "qty", "amount", "item", "description",
        "unit", "total", "subtotal", "tax", "grand", "balance", "date",
        "invoice", "no:", "operator", "unit:", "sri lanka", "www.", "+",
        "card", "master", "visa", "exchange", "refund", "thanks", "system",
    )

    for line in lines:
        line_lower = line.lower()

        # Skip header / separator / short keyword lines
        if len(line) < 8:
            continue
        if any(kw in line_lower for kw in skip_keywords) and len(line) < 50:
            continue
        if re.fullmatch(r"[-=_~*#]+", line.strip()):
            continue

        # Pattern 1: number product price X qty amount
        m = re.match(
            r"^(\d+)\s+(.+?)\s+([\d,]+\.\d{2})\s*[Xx]\s*(\d+)\s+([\d,]+\.\d{2})$",
            line,
        )
        if m:
            items.append({
                "line_no": m.group(1),
                "product": m.group(2).strip(),
                "price": m.group(3),
                "qty": m.group(4),
                "amount": m.group(5),
            })
            continue

        # Pattern 2: number product price qty amount (no X)
        m = re.match(
            r"^(\d+)\s+(.+?)\s+([\d,]+\.\d{2})\s+(\d{1,4})\s+([\d,]+\.\d{2})$",
            line,
        )
        if m:
            items.append({
                "line_no": m.group(1),
                "product": m.group(2).strip(),
                "price": m.group(3),
                "qty": m.group(4),
                "amount": m.group(5),
            })

    return items
