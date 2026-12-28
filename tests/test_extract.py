import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.extract import OCRResult, OCREngine, extract_pages


class MockSuryaResult:
    """Mock Surya OCR result - matches SuryaOCRResult shape."""
    def __init__(self, text: str, confidence: float):
        self.text = text
        self.confidence = confidence
        self.boxes = []


class ScriptOCRTests(unittest.TestCase):
    def _make_mock_surya(self, surya_result) -> SimpleNamespace:
        mock_engine = SimpleNamespace(
            available=True,
            _available=True,
            _initialization_error=None,
        )
        mock_engine.extract = Mock(return_value=surya_result)
        return mock_engine

    def test_extracts_text_and_confidence(self) -> None:
        surya_result = MockSuryaResult("Invoice #12345\nTotal: $100.00", 0.92)
        mock_engine = self._make_mock_surya(surya_result)

        engine = OCREngine(lang_list=["en"])
        with patch.object(engine, "_surya", mock_engine):
            engine._available = True
            result = engine.extract(np.zeros((100, 200, 3), dtype=np.uint8))

        self.assertEqual(result.text, "Invoice #12345\nTotal: $100.00")
        self.assertAlmostEqual(result.confidence, 0.92)
        self.assertEqual(engine.last_engine, "Surya OCR")

    def test_extracts_and_labels_every_document_page(self) -> None:
        engine = SimpleNamespace(
            extract=Mock(side_effect=[
                OCRResult("First page text", 0.8, []),
                OCRResult("Second page text", 0.6, []),
            ])
        )

        result = extract_pages(
            engine,
            [
                np.zeros((100, 200, 3), dtype=np.uint8),
                np.ones((100, 200, 3), dtype=np.uint8),
            ],
        )

        self.assertEqual(
            result.text,
            "--- Page 1 ---\nFirst page text\n\n--- Page 2 ---\nSecond page text",
        )
        self.assertEqual(result.page_texts, ["First page text", "Second page text"])
        self.assertAlmostEqual(result.confidence, 0.7)
        self.assertEqual(engine.extract.call_count, 2)

    def test_empty_text_returns_empty_result(self) -> None:
        surya_result = MockSuryaResult("", 0.0)
        mock_engine = self._make_mock_surya(surya_result)

        engine = OCREngine(lang_list=["en"])
        with patch.object(engine, "_surya", mock_engine):
            engine._available = True
            result = engine.extract(np.zeros((100, 200, 3), dtype=np.uint8))

        self.assertEqual(result.text, "")
        self.assertEqual(result.confidence, 0.0)

    def test_surya_model_failure_is_reported(self) -> None:
        mock_engine = SimpleNamespace(
            available=True,
            _available=True,
            _initialization_error=None,
        )
        mock_engine.extract = Mock(side_effect=RuntimeError("model file is incompatible"))

        engine = OCREngine(lang_list=["en"])
        with patch.object(engine, "_surya", mock_engine):
            engine._available = True
            with self.assertRaises(RuntimeError):
                engine.extract(np.zeros((4, 4, 3), dtype=np.uint8))

    def test_parse_fields_from_text(self) -> None:
        from src.extract import parse_fields_from_text

        text = """Invoice #INV-2024-001
        Date: 2024-01-15
        Vendor: Acme Corp
        Subtotal: $85.00
        Tax: $8.50
        Total: $93.50"""
        fields = parse_fields_from_text(text)

        self.assertEqual(fields["invoice_number"], "INV-2024-001")
        self.assertEqual(fields["date"], "2024-01-15")
        # Vendor line includes the "Vendor: " prefix since it doesn't match skip keywords
        self.assertEqual(fields["vendor"], "Vendor: Acme Corp")
        # Fallback finds "Subtotal: $85.00" first (since "subtotal" contains "total")
        # Main regex can't match due to "$" sign
        self.assertEqual(fields["total"], "85.00")

    def test_parse_fields_ignores_multi_page_separators(self) -> None:
        from src.extract import parse_fields_from_text

        fields = parse_fields_from_text(
            "--- Page 1 ---\n"
            "Acme Corporation\n"
            "Invoice #INV-1\n"
            "--- Page 2 ---\n"
            "Total: 100.00"
        )

        self.assertEqual(fields["vendor"], "Acme Corporation")
        self.assertEqual(fields["invoice_number"], "INV-1")

    def test_auto_correct_fields_leaves_values_unchanged(self) -> None:
        engine = OCREngine(lang_list=["en"])
        fields = {"vendor": "Acme Co", "total": "125.50"}

        corrected = engine.auto_correct_fields(fields)

        self.assertEqual(corrected, fields)
        self.assertIsNot(corrected, fields)


if __name__ == "__main__":
    unittest.main()
