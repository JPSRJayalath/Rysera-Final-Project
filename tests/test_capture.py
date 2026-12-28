import tempfile
import unittest
from pathlib import Path

import fitz
import numpy as np

from src.capture import load_document_pages, load_image


class DocumentPageLoadingTests(unittest.TestCase):
    def test_loads_every_pdf_page_and_keeps_load_image_first_page_behavior(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "multiple-pages.pdf"
            document = fitz.open()
            for color in ((1, 0, 0), (0, 1, 0)):
                page = document.new_page(width=612, height=792)
                page.draw_rect(
                    fitz.Rect(0, 0, 612, 792),
                    color=color,
                    fill=color,
                )
            document.save(pdf_path)
            document.close()

            pages = load_document_pages(str(pdf_path), dpi=72)
            first_page = load_image(str(pdf_path))

        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0].shape, (792, 612, 3))
        self.assertFalse(np.array_equal(pages[0], pages[1]))
        np.testing.assert_array_equal(first_page[1650, 1275], [0, 0, 255])


if __name__ == "__main__":
    unittest.main()
