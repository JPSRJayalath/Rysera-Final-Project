import json
import unittest
from unittest.mock import MagicMock, patch

from src.invoice_line_ai import extract_line_items
from src.invoice_understanding import parse_invoice_document


class InvoiceLineTests(unittest.TestCase):
    @patch.dict("os.environ", {"RYSERA_AI_BACKEND": "llama"})
    @patch("src.invoice_line_ai.requests.Session")
    def test_llama_server_response(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.post.return_value.status_code = 200
        item = {"line_no": "1", "product": "Keyboard", "price": "2500", "qty": "1", "amount": "2500"}
        session.post.return_value.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"items": [item]})}}]
        }
        self.assertEqual(extract_line_items("Keyboard")[0]["product"], "Keyboard")
        session.get.assert_not_called()
        self.assertEqual(session.post.call_args.args[0], "http://127.0.0.1:8080/v1/chat/completions")

    def test_warranty_invoice(self):
        text = (
            "Item Description Warranty Sell Price Qty Free Discount Unit Total\n"
            "Dell 3541.3542.3551.3558 Original laptop Keyboard 6M 2,500.00 1.000 - - 2,500.00\n"
            "026861\n"
            "Laptop-Screen15.6 Slim HD LED 30 PIN Screw Type 6M 10,000.00 1.000 - - 10,000.00\n"
            "NTI56WHM-N42\n026933\nVIRTUAL IT SOLUTIONS\nSub Total 12,500.00"
        )
        rows = parse_invoice_document(text)["line_items"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["price"], "2,500.00")
        self.assertEqual(rows[0]["qty"], "1.000")
        self.assertTrue(rows[0]["product"].endswith("026861"))
        self.assertEqual(rows[1]["amount"], "10,000.00")
        self.assertTrue(rows[1]["product"].endswith("NTI56WHM-N42 026933"))

    def test_stock_rows_with_wrapped_codes(self):
        text = (
            "BQN47N0RUJYR-BQ24780-24780-Battery-Charging-Controll N/W $50.00 2 000   1,100.50\n"
            "cr-Chip-Les\n"
            "Laptop-Screen156 Slim HD LED 30 PIN Screw Typ 6M 10,000.00 1 000   10,000.00\n"
            "NT15AWHM-N42\n026513"
        )
        rows = parse_invoice_document(text)["line_items"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["qty"], "2")
        self.assertEqual(rows[0]["amount"], "1,100.50")
        self.assertEqual(rows[1]["price"], "10,000.00")
        self.assertTrue(rows[1]["product"].endswith("NT15AWHM-N42 026513"))

    def test_ocr_split_price_fallback(self):
        text = (
            "Item Description Sell Price Discount Qty Free Total\n"
            "JO_04003_25V6M Capasitors New 8 00 - 100 000 - -\n"
            "Sub Total\nInvoice Total"
        )
        rows = parse_invoice_document(text)["line_items"]
        self.assertEqual(rows, [{
            "line_no": "1", "product": "JO_04003_25V6M Capasitors New",
            "price": "8.00", "qty": "100", "amount": "",
        }])

    @patch("src.invoice_line_ai.requests.Session")
    def test_local_model_response(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.get.return_value.status_code = 200
        session.get.return_value.json.return_value = {"models": [{"name": "test:latest"}]}
        session.post.return_value.status_code = 200
        item = {"line_no": "", "product": "Capasitors", "price": "8.00", "qty": "100", "amount": ""}
        session.post.return_value.json.return_value = {
            "message": {"content": json.dumps({"items": [item]})}
        }
        rows = extract_line_items("Capasitors", model="test")
        self.assertEqual(rows[0]["line_no"], "1")
        self.assertEqual(rows[0]["product"], "Capasitors")

    @patch("src.invoice_line_ai.requests.Session")
    def test_missing_model(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.get.return_value.status_code = 200
        session.get.return_value.json.return_value = {"models": []}
        with self.assertRaises(ValueError):
            extract_line_items("Item", model="missing")
        session.post.assert_not_called()
