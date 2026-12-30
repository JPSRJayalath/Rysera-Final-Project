"""Lightweight local invoice/document understanding — no ML, no cloud, runs on any PC."""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation
from typing import Optional


def parse_invoice_document(text: str) -> dict:
    """Extract structured invoice fields from raw OCR text using local heuristics.

    Returns a dict with keys:
        vendor, invoice_number, date, unit, operator,
        line_items (list of dicts), subtotal, tax, total, raw_text
    """
    if not text:
        return _empty_result(text)

    lines = [
        re.sub(r"(?i)^ND\s*:", "NO:", ln.strip())
        for ln in text.splitlines() if ln.strip()
    ]
    joined = " ".join(lines)

    result = _empty_result(text)

    # --- Vendor: top non-keyword lines before 'INVOICE' / 'BILL' ---
    invoice_idx = -1
    for i, ln in enumerate(lines):
        if re.search(r"\b(?:INVOICE|BILL|RECEIPT|TAX INVOICE)\b", ln, re.IGNORECASE):
            invoice_idx = i
            break

    vendor_lines = []
    if invoice_idx > 0:
        for ln in lines[:invoice_idx]:
            if _looks_like_vendor(ln):
                vendor_lines.append(ln)
    if vendor_lines:
        result["vendor"] = " | ".join(vendor_lines[:2])

    # --- Invoice Number ---
    inv_patterns = [
        r"(?i)invoice\s*(?:no|number|#)\s*:?\s*([A-Za-z0-9\-/]+)",
        r"(?i)inv\.?\s*(?:no|number|#)\s*:?\s*([A-Za-z0-9\-/]+)",
        r"(?i)\bno\s*:?\s*([A-Za-z0-9]{4,})",
    ]
    for pat in inv_patterns:
        m = re.search(pat, joined)
        if m:
            result["invoice_number"] = m.group(1).strip()
            break

    # --- Fallback invoice number detection (primary key) ---
    # If no explicit invoice number found, generate one from vendor + date + content hash
    if result["invoice_number"] == "-":
        vendor_part = re.sub(r"[^A-Za-z0-9]", "", result.get("vendor", ""))[:8].upper()
        date_part = re.sub(r"[^0-9]", "", result.get("date", ""))[:8]
        content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:6].upper()

        if vendor_part and date_part:
            result["invoice_number"] = f"{vendor_part}{date_part}{content_hash}"
        elif vendor_part:
            result["invoice_number"] = f"{vendor_part}{content_hash}"
        elif date_part:
            result["invoice_number"] = f"INV{date_part}{content_hash}"
        else:
            result["invoice_number"] = f"INV{content_hash}"

    # --- Date ---
    date_patterns = [
        r"(?i)date\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
        r"(?i)date\s*:?\s*(\d{1,2}[/ ]\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})",
        r"\b(\d{1,2}[/ ]\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    ]
    for pat in date_patterns:
        m = re.search(pat, joined)
        if m:
            result["date"] = m.group(1).strip()
            break

    # --- Phone Number (was PO number) ---
    phone_patterns = [
        r"(?i)phone\s*:?\s*(\+?[\d\s\-\(\)]{7,})",
        r"(?i)tel\s*:?\s*(\+?[\d\s\-\(\)]{7,})",
        r"(?i)mobile\s*:?\s*(\+?[\d\s\-\(\)]{7,})",
        r"(\+\d{1,3}[\s\-]?[\d\s\-\(\)]{6,})",
        r"\b(\d{3}[\s\-]\d{3}[\s\-]\d{4})\b",
        r"\b(\d{2}[\s\-]\d{3}[\s\-]\d{3}[\s\-]\d{2,3})\b",
    ]
    for pat in phone_patterns:
        m = re.search(pat, joined)
        if m:
            result["phone_number"] = m.group(1).strip()
            break

    # --- Address (lines before INVOICE/BILL header) ---
    address_lines = []
    if invoice_idx > 0:
        for ln in lines[0:invoice_idx]:
            if _looks_like_address(ln):
                address_lines.append(ln)
    if address_lines:
        explicit = [ln for ln in address_lines if re.match(r"(?i)^\s*(?:no\.?|number)\s*[:#]", ln)]
        result["address"] = ", ".join((explicit or address_lines)[:2])

    # --- Unit / Operator ---
    m = re.search(r"(?i)unit\s*:?\s*(\S+)", joined)
    if m:
        unit_val = m.group(1).strip()
        unit_skip = {"total", "price", "discount", "qty", "free", "unit", "amount",
                     "description", "item", "sell", "date", "invoice", "no"}
        if unit_val.lower() not in unit_skip:
            result["unit"] = unit_val
    m = re.search(r"(?i)operator\s*:?\s*([A-Z][A-Za-z]+)", joined)
    if m:
        result["operator"] = m.group(1).strip()

    # --- Line Items (single-line + multi-line formats) ---
    result["line_items"] = _parse_line_items_local(lines)

    # --- Money fields ---
    result["subtotal"] = _extract_money(joined, ["sub total", "subtotal", "sub-total"]) or "-"
    result["tax"] = _extract_money(joined, ["tax", "vat", "gst"]) or "-"
    result["total"] = _extract_money(joined, ["total", "grand total", "amount due", "balance due"]) or "-"
    if len(result["line_items"]) == 1:
        item = result["line_items"][0]
        if not item["amount"] and result["subtotal"] != "-":
            try:
                subtotal = Decimal(result["subtotal"].replace(",", ""))
                if Decimal(item["price"].replace(",", "")) * Decimal(item["qty"]) == subtotal:
                    item["amount"] = result["subtotal"]
            except InvalidOperation:
                pass

    # Fallback total from last money-like value near bottom
    if result["total"] == "-":
        money_vals = re.findall(r"([\d,]+\.\d{2})", joined)
        if money_vals:
            result["total"] = money_vals[-1]

    return result


def _empty_result(text: str) -> dict:
    return {
        "vendor": "-",
        "address": "-",
        "invoice_number": "-",
        "phone_number": "-",
        "date": "-",
        "unit": "-",
        "operator": "-",
        "line_items": [],
        "subtotal": "-",
        "tax": "-",
        "total": "-",
        "raw_text": text or "",
    }


def _looks_like_address(line: str) -> bool:
    """Heuristic: is this line likely part of an address?"""
    if len(line) < 5 or len(line) > 120:
        return False
    lower = line.lower()
    skip = (
        "invoice", "bill", "receipt", "date:", "unit:", "operator:",
        "www.", "http", "tel:", "phone:", "fax:", "+", "card", "master",
        "visa", "exchange", "refund", "thanks", "system by", "sub total",
        "subtotal", "total", "tax", "vat", "gst", "ln", "product",
    )
    if any(skip_k in lower for skip_k in skip):
        return False
    # Address-like: needs comma, road/street name, or country/city name
    # (digits alone is not enough - phone lines have digits)
    has_comma = "," in line
    has_road = bool(re.search(r"\b(rd|road|st|street|ave|lane|rd\.|p\.o|po\b)\b", lower))
    has_place = bool(re.search(r"\b(lanka|colombo|kandy|nugegoda|city|town)\b", lower))
    return has_comma or has_road or has_place


def _looks_like_vendor(line: str) -> bool:
    """Heuristic: is this line likely a company/vendor name?"""
    if len(line) < 3 or len(line) > 100:
        return False
    lower = line.lower()
    skip = (
        "invoice", "bill", "receipt", "date", "no:", "unit", "operator",
        "sri lanka", "www.", "http", "+", "tel", "phone", "fax",
        "exchange", "refund", "thanks", "system by", "card", "master",
        "visa", "time", "ln", "product", "price", "qty", "amount",
    )
    if any(skip_k in lower for skip_k in skip):
        return False
    # Must contain at least one letter
    if not re.search(r"[A-Za-z]", line):
        return False
    return True


def _parse_line_items_local(lines: list[str]) -> list[dict]:
    """Extract line items from OCR lines.

    Handles three formats:

    Single-line (all on one line):
        01 9556 GENTS T-SHIRT 3395.00 X 1 3395.00

    Multi-line 2-line (product header then detail):
        1. BATHIK SARONG
        20500336 1,050.00 1.000 1,050.00

    Multi-line 3-line (product header, barcode line, price line):
        01 9556 GENTS T-SHIRT
        000000489697 ( IN330 )
        3395.00 X 1  3395.00
    """
    items: list[dict] = []
    skip_keywords = (
        "ln", "product", "price", "qty", "amount", "item", "description",
        "unit", "total", "subtotal", "tax", "grand", "balance", "date",
        "invoice", "no:", "operator", "unit:", "sri lanka", "www.", "+",
        "card", "master", "visa", "exchange", "refund", "thanks", "system",
        "possible", "within", "days", "producing", "relevant", "tag", "bill",
        "cosmetics", "jewelleries", "under", "toys", "heritage", "wedding",
        "sarees", "office", "accessories", "cannot", "cash", "facebook",
    )

    # 3-line detail: price X qty amount (e.g. 3395.00 X 1  3395.00)
    price_re = re.compile(
        r"^([\d,]+\.\d{2})\s*[Xx]\s*([\d.]+)[^0-9]*?([\d,]+\.\d{2})$"
    )
    # 3-line detail no-X: price qty amount
    price_re2 = re.compile(
        r"^([\d,]+\.\d{2})\s+([\d.]+)[^0-9]*?([\d,]+\.\d{2})$"
    )
    # Barcode line: starts with long digits (e.g. 000000489697 ( IN330 ))
    barcode_re = re.compile(r"^\d{6,}")
    # Product header line: starts with digits then text (e.g. 01 9556 GENTS T-SHIRT)
    product_header_re = re.compile(r"^(\d+)\s+(.+)$")
    # Table/columnar row: product price discount qty free unit total
    # e.g. LU_1043_25V6M Capasitors New 8.00 - 100 000 - 800.00
    table_row_re = re.compile(
        r"^(.+?)\s+([\d,]+\.\d{2})\s+([\d.\-]+)\s+(\d+)\s+(\d+)\s+([\d.\-]+)\s+([\d,]+\.\d{2})\s*$"
    )
    # 2-line detail: code price qty amount (e.g. 20500336 1,050.00 1.000 1,050.00)
    # qty can be: 1.000, 3, 3 (six), etc.
    detail_re = re.compile(
        r"^([\d,]+)\s+([\d,]+\.\d{2})\s+([\d.]+)[^0-9]*?([\d,]+\.\d{2})$"
    )
    # OCR tables may have no header and include a free-quantity column.
    inline_stock_row = re.compile(
        r"^(.+?[A-Za-z].*?)\s+[$£€]?([\d,]+\.\d{2})\s+"
        r"(\d+(?:\.\d+)?)\s+(\d{3})\s+([\d,]+\.\d{2})\s*$"
    )
    code_continuation = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    warranty_row = re.compile(
        r"^(.+?[A-Za-z].*?)\s+\d+\s*(?:M|Y|MONTHS?|YEARS?)\s+"
        r"[$£€]?([\d,]+\.\d{2})\s+(\d+(?:\.\d+)?)\s+"
        r"(?:[-\d.]+\s+){2}([\d,]+\.\d{2})\s*$",
        re.IGNORECASE,
    )

    i = 0
    while i < len(lines):
        line = lines[i]
        line_lower = line.lower()

        warranty = warranty_row.match(line)
        stock = inline_stock_row.match(line)
        if warranty:
            product, price, qty, amount = warranty.groups()
        elif stock:
            product, price, qty, _, amount = stock.groups()
        if warranty or stock:
            i += 1
            while i < len(lines):
                continuation = lines[i]
                if not code_continuation.fullmatch(continuation) or not (
                    "-" in continuation or any(c.isdigit() for c in continuation)
                ):
                    break
                product += " " + continuation
                i += 1
            items.append({
                "line_no": str(len(items) + 1),
                "product": product.strip(),
                "price": price,
                "qty": qty,
                "amount": amount,
            })
            continue

        if len(line) < 8:
            i += 1
            continue
        if any(kw in line_lower for kw in skip_keywords) and len(line) < 60:
            i += 1
            continue
        if re.fullmatch(r"[-=_~*#]+", line.strip()):
            i += 1
            continue

        # --- 3-line format: product header, barcode line, price line ---
        if i + 2 < len(lines):
            m_header = product_header_re.match(line)
            m_barcode = barcode_re.match(lines[i + 1])
            m_price = price_re.match(lines[i + 2]) or price_re2.match(lines[i + 2])
            fused = re.fullmatch(
                r"([\d,]+\.\d{2})\s*[Xx]\s*(\d)(\d+\.\d{2})",
                lines[i + 2],
            )
            if m_header and m_barcode and fused:
                items.append({
                    "line_no": m_header.group(1),
                    "product": re.sub(r"^\d{3,}\s+", "", m_header.group(2)).strip(),
                    "price": fused.group(1),
                    "qty": fused.group(2),
                    "amount": "",
                })
                i += 3
                continue
            if m_header and m_barcode and m_price:
                line_no = m_header.group(1)
                product = m_header.group(2).strip()
                # Remove leading product code if present (e.g. "9556 GENTS T-SHIRT" -> "GENTS T-SHIRT")
                product = re.sub(r"^\d{3,}\s+", "", product)
                price = m_price.group(1)
                qty = m_price.group(2)
                amount = m_price.group(3)
                items.append({
                    "line_no": line_no,
                    "product": product,
                    "price": price,
                    "qty": qty,
                    "amount": amount,
                })
                i += 3
                continue

        # --- Table/columnar row: product price discount qty free unit total ---
        # e.g. LU_1043_25V6M Capasitors New 8.00 - 100 000 - 800.00
        m_table = table_row_re.match(line)
        if m_table:
            product = m_table.group(1).strip()
            # Remove leading item code if present (e.g. LU_1043_25V6M -> Capasitors New)
            product = re.sub(r"^[A-Z0-9_\-]+\s+", "", product)
            items.append({
                "line_no": str(len(items) + 1),
                "product": product,
                "price": m_table.group(2),
                "qty": m_table.group(4),
                "amount": m_table.group(7),
            })
            i += 1
            continue

        # --- Multi-line 2-line format: product header then detail line ---
        if i + 1 < len(lines):
            next_line = lines[i + 1]
            m_detail = detail_re.match(next_line)
            if m_detail:
                m_ln = re.match(r"^(\d+)\.\s+(.+)$", line)
                if m_ln:
                    line_no = m_ln.group(1)
                    product = m_ln.group(2).strip()
                else:
                    m_ln2 = re.match(r"^(?:[I1][\/\.]?\s*)?(.+)$", line)
                    line_no = str(len(items) + 1)
                    product = m_ln2.group(1).strip() if m_ln2 else line.strip()
                    product = re.sub(r"^\d{3,}\s+", "", product)

                items.append({
                    "line_no": line_no,
                    "product": product,
                    "price": m_detail.group(2),
                    "qty": m_detail.group(3),
                    "amount": m_detail.group(4),
                })
                i += 2
                continue

        # --- Single-line format: number product price X qty amount ---
        m_single = re.match(
            r"^(\d+)\s+(.+?)\s+([\d,]+\.\d{2})\s*[Xx]\s*(\d+)\s+([\d,]+\.\d{2})$",
            line,
        )
        if m_single:
            product = m_single.group(2).strip()
            product = re.sub(r"^\d{3,}\s+", "", product)
            items.append({
                "line_no": m_single.group(1),
                "product": product,
                "price": m_single.group(3),
                "qty": m_single.group(4),
                "amount": m_single.group(5),
            })
            i += 1
            continue

        # --- Single-line format: number product price qty amount (no X) ---
        m_single2 = re.match(
            r"^(\d+)\s+(.+?)\s+([\d,]+\.\d{2})\s+(\d{1,4})\s+([\d,]+\.\d{2})$",
            line,
        )
        if m_single2:
            product = m_single2.group(2).strip()
            product = re.sub(r"^\d{3,}\s+", "", product)
            items.append({
                "line_no": m_single2.group(1),
                "product": product,
                "price": m_single2.group(3),
                "qty": m_single2.group(4),
                "amount": m_single2.group(5),
            })
            i += 1
            continue

        i += 1

    # OCR sometimes separates a decimal price ("8 00") and loses the total.
    # Recover rows only under a recognizable item table header.
    if not items:
        in_table = False
        loose_row = re.compile(
            r"^([A-Za-z0-9_\-]+\s+.+?)\s+"
            r"(\d[\d,]*[.]\d{2}|\d+\s+\d{2})\s+"
            r"(?:\S+)\s+(\d+(?:[.]\d+)?)\s+(.+)$"
        )
        for line in lines:
            if re.search(r"\b(?:item|description)\b", line, re.I) and re.search(
                r"\b(?:price|qty|quantity)\b", line, re.I
            ):
                in_table = True
                continue
            if in_table and re.match(r"(?i)^(?:sub\s*total|net\s*amount|invoice\s*total|discount|total)\b", line):
                in_table = False
            if not in_table:
                continue
            match = loose_row.match(line)
            if not match:
                continue
            product, price, qty, tail = match.groups()
            if not re.search(r"[A-Za-z]", product):
                continue
            if re.fullmatch(r"\d+\s+\d{2}", price):
                price = ".".join(price.split())
            amounts = re.findall(r"\b\d[\d,]*[.]\d{2}\b", tail)
            items.append({
                "line_no": str(len(items) + 1),
                "product": product.strip(),
                "price": price,
                "qty": qty,
                "amount": amounts[-1] if amounts else "",
            })
    return items


def _extract_money(text: str, keywords: list[str]) -> str:
    """Find money value near given keywords."""
    for kw in keywords:
        # Match keyword followed by money on same line
        pat = rf"(?i){re.escape(kw)}\s*:?\s*([\d,]+\.\d{{2}})"
        m = re.search(pat, text)
        if m:
            return m.group(1)
        # Match money then keyword
        pat = rf"([\d,]+\.\d{{2}})\s*.{0,20}?{re.escape(kw)}"
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return ""
