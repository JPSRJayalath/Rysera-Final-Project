"""Validation rules: arithmetic checks, duplicate detection, anomaly flags."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ValidationIssue:
    field: str
    message: str
    severity: str  # "error" | "warning" | "info"


def _to_number(value: str) -> Optional[float]:
    if value is None:
        return None
    cleaned = re.sub(r"[^\d.\-]", "", str(value))
    if cleaned in ("", ".", "-", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def validate_arithmetic(fields: dict[str, str]) -> list[ValidationIssue]:
    """Check Subtotal + Tax = Total and flag mismatches."""
    issues: list[ValidationIssue] = []
    subtotal = _to_number(fields.get("subtotal", ""))
    tax = _to_number(fields.get("tax", ""))
    total = _to_number(fields.get("total", ""))

    if subtotal is None and tax is None and total is None:
        return issues  # nothing to validate

    if subtotal is not None and tax is not None and total is not None:
        expected = round(subtotal + tax, 2)
        if abs(expected - total) > 0.01:
            issues.append(
                ValidationIssue(
                    field="total",
                    message=f"Arithmetic mismatch: subtotal ({subtotal}) + tax ({tax}) = {expected}, "
                    f"but total is {total}.",
                    severity="error",
                )
            )
    elif total is not None and (subtotal is not None or tax is not None):
        issues.append(
            ValidationIssue(
                field="total",
                message="Total is set but subtotal/tax are missing — cannot verify arithmetic.",
                severity="warning",
            )
        )
    return issues


def validate_required(fields: dict[str, str], required: list[str] | None = None) -> list[ValidationIssue]:
    """Flag missing required fields."""
    required = required or ["vendor", "invoice_number", "date", "total"]
    issues: list[ValidationIssue] = []
    for field in required:
        if not str(fields.get(field, "")).strip():
            issues.append(
                ValidationIssue(
                    field=field,
                    message=f"Required field '{field}' is missing.",
                    severity="error",
                )
            )
    return issues


def check_duplicate(
    invoice_number: str,
    existing_invoice_numbers: list[str],
) -> Optional[ValidationIssue]:
    """Flag if invoice number already exists in prior sessions."""
    if not invoice_number:
        return None
    if invoice_number in existing_invoice_numbers:
        return ValidationIssue(
            field="invoice_number",
            message=f"Duplicate invoice number detected: '{invoice_number}' was already recorded.",
            severity="error",
        )
    return None


def run_all_validations(
    fields: dict[str, str],
    existing_invoice_numbers: list[str] | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    issues.extend(validate_arithmetic(fields))
    issues.extend(validate_required(fields))
    if existing_invoice_numbers is not None:
        dup = check_duplicate(fields.get("invoice_number", ""), existing_invoice_numbers)
        if dup:
            issues.append(dup)
    return issues
