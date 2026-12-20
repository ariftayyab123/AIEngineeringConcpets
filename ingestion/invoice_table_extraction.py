"""Extract labelled numeric columns from the commercial fixture's layout text."""

from decimal import Decimal
import re


ROW = re.compile(
    r"^\s*(?P<code>[A-Z][A-Z0-9-]+)\s{2,}(?P<description>.+?)\s{2,}"
    r"(?P<quantity>[\d,]+(?:\.\d+)?)\s{2,}(?P<unit>\S.*?)\s{2,}"
    r"\$(?P<rate>[\d,]+\.\d{2})\s{2,}\$(?P<total>[\d,]+\.\d{2})\s*$"
)


# Purpose: Read printed table columns from layout text.
# Why: Keep quantity, unit rate and total associated with each item.
# Input: layout_text (str)
# Output: List of row dictionaries.
# Design: Check arithmetic with Decimal; keep the printed total.
def extract_line_items(layout_text: str) -> list[dict]:
    """Preserve row order and printed quantity, unit price and extended total."""
    items = []
    for line in layout_text.splitlines():
        match = ROW.fullmatch(line)
        if match is None:
            continue
        row = match.groupdict()
        for key in ("quantity", "rate", "total"):
            row[key] = row[key].replace(",", "")
        row["arithmetic_matches"] = Decimal(row["quantity"]) * Decimal(row["rate"]) == Decimal(row["total"])
        row["printed_evidence"] = line.strip()
        items.append(row)
    return items


# Purpose: Label financial table columns.
# Why: Make the meaning of each number clear to the model.
# Input: layout_text (str)
# Output: List of evidence lines.
# Design: Retain other monetary and payment due date lines.
def structured_money_lines(layout_text: str) -> list[str]:
    """Label table columns while retaining other monetary and date evidence."""
    items = {row["printed_evidence"]: row for row in extract_line_items(layout_text)}
    lines = []
    for line in layout_text.splitlines():
        line = line.strip()
        if line in items:
            row = items[line]
            lines.append(
                f"LINE ITEM: {row['code']} | description: {row['description']} | "
                f"quantity: {row['quantity']} {row['unit']} | "
                f"unit price USD: {row['rate']} | line total USD: {row['total']}"
            )
        elif "$" in line or "Payment Due Date" in line:
            lines.append(line)
    return lines
