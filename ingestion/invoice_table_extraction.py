"""Extract labelled numeric columns from the commercial fixture's layout text."""

from decimal import Decimal
import re


ROW = re.compile(
    r"^\s*(?P<code>[A-Z][A-Z0-9-]+)\s{2,}(?P<description>.+?)\s{2,}"
    r"(?P<quantity>[\d,]+(?:\.\d+)?)\s{2,}(?P<unit>\S.*?)\s{2,}"
    r"\$(?P<rate>[\d,]+\.\d{2})\s{2,}\$(?P<total>[\d,]+\.\d{2})\s*$"
)


# Layout-aware extraction retains the whitespace separating table columns. The
# regular expression captures a row's identifier, description, quantity, unit,
# price and extended total. Convert numeric strings to Decimal for arithmetic
# verification while preserving the printed total even when it differs from the
# calculation. Keep row order so first-item queries refer to the actual first
# item. This parser is tailored to the commercial fixture's layout.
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


# Turn recognized table rows into labelled evidence such as unit price and line
# total, helping the model distinguish two different monetary fields. Preserve
# other printed monetary and due-date lines. The returned list is used by the
# tool formatter, which supplies the source filename and physical page
# separately.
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
