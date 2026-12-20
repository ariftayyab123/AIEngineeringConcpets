"""Local multi-field benchmark for the commercial invoice fixture."""
import argparse
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from langchain.agents import create_agent
from langchain_core.tools import tool
from langsmith import tracing_context

from agent.model_experiment import initialize_model
from evaluation.commercial_invoice_qa import derive_key, index_records
from ingestion.invoice_table_extraction import structured_money_lines


TAX_LABELS = (
    "Illinois Municipal SaaS & Cloud Tax", "Michigan Industrial Use Tax",
    "Massachusetts Sales Tax", "US Customs Duties", None, None,
    "Wyoming State & Laramie County Sales", "Virginia Sales Tax", "Sales & Use Tax",
    "Federal Universal Service Fund", "Massachusetts Commercial Rent Tax",
    "Iowa Computer Consulting Services Tax", "South Carolina Sales Tax",
    "Pennsylvania Heavy Equipment Rental",
)
DATE = re.compile(r"Payment Due Date\s+([A-Za-z]+ \d{1,2}, \d{4})")
PRICE = re.compile(r"\$([\d,]+\.\d{2})")


# Build expected due dates, named tax or assessment amounts, and first
# line-item totals using printed invoice evidence. Join fields across page
# boundaries through the invoice identifier. Preserve the supporting physical
# page and original evidence in the key so evaluation can independently assess
# values and citations.
def derive_fields(pdf: Path):
    totals, records = derive_key(pdf)
    cases = []
    for total, tax_label in zip(totals, TAX_LABELS, strict=True):
        invoice = total["invoice_id"]
        rows = [row for row in records if row["metadata"]["invoice_id"] == invoice]
        dates = [(row, DATE.search(row["text"])) for row in rows if DATE.search(row["text"])]
        if len(dates) != 1:
            raise ValueError(f"Ambiguous due date for {invoice}")
        date_row, date = dates[0]
        line_rows = [(row, line) for row in rows for line in row["text"].splitlines()
                     if len(PRICE.findall(line)) == 2 and re.match(r"\s*[A-Z][A-Z0-9-]+\s{2,}", line)]
        line_row, line = line_rows[0]
        tax_rows = [(row, line) for row in rows for line in row["text"].splitlines()
                    if tax_label and tax_label in line and PRICE.search(line)]
        if tax_label and len(tax_rows) != 1:
            raise ValueError(f"Ambiguous tax row for {invoice}")
        fields = {
            "due_date": {"expected": datetime.strptime(date[1], "%B %d, %Y").date().isoformat(),
                         "page": date_row["metadata"]["page"], "printed_evidence": date[0]},
            "line_item": {"expected": PRICE.findall(line)[-1].replace(",", ""),
                          "page": line_row["metadata"]["page"], "printed_evidence": line.strip()},
        }
        if tax_label:
            tax_row, tax_line = tax_rows[0]
            fields["tax"] = {"expected": PRICE.findall(tax_line)[-1].replace(",", ""),
                             "page": tax_row["metadata"]["page"], "printed_evidence": tax_line.strip()}
        else:
            fields["tax"] = {"expected": "not stated", "page": total["page"],
                             "printed_evidence": "No separate tax row is printed in the invoice summary."}
        cases.append({"invoice_id": invoice, "source": pdf.name, "tax_label": tax_label, "fields": fields})
    return cases, records


# Purpose: Compare a returned field value with the expected value.
# Why: Measure answer accuracy despite harmless formatting differences.
# Input: field, value, expected
# Output: Boolean indicating a match.
# Design: Compare amounts with Decimal and normalize other text.
def score_value(field, value, expected):
    if field == "due_date" or expected == "not stated":
        return str(value).strip().lower() == expected.lower()
    try:
        return Decimal(str(value).replace(",", "").replace("$", "")) == Decimal(expected)
    except InvalidOperation:
        return False


# Order retrieved page segments by physical page and verify the invoice
# identity. Format structured table rows with explicit quantity, unit price and
# line total. Omit heading-only excerpts and attach each row's source page
# directly, avoiding ambiguous citations when invoices begin near a page
# boundary.
def format_invoice_evidence(invoice_id: str, result: dict, *, structured: bool) -> str:
    excerpts = []
    for text, metadata in sorted(zip(result["documents"], result["metadatas"], strict=True),
                                 key=lambda pair: pair[1]["page"]):
        if metadata["invoice_id"] != invoice_id:
            raise ValueError("Wrong invoice")
        lines = (structured_money_lines(text) if structured else
                 [line.strip() for line in text.splitlines() if "$" in line or "Payment Due Date" in line])
        if not lines:
            continue
        source = f"{metadata['source']}, page {metadata['page']}"
        if structured:
            lines = [f"{line} | Source: {source}" for line in lines]
        excerpts.append(f"{invoice_id} | Source: {source}\n" + "\n".join(lines))
    return "\n".join(excerpts)


# Purpose: Evaluate commercial invoice field answers.
# Why: Allow the commercial invoice fields workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Validation: Baseline PDF or case count differs.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Require identical answer key and questions to this prior report.")
    args = parser.parse_args()
    os.environ.update(LLM_PROVIDER="ollama", LLM_MODEL="qwen3.5:4b",
                      LLM_BASE_URL="http://localhost:11434", LLM_OUTPUT_TOKENS="400",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    cases, records = derive_fields(args.pdf)
    fingerprint = sha256(args.pdf.read_bytes()).hexdigest()
    baseline = json.loads(args.baseline.read_bytes()) if args.baseline else None
    if baseline is not None:
        if baseline["pdf_sha256"] != fingerprint or len(baseline["cases"]) != len(cases):
            raise ValueError("Baseline PDF or case count differs.")
        for case, previous in zip(cases, baseline["cases"], strict=True):
            if any(previous[key] != value for key, value in case.items()):
                raise ValueError("Baseline answer key differs.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "answer_key.json").write_text(json.dumps({"pdf_sha256": fingerprint, "cases": cases}, indent=2), encoding="utf-8")
    with tracing_context(enabled=False):
        collection = index_records(records, fingerprint)

        # Purpose: Look up printed evidence for an exact invoice identifier.
        # Why: Give the field evaluation tool the matching source pages.
        # Input: invoice_id (str)
        # Output: Formatted evidence string.
        # Design: Use the selected structured evidence format.
        @tool
        def lookup_invoice(invoice_id: str) -> str:
            """Retrieve the exact invoice's printed dates and monetary rows with source pages."""
            result = collection.get(where={"invoice_id": invoice_id}, include=["documents", "metadatas"])
            return format_invoice_evidence(invoice_id, result, structured=args.structured)

        agent = create_agent(model=initialize_model(), tools=[lookup_invoice], system_prompt=(
            "Call lookup_invoice for the requested invoice. Use the printed evidence. Respond only with JSON "
            "with keys due_date, tax, line_item. Each value must be an object with value, source, page. "
            "Date value ISO YYYY-MM-DD; money values decimal strings in USD; absent tax value 'not stated'. "
            "For the first listed line item return its line total, not unit price. "
            "Copy exact source filename and physical page number from the evidence row containing each field."))
        results = []
        for case in cases:
            invoice = case["invoice_id"]
            label = case["tax_label"]
            tax_question = f"the printed amount for {label}" if label else "the separately stated invoice tax (or 'not stated' if absent)"
            question = f"For {invoice}, what are the payment due date, {tax_question}, and first listed line-item total?"
            if baseline is not None and question != baseline["cases"][len(results)]["question"]:
                raise ValueError("Baseline question differs.")
            answer, error, parsed, evidence = "", None, {}, []
            try:
                state = agent.invoke({"messages": [{"role": "user", "content": question}]}, {"recursion_limit": 8})
                answer = state["messages"][-1].text
                evidence = [message.text for message in state["messages"] if message.type == "tool" and message.status == "success"]
                parsed = json.loads(answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
            except Exception as exc:
                error = type(exc).__name__
            scores = {}
            for field, expected in case["fields"].items():
                actual = parsed.get(field, {}) if isinstance(parsed, dict) else {}
                if not isinstance(actual, dict):
                    actual = {}
                cited = actual.get("source") == case["source"] and str(actual.get("page")) == str(expected["page"])
                supported = any(f"{invoice} | Source: {case['source']}, page {expected['page']}\n" in item for item in evidence)
                scores[field] = {"answer_correct": score_value(field, actual.get("value"), expected["expected"]),
                                 "citation_correct": cited and supported, "actual": actual}
            result = {**case, "question": question, "answer": answer, "error_type": error, "scores": scores}
            results.append(result)
            with (args.output_dir / "attempts.jsonl").open("a", encoding="utf-8") as output:
                output.write(json.dumps(result) + "\n")
            print(invoice, {field: (score["answer_correct"], score["citation_correct"]) for field, score in scores.items()}, error, flush=True)
    summary = {field: {"count": len(results), "answers_correct": sum(r["scores"][field]["answer_correct"] for r in results),
                       "citations_correct": sum(r["scores"][field]["citation_correct"] for r in results)}
               for field in ("due_date", "tax", "line_item")}
    (args.output_dir / "results.json").write_text(json.dumps({"pdf_sha256": fingerprint, "collection": collection.name,
        "model": "qwen3.5:4b", "langsmith_tracing": False, "evidence_format": "structured" if args.structured else "raw",
        "summary": summary, "cases": results}, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
