"""Evaluate one total-due question per invoice against the local commercial PDF."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

import chromadb
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langsmith import tracing_context
from pypdf import PdfReader

from agent.model_experiment import initialize_model
from evaluation.evaluators import extract_source_page_references
from retrieval.semantic_search import MODEL_NAME, VECTOR_DIMENSIONS, _embedding_model
from vectorstore.chroma_experiment import CHROMA_DIRECTORY


HEADER = re.compile(r"(?m)^\s*INVOICE #(?P<id>INV-2026-\d+)\b")
END = re.compile(r"(?m)^\s*CROSS-INVOICE FINANCIAL")
TOTAL = re.compile(r"TOTAL AMOUNT DUE \(USD\)\s+\$([\d,]+\.\d{2})")
MONEY = re.compile(r"(?:USD\s*\$?\s*|\$)([\d,]+(?:\.\d{1,2})?)(?!\d|[.,]\d)", re.I)


# Purpose: Create invoice total reference cases from the commercial PDF.
# Why: Cross-check ledger and detail values before evaluating an agent.
# Input: pdf (Path)
# Output: Tuple of cases and source records.
# Design: Require matching invoice identities and totals across sources.
def derive_key(pdf: Path) -> tuple[list[dict], list[dict]]:
    pages = [page.extract_text(extraction_mode="layout") for page in PdfReader(pdf).pages]
    ledger = {}
    records = []
    invoice_id = None
    for page, text in enumerate(pages, 1):
        headers = list(HEADER.finditer(text))
        if invoice_id is None:
            ledger_text = text[:headers[0].start()] if headers else text
            for amount, number in re.findall(r"\$([\d,]+\.\d{2})[^\n]*\n\s*(88\d{2})\b", ledger_text):
                ledger[f"INV-2026-{number}"] = Decimal(amount.replace(",", ""))
        end = END.search(text)
        stop = end.start() if end else len(text)
        boundaries = [(m.start(), m["id"]) for m in headers if m.start() < stop]
        start = 0
        for offset, following in [*boundaries, (stop, None)]:
            segment = text[start:offset].strip()
            if invoice_id and segment:
                records.append({"id": f"{invoice_id}-p{page}", "text": segment,
                                "metadata": {"invoice_id": invoice_id, "page": page, "source": pdf.name}})
            invoice_id = following if offset != stop else invoice_id
            start = offset
        if end:
            break

    cases = []
    for invoice_id, ledger_amount in sorted(ledger.items()):
        matches = [(row, amount) for row in records if row["metadata"]["invoice_id"] == invoice_id
                   for amount in TOTAL.findall(row["text"])]
        if len(matches) != 1:
            raise ValueError(f"Expected one detail total for {invoice_id}.")
        row, amount = matches[0]
        if Decimal(amount.replace(",", "")) != ledger_amount:
            raise ValueError(f"Ledger and detail totals disagree for {invoice_id}.")
        cases.append({"invoice_id": invoice_id, "question": f"What is the total amount due in USD for {invoice_id}?",
                      "expected_amount_usd": str(ledger_amount), "source": pdf.name,
                      "page": row["metadata"]["page"], "evidence_id": row["id"],
                      "verification": "detail total matches invoice ledger"})
    if not cases or set(ledger) != {row["metadata"]["invoice_id"] for row in records}:
        raise ValueError("Ledger and detail invoice identities differ.")
    return cases, records


# Purpose: Build or verify the commercial invoice index.
# Why: Provide persisted evidence for exact invoice lookup.
# Input: records (list[dict]), fingerprint (str)
# Output: Chroma Collection.
# Design: Check index identity, valid vectors, and read-back evidence.
def index_records(records: list[dict], fingerprint: str):
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    identity = {"pdf_sha256": fingerprint, "embedding_model": MODEL_NAME}
    collection = client.get_or_create_collection(
        f"commercial_invoice_qa_{fingerprint[:12]}", embedding_function=None, metadata=identity,
    )
    if collection.metadata != identity:
        raise ValueError("Commercial index identity mismatch.")
    if not collection.count():
        vectors = _embedding_model().embed_documents([row["text"] for row in records])
        from math import isfinite
        if len(vectors) != len(records) or any(
            len(vector) != VECTOR_DIMENSIONS or not all(map(isfinite, vector)) for vector in vectors
        ):
            raise ValueError("Invalid commercial evidence embeddings.")
        collection.add(ids=[row["id"] for row in records], documents=[row["text"] for row in records],
                       metadatas=[row["metadata"] for row in records], embeddings=vectors)
    stored = collection.get(include=["documents", "metadatas"])
    actual = dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"], strict=True), strict=True))
    if collection.count() != len(records) or actual != {row["id"]: (row["text"], row["metadata"]) for row in records}:
        raise ValueError("Commercial index failed read-back verification.")
    return collection


# Purpose: Run the commercial invoice total questions.
# Why: Measure model answers against the extracted reference values.
# Input: cases (list[dict]), collection
# Output: List of evaluation results.
# Design: Use exact invoice lookup and retain diagnostic evidence.
def evaluate(cases: list[dict], collection) -> list[dict]:
    # Purpose: Retrieve the printed total for one invoice ID.
    # Why: Give the model the correct total and supporting source page.
    # Input: invoice_id (str)
    # Output: Formatted total evidence or no-result text.
    # Design: Reject results for a different invoice.
    @tool
    def lookup_invoice_total(invoice_id: str) -> str:
        """Retrieve the printed total due and its page for one exact invoice identifier."""
        result = collection.get(where={"invoice_id": invoice_id}, include=["documents", "metadatas"])
        lines = []
        for text, metadata in zip(result["documents"], result["metadatas"], strict=True):
            if metadata["invoice_id"] != invoice_id:
                raise ValueError("Exact lookup returned another invoice.")
            for amount in TOTAL.findall(text):
                lines.append(f"{invoice_id}: TOTAL AMOUNT DUE (USD) ${amount} "
                             f"({metadata['source']}, page {metadata['page']})")
        return "\n".join(lines) or "No total found."

    model = initialize_model()
    agent = create_agent(model=model, tools=[lookup_invoice_total], system_prompt=(
        "Use lookup_invoice_total for every question. Give one USD amount and cite the exact source "
        "filename and page displayed by the tool as (filename.pdf, page N). If evidence is missing, abstain."
    ))
    results = []
    for case in cases:
        started = perf_counter()
        answer, evidence, error = "", [], None
        try:
            state = agent.invoke({"messages": [HumanMessage(content=case["question"])]}, {"recursion_limit": 8})
            answer = state["messages"][-1].text
            evidence = [msg.text for msg in state["messages"] if msg.type == "tool"
                        and msg.name == "lookup_invoice_total" and msg.status == "success"]
        except Exception as exc:
            error = type(exc).__name__
        amounts = {Decimal(amount.replace(",", "")) for amount in MONEY.findall(answer)}
        citations = extract_source_page_references(answer, case["source"])
        target = (case["source"], str(case["page"]))
        evidence_match = any(line.startswith(case["invoice_id"] + ":") and f"({target[0]}, page {target[1]})" in line
                             for item in evidence for line in item.splitlines())
        results.append({**case, "answer": answer, "answer_correct": amounts == {Decimal(case["expected_amount_usd"])},
                        "citation_correct": evidence_match and citations == [(case["page"], case["page"])],
                        "parenthetical_format_followed": f"({target[0]}, page {target[1]})" in answer,
                        "error_type": error, "duration_ms": (perf_counter() - started) * 1000})
        print(case["invoice_id"], results[-1]["answer_correct"], results[-1]["citation_correct"], error, flush=True)
    return results


# Purpose: Evaluate commercial invoice total answers.
# Why: Allow the commercial invoice qa workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(LLM_PROVIDER="ollama", LLM_MODEL="qwen3.5:4b",
                      LLM_BASE_URL="http://localhost:11434", LLM_OUTPUT_TOKENS="128",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    fingerprint = sha256(args.pdf.read_bytes()).hexdigest()
    cases, records = derive_key(args.pdf)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "answer_key.json").write_text(
        json.dumps({"pdf_sha256": fingerprint, "cases": cases}, indent=2) + "\n", encoding="utf-8",
    )
    with tracing_context(enabled=False):
        collection = index_records(records, fingerprint)
        results = evaluate(cases, collection)
    report = {"pdf_sha256": fingerprint, "collection": collection.name, "indexed_chunks": len(records),
              "model": os.environ["LLM_MODEL"], "langsmith_tracing": False, "questions": len(results),
              "answers_correct": sum(row["answer_correct"] for row in results),
              "citations_correct": sum(row["citation_correct"] for row in results), "cases": results}
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key != "cases"})


if __name__ == "__main__":
    main()
