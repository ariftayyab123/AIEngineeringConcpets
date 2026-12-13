# Document Intelligence Agent

A local Python prototype for asking questions about invoices and tracing the answers back to PDF pages. The included four-page [sample invoice](data/sample.pdf) demonstrates two kinds of evidence. Native PDF text contains the invoice number and a USD $37.50 monthly membership charge. Images embedded in the pages contain payment-status stamps that require OCR.

The sample includes conflicting stamps. The agent is instructed to retrieve the invoice identity and compare observations across pages before answering whether the invoice was paid. A charge and a page stamp each describe evidence in the document. Establishing settlement would require independent transaction evidence.

## How it works

1. **Extract and chunk.** PyPDFLoader reads native text page by page. The chunker preserves the source, page index, and text offset. RapidOCR reads the reviewed stamp image on each page and records its detected status and provenance.
2. **Embed and index.** Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` generates 384-dimensional vectors on the CPU. Chroma persists the native-text baseline and the OCR-enriched snapshot in separate collections.
3. **Retrieve evidence.** The LangChain agent can call `search_invoices` for semantic search or `search_invoice_ocr_status` for an exact status lookup. The supported status labels are `PAID`, `UNPAID`, `REFUNDED`, and `CANCELLED`.
4. **Answer with citations.** The agent receives the tool results and is prompted to cite each invoice claim as `(filename.pdf, page N)`. Stored page indexes start at zero. Tools present page numbers starting at one.

| Directory | Responsibility |
| --- | --- |
| [ingestion/](ingestion/) | PDF extraction, chunking, image export, and OCR enrichment |
| [embeddings/](embeddings/) | Embedding generation for native and OCR-enriched chunks |
| [vectorstore/](vectorstore/) | Chroma collection creation, persistence, and validation |
| [retrieval/](retrieval/) | Semantic invoice search, OCR status lookup, and tenant-filtered benchmark retrieval |
| [agent_tools/](agent_tools/) and [agent/](agent/) | Tool interfaces, model configuration, and agent orchestration |
| [evaluation/](evaluation/) | Ground-truth cases, tool and citation checks, and retrieval and latency benchmarks |

## Run locally

Run the commands from the repository root. The examples use PowerShell and Python 3.12. The repository has no dependency lockfile. Install the direct dependencies into a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install langchain langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-ollama langchain-openrouter langsmith chromadb sentence-transformers python-dotenv pypdf pillow rapidocr-onnxruntime numpy
```

The first embedding run may download model files from Hugging Face. PDF extraction, indexing, and retrieval can run before you configure a chat model.

### Build the sample indexes

```powershell
python -m ingestion.extraction_audit
python -m vectorstore.chroma_experiment
python -m vectorstore.insert_invoice_records
python -m ingestion.pdf_image_inspection --export
python -m vectorstore.store_enriched_invoice_records
python -m vectorstore.verify_enriched_invoice_records
```

Chroma stores generated data under `data/chroma_db/`. The native-text collection `invoice_chunks` contains eight chunks. The OCR-enriched collection `invoice_chunks_ocr_v1` contains twelve chunks and depends on the baseline being present. Run the insertion commands for a fresh index. For existing indexes, use `python -m vectorstore.verify_invoice_records` and `python -m vectorstore.verify_enriched_invoice_records`.

The indexing commands use the bundled sample. The OCR workflow expects one reviewed stamp image at a known position on each of its four pages. Use the extraction audit to inspect a different PDF before adapting the indexing and OCR logic.

```powershell
python -m retrieval.semantic_search "How much was charged for the monthly membership?"
python -m retrieval.ocr_evidence_search PAID REFUNDED
```

### Configure and run the agent

Start Ollama and pull a tool-capable model such as `qwen3.5:4b` with `ollama pull qwen3.5:4b`. Create a `.env` file in the repository root with the following settings.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3.5:4b
LLM_BASE_URL=http://localhost:11434
LLM_TIMEOUT_SECONDS=120
LLM_OUTPUT_TOKENS=1024
```

For OpenRouter, set `LLM_PROVIDER=openrouter`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, and `LLM_MODEL` to the provider's tool-capable model ID. Also set `LLM_API_KEY` and `LLM_RETRY_ATTEMPTS` (for example, `2`). A hosted model receives the prompt and any document evidence included in its context. Keep credentials in the ignored `.env` file or the process environment.

```powershell
python -m agent.model_experiment
python -m agent.invoice_agent
```

The first command checks basic model connectivity. The second runs the membership-charge example and prints the model's tool calls, returned evidence, and final answer.

## Test and evaluate

Run focused unit tests for agent wiring, OCR enrichment, and evidence evaluation. These modules use fixtures and test doubles and do not require a live chat provider.

```powershell
python -m unittest agent.test_invoice_agent agent_tools.test_ocr_status_search_tool ingestion.test_ocr_enrichment evaluation.test_agent_tool_evaluators
```

With both indexes and the model configured, run the live tool evaluation. Case `A04` checks whether the agent retrieves the invoice identity, compares conflicting stamps, cites the supporting pages, and leaves the payment state unresolved.

```powershell
python -m evaluation.run_agent_tool_evaluation --test A04 --debug
python -m evaluation.run_agent_tool_evaluation --test all --profile
```

The separate synthetic financial-document benchmark measures retrieval quality, including tenant filtering. Build and evaluate the version 2 staging collection with the matching manifest.

```powershell
python -m vectorstore.store_financial_benchmark
python -m evaluation.retrieval_quality --manifest evaluation/datasets/financial_documents_v2.json --collection financial_benchmark_v2_stage_001
```

The CLI experiments and local indexes support development and evaluation. The repository does not include a deployed API, a user interface, or an authentication layer. Tenant filtering in the synthetic benchmark exercises retrieval scoping and would need an authenticated tenant identity in a deployed service.
