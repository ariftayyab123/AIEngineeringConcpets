# Document Intelligence Agent — Revision Session Handoff

## Start instructions for a new ChatGPT conversation

Act as my technical mentor for a structured revision of the **Document Intelligence Agent** we built. Teach in **simple ASD-STE100-style English**: short sentences, clear technical definitions, intuition first, step-by-step diagrams (Mermaid), and practical examples from **our invoice RAG project**. Do not use survey-project examples. Ask **one multiple-choice question at a time**, check my answer, explain why it is right or wrong, and only then move to the next concept. Do not write complete Python implementations unless I explicitly request them. I should write code myself. Review code and test outputs I provide. Prefer distinguishing implemented behavior, reported tests, and future designs.

**Purpose:** Revision only. Do not begin Phase 7 extraction-audit implementation until I say to resume development.

## Project baseline

Project: `document-intelligence-agent` (Windows / Python / virtual environment).
Local path (user-supplied): `C:/Users/dell/OneDrive/Documents/ChatGPT/IntelligentDocReader/document-intelligence-agent`.
This is a local RAG prototype that answers invoice questions with retrieved evidence.

### Ingestion — implemented
- Source: `data/sample.pdf`, 4 PDF pages.
- PDF extraction through `PyPDFLoader(mode="page")`, with path and extension validation, empty-text warning, lazy-loading experiment, separate extraction validator.
- `RecursiveCharacterTextSplitter` chunk size 500, target overlap 100, start offsets: 8 text chunks.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, CPU, 384-dimensional vectors through `HuggingFaceEmbeddings`.
- ChromaDB `PersistentClient` in `data/chroma_db`, collection `invoice_chunks`; 8 stored records, IDs such as `sample-p0-c1`, with text, embedding, and metadata (`source`, 0-indexed `page`, `start_index`). Persistence verified after a Python restart.
- ChromaDB collection's default distance in current experiment is squared L2; smaller means closer, NOT factual proof or a confidence probability.

### Query and agent — implemented
- `retrieval/semantic_search.py`: `search_invoice_chunks(question: str, limit: int=3)` performs query embedding and ChromaDB search, returns chunk ID, text, source, page, distance; validates inputs.
- `agent_tools/invoice_search_tool.py`: LangChain `@tool` `search_invoices(query: str)` wraps retrieval, returns formatted source/page/text evidence.
- `agent/model_experiment.py` initializes `ChatOpenRouter` via environment configuration, model `openai/gpt-4o-mini` (OpenRouter); never expose or repeat API keys.
- `agent/invoice_agent.py` uses LangChain `create_agent(model=initialize_model(),tools=[search_invoices],system_prompt=...)`.
- Tested flow: user question → LLM tool request → LangChain runtime executes tool → query embedding → ChromaDB returns evidence → ToolMessage with matching call ID → LLM responds with grounded answer and citation.
- Retrieval and tool execution are distinct: the LLM requests a call but the agent runtime invokes the tool.

### Test scenarios and evaluation — implemented/reported
- T01: membership charge `USD $37.50`, source citation.
- T02: invoice number `13594027`, source citation.
- T05: payment status cannot be established from extracted evidence; must abstain.
- T06: weather in London is out-of-scope; avoid fabricated weather.
- T07: distance and relevance experiment; membership top-3 distances ~0.884253, 3/3 relevant; weather top-3 distances ~1.873823, 0/3 relevant.
- Evaluators: tool-trace correctness, answer correctness, citation, abstention/out-of-scope, retrieval relevance.
- `precision_at_k` and `recall_at_k` in `evaluation/retrieval_metrics.py`, using shared binary-label and `k` validation; Recall@K requires positive `total_relevant` under this project's contract, raises `ValueError` when it is zero.
- Manual relevance ground truth for all 8 chunks, labels connected by chunk ID; reported membership Precision@3 = 1.00, Recall@3 = 0.375 (3 / 8 relevant); weather recall undefined (0 relevant overall).
- User reported 21 unit-test methods passing. These results reflect the user's reports; no independent local code execution in this handoff.
- Caveat: repeated invoice content can inflate chunk-level relevance scores without adding unique factual evidence.

### Key limitation and current stopping point
- The PDF contains four visually distinct payment-status stamps (PAID, UNPAID, REFUNDED, CANCELLED), which native PDF text extraction did not capture. Do not invent payment status from missing evidence. Improve extraction before re-ingestion.
- Phase 7 'Document Extraction Reliability' has been introduced but **not implemented**. Proposed first exercise: `ingestion/extraction_audit.py` to inspect page-by-page extracted text and exact whole-word status detection. The last asked MCQ, Question 89, concerns why `"PAID" in "UNPAID"` is a false positive. Resume this only after revision.
- UI, upload API, production storage, multiuser authorization, OCR/vision fallback, safe re-ingestion, hybrid BM25, and production deployment remain future enhancements, not established implementations.

## Revision curriculum (one question per turn)
1. Problem statement; RAG versus LLM-only; grounded responses and evidence limits.
2. HLD: ingestion (write path) versus query (read path); caller/callee arrows; current versus proposed components.
3. PDFs, LangChain Documents, metadata, lazy loading, extraction failures.
4. Chunking: why size 500, overlap 100, page and start offsets, duplicate text.
5. Embeddings: 384 dimensions, MiniLM, query vs document embedding, shared vector space.
6. ChromaDB: persistent client, collections, IDs, metadata, squared L2, top-K, limitations.
7. Retrieval: `search_invoice_chunks()`, ranking, vector distance versus true relevance, BM25 vs semantic vs hybrid (conceptual; not implemented).
8. LangChain agent: LLM versus runtime, structured tool call, `ToolMessage`, tool execution, source citations, abstention.
9. Evaluation: T01, T02, T05, T06, T07; trace, correctness, citations, unknown claims.
10. Metrics: manual ground truth, Precision@K, Recall@K, zero-relevant case, duplicate evidence.
11. Diagnose Phase 7 extraction problem; outline next work only if I ask.
12. Final architecture interview drill: explain system end-to-end and trade-offs.

## Teaching protocol
- Start with a concise visual HLD and an easy diagnostic MCQ (Question R1). Stop after one question and wait for my answer.
- On each response, grade the previous answer first, explain the concept in controlled English with one diagram where useful, then give just one MCQ.
- Every 3–4 questions, perform a brief cumulative check or mini-scenario, still one question at a time.
- Keep a running revision score if possible within the chat. Do not claim score across chats without data.
- Ask for code only if a concept requires a small exercise, and supply hints/interfaces instead of full solutions.
