from pathlib import Path

import chromadb


CHROMA_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "chroma_db"
COLLECTION_NAME = "invoice_chunks"
OCR_COLLECTION_NAME = "invoice_chunks_ocr_v1"
FINANCIAL_BENCHMARK_COLLECTION = "financial_benchmark_v1"


# Purpose: Open a named persistent collection.
# Why: Reuse stored evidence across runs.
# Input: name (str)
# Output: Chroma Collection.
# Design: Open existing records without automatic embeddings.
def open_collection(name: str) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    return client.get_collection(name=name, embedding_function=None)


# Purpose: Open the native invoice collection.
# Why: Use a consistent baseline index.
# Input: No explicit arguments.
# Output: Chroma Collection.
# Design: Use the shared collection opener.
def open_invoice_collection() -> chromadb.Collection:
    return open_collection(COLLECTION_NAME)


# Purpose: Create or open the persistent baseline collection.
# Why: Allow the chroma experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )
    print(f"Storage: {CHROMA_DIRECTORY}")
    print(f"Collection: {collection.name}")
    print(f"Stored records: {collection.count()}")


if __name__ == "__main__":
    main()
