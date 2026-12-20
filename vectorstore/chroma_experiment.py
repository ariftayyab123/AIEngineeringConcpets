from pathlib import Path

import chromadb


# Resolve the root relative to this file rather than the current working
# directory. parents[0] is vectorstore and parents[1] is the project root. The
# slash operator joins pathlib Path components.
CHROMA_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "chroma_db"
COLLECTION_NAME = "invoice_chunks"
OCR_COLLECTION_NAME = "invoice_chunks_ocr_v1"
FINANCIAL_BENCHMARK_COLLECTION = "financial_benchmark_v1"


# A PersistentClient connects to the directory managed by ChromaDB. A
# collection is a named group of records within that database. get_collection
# requires the collection to already exist, which exposes a missing index as an
# error. embedding_function=None means our caller supplies document and query
# vectors explicitly. Input is a collection name; output is a reusable
# collection handle.
def open_collection(name: str) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    return client.get_collection(name=name, embedding_function=None)


# The original invoice index is the default native-text collection used by
# existing retrieval code. This wrapper centralizes the name and storage
# location; changing the working directory has no effect on the database path.
def open_invoice_collection() -> chromadb.Collection:
    return open_collection(COLLECTION_NAME)


# Run the standalone persistence experiment. get_or_create_collection creates
# the baseline collection if absent and reopens it otherwise; count reads the
# number of stored records. This is useful at initialization, while normal
# retrieval uses get_collection to require an existing index.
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
