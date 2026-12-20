from .chroma_experiment import open_invoice_collection


# Purpose: Read the collection name and count.
# Why: Check persistence and access.
# Input: No explicit arguments.
# Output: Name and count tuple.
# Design: Open the existing collection.
def read_collection_status() -> tuple[str, int]:
    collection = open_invoice_collection()
    return collection.name, collection.count()


# Purpose: Read persistent collection status.
# Why: Allow the verify chroma collection workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    name, count = read_collection_status()
    print(f"Collection: {name}")
    print(f"Stored records: {count}")


if __name__ == "__main__":
    main()
