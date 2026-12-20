from .chroma_experiment import open_invoice_collection


# Reopen the existing persistent collection and read its name and record count.
# Unlike creation, opening an existing collection fails when the database has
# no such collection, so this confirms persistence across processes.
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
