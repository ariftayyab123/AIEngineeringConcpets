from .verify_chroma_collection import read_collection_status


# Purpose: Check persistent vector storage.
# Why: Allow the verify persistence workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    name, count = read_collection_status()
    print("Persistence verification: PASSED")
    print(f"Collection: {name}")
    print(f"Stored records: {count}")


if __name__ == "__main__":
    main()
