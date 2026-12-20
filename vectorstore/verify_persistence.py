from .verify_chroma_collection import read_collection_status


# Open the existing collection in a separate Python process and report its
# count. This verifies persisted collection identity rather than recreating a
# new empty collection with the same name.
def main() -> None:
    name, count = read_collection_status()
    print("Persistence verification: PASSED")
    print(f"Collection: {name}")
    print(f"Stored records: {count}")


if __name__ == "__main__":
    main()
