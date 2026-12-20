from langchain.tools import tool

from retrieval.semantic_search import search_invoice_chunks


# The @tool decorator exposes the query parameter and docstring as a schema the
# chat model can use when selecting an action. Input is a question string;
# internally call the existing semantic retriever and render its evidence with
# chunk identity, distance, source and human-readable one-based page. Return
# evidence for the model to reason over.
@tool
def search_invoices(query: str) -> str:
    """Search indexed invoices and return source evidence for invoice questions."""
    query = query.strip()
    if not query:
        raise ValueError("Query must contain text.")

    chunks = search_invoice_chunks(query)
    if not chunks:
        return "No invoice evidence found."

    results = []
    for rank, chunk in enumerate(chunks, start=1):
        results.append(
            f"Result {rank}\n"
            f"Source: {chunk['source']}\n"
            f"Page: {chunk['page'] + 1}\n"
            f"Chunk ID: {chunk['id']}\n"
            f"Distance: {chunk['distance']:.6f}\n\n"
            f"Evidence:\n{chunk['text']}"
        )
    return "\n\n".join(results)


# Purpose: Run the semantic invoice tool example.
# Why: Allow the invoice search tool workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    print(search_invoices.invoke({
        "query": "How much was charged for the monthly membership?",
    }))


if __name__ == "__main__":
    main()
