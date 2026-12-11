import hashlib

from langchain_core.documents import Document


def multi_query_retrieve(query: str, documents: list[Document], paraphrases: list[str] | None = None):
    if paraphrases is None:
        paraphrases = [
            f"In other words, {query}",
            f"Explain: {query}",
            f"What is meant by {query}?",
        ]

    terms = [query, *paraphrases]
    union: dict[str, Document] = {}
    for variant in terms:
        words = set(variant.lower().split())
        for document in documents:
            score = len(words.intersection(document.page_content.lower().split()))
            if score:
                digest = hashlib.sha256(document.page_content.encode()).hexdigest()
                union.setdefault(digest, document)
    return list(union.values())


if __name__ == "__main__":
    documents = [
        Document(page_content="RAG retrieves relevant knowledge at inference time."),
        Document(page_content="Fine-tuning adapts model weights to a task."),
        Document(page_content="Vector databases index embeddings."),
    ]
    print(multi_query_retrieve(
        "How does RAG access external knowledge?",
        documents,
        ["How does retrieval augmented generation use outside data?", "What data does RAG retrieve?"],
    ))
