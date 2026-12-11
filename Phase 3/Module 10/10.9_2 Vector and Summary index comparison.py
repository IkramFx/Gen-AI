from llama_index.core import Document, SummaryIndex, VectorStoreIndex


def compare_indexes() -> None:
    paragraphs = [Document(text=f"Fact {index}: Example paragraph about topic {index}.") for index in range(1, 11)]
    vector_index = VectorStoreIndex.from_documents(paragraphs)
    summary_index = SummaryIndex.from_documents(paragraphs)
    questions = [
        "Which paragraph mentions fact 7?",
        "Summarise the topics covered by all paragraphs.",
        "What is the final fact?",
        "Compare the first and last paragraphs.",
        "What information appears across this corpus?",
    ]
    for question in questions:
        print("\nQuestion:", question)
        print("Vector:", vector_index.as_query_engine().query(question))
        print("Summary:", summary_index.as_query_engine().query(question))
