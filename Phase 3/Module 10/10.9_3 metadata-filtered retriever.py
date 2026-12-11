from llama_index.core import Document
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters


def build_filters(year: int, topic: str) -> MetadataFilters:
    return MetadataFilters(filters=[
        MetadataFilter(key="year", value=year),
        MetadataFilter(key="topic", value=topic),
    ])


if __name__ == "__main__":
    documents = [
        Document(text="Embedding study 2024", metadata={"year": 2024, "topic": "embeddings"}),
        Document(text="Embedding study 2023", metadata={"year": 2023, "topic": "embeddings"}),
        Document(text="RAG study 2024", metadata={"year": 2024, "topic": "rag"}),
    ]
    print(documents)
    print(build_filters(2024, "embeddings"))
