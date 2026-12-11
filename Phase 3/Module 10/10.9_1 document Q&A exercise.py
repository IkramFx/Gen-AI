import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


class TextQaSystem:
    def __init__(self, folder: str) -> None:
        load_dotenv()
        Settings.llm = OpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
        Settings.embed_model = OpenAIEmbedding(
            model="text-embedding-3-small",
            api_key=os.environ["OPENAI_API_KEY"],
        )
        documents = SimpleDirectoryReader(folder, required_exts=[".txt"]).load_data()
        self.index = VectorStoreIndex.from_documents(documents)

    def ask(self, question: str) -> dict:
        response = self.index.as_query_engine().query(question)
        sources = sorted({
            node.metadata.get("file_name", node.metadata.get("filename", "unknown"))
            for node in response.source_nodes
        })
        return {"answer": str(response), "sources": sources}


if __name__ == "__main__":
    print(TextQaSystem(Path(__file__).resolve().parent).ask("What topics are documented?"))
