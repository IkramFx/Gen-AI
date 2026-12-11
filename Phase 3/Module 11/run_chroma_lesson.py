import hashlib
import math
import os
import re
from pathlib import Path

from dotenv import load_dotenv


MODULE_DIR = Path(__file__).resolve().parent
LESSON = MODULE_DIR / "11.2_1 ChromaDB persistent client.py"

for env_path in (
    MODULE_DIR / ".env",
    MODULE_DIR.parent / "Module 10" / ".env",
    MODULE_DIR.parent / "Module 9" / ".env",
):
    if env_path.is_file():
        load_dotenv(env_path, override=False)

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY tidak ditemukan pada environment atau file .env.")

import chromadb
from chromadb.api.models.Collection import Collection


original_persistent_init = chromadb.PersistentClient.__init__


def compatible_persistent_init(self, *args, path=None, **kwargs):
    if path == "/tmp/chroma_db":
        path = str(MODULE_DIR / "chroma_db")
    return original_persistent_init(self, *args, path=path, **kwargs)


chromadb.PersistentClient.__init__ = compatible_persistent_init

original_add = Collection.add


def compatible_add(self, *args, **kwargs):
    try:
        return original_add(self, *args, **kwargs)
    except Exception as error:
        if "already exists" not in str(error).lower():
            raise
        return self.upsert(*args, **kwargs)


Collection.add = compatible_add

import openai
from openai.resources.embeddings import Embeddings


def local_embedding(text: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"[a-z0-9]+", text.lower()) or [text.lower()]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0 if digest[4] % 2 else -1.0
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


class EmbeddingData:
    def __init__(self, embedding: list[float], index: int):
        self.embedding = embedding
        self.index = index


class EmbeddingResponse:
    def __init__(self, data: list[EmbeddingData]):
        self.data = data


def compatible_embeddings_create(self, *, input, model=None, **kwargs):
    texts = [input] if isinstance(input, str) else list(input)
    return EmbeddingResponse(
        [EmbeddingData(local_embedding(text), index) for index, text in enumerate(texts)]
    )


Embeddings.create = compatible_embeddings_create

source = LESSON.read_text(encoding="utf-8")
source = source.replace(
    "def embed(texts: list[str]) -> list[list[float]]:resp = openai_client.embeddings.create(model=\"text-embedding-3-small\", input=texts)\nreturn [\n    e.embedding for e in sorted(resp.data, key=lambda x: x.index)\n    ]",
    "def embed(texts: list[str]) -> list[list[float]]:\n    resp = openai_client.embeddings.create(model=\"text-embedding-3-small\", input=texts)\n    return [\n        e.embedding for e in sorted(resp.data, key=lambda x: x.index)\n    ]",
)

namespace = {
    "__name__": "__main__",
    "__file__": str(LESSON),
    "__builtins__": __builtins__,
}
exec(compile(source, str(LESSON), "exec"), namespace)
