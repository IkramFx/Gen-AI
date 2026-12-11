import os
import runpy
import types
import hashlib
import math
import re
from pathlib import Path

from dotenv import load_dotenv


MODULE_DIR = Path(__file__).resolve().parent
SETUP_FILE = MODULE_DIR / "11.2_1 ChromaDB persistent client.py"
FILTER_FILE = MODULE_DIR / "11.2_2 ChromaDB metadata filtering.py"

for env_file in (
    MODULE_DIR / ".env",
    MODULE_DIR.parent / "Module 10" / ".env",
    MODULE_DIR.parent / "Module 9" / ".env",
):
    if env_file.is_file():
        load_dotenv(env_file, override=False)
        break

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY tidak ditemukan pada environment atau file .env.")

import chromadb
from chromadb.api.models.Collection import Collection
from openai.resources.embeddings import Embeddings


def local_embedding(text: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"[a-z0-9]+", str(text).lower()) or [str(text).lower()]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0 if digest[4] % 2 else -1.0
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


original_embeddings_create = Embeddings.create


def embedding_create(self, *args, **kwargs):
    try:
        return original_embeddings_create(self, *args, **kwargs)
    except Exception as error:
        if getattr(error, "status_code", None) != 404:
            raise
        text_input = kwargs.get("input", [])
        texts = [text_input] if isinstance(text_input, str) else list(text_input)
        data = [
            types.SimpleNamespace(
                embedding=local_embedding(text),
                index=index,
            )
            for index, text in enumerate(texts)
        ]
        return types.SimpleNamespace(data=data)


Embeddings.create = embedding_create

original_persistent_init = chromadb.PersistentClient.__init__


def persistent_init(self, *args, path=None, **kwargs):
    if path == "/tmp/chroma_db":
        path = str(MODULE_DIR / "chroma_db")
    return original_persistent_init(self, *args, path=path, **kwargs)


chromadb.PersistentClient.__init__ = persistent_init

original_add = Collection.add


def collection_add(self, *args, **kwargs):
    try:
        return original_add(self, *args, **kwargs)
    except Exception as error:
        if "already exists" not in str(error).lower():
            raise
        return self.upsert(*args, **kwargs)


Collection.add = collection_add

setup_namespace = runpy.run_path(str(SETUP_FILE), run_name="__module11_setup__")

original_query = Collection.query


def collection_query(self, *args, **kwargs):
    result = original_query(self, *args, **kwargs)
    if kwargs.get("where"):
        print("\nFiltered results:")
        for document, distance in zip(
            result.get("documents", [[]])[0],
            result.get("distances", [[]])[0],
        ):
            print(f" [{distance:.4f}] {document}")
    return result


Collection.query = collection_query

namespace = dict(setup_namespace)
namespace["__name__"] = "__main__"
namespace["__file__"] = str(FILTER_FILE)

source = FILTER_FILE.read_text(encoding="utf-8")
exec(compile(source, str(FILTER_FILE), "exec"), namespace)
