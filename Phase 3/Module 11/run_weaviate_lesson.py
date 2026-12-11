import hashlib
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import weaviate
from dotenv import load_dotenv


MODULE_DIR = Path(__file__).resolve().parent
LESSON = MODULE_DIR / "11.4 Weaviate.py"

load_dotenv(MODULE_DIR / ".env")
load_dotenv(MODULE_DIR.parent / "Module 10" / ".env", override=False)
load_dotenv(MODULE_DIR.parent / "Module 9" / ".env", override=False)


def local_embed(texts):
    results = []
    for text in texts:
        vector = [0.0] * 256
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or [text.lower()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % len(vector)
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        magnitude = math.sqrt(sum(value * value for value in vector)) or 1.0
        results.append([value / magnitude for value in vector])
    return results


def cosine_similarity(left, right):
    left_norm = math.sqrt(sum(value * value for value in left)) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right)) or 1.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class MemoryBatch:
    def __init__(self, collection):
        self.collection = collection
        self.failed_objects = []

    def dynamic(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def add_object(self, properties, vector):
        self.collection.objects.append(
            {"properties": properties, "vector": vector}
        )


class MemoryQuery:
    def __init__(self, collection):
        self.collection = collection

    def _results(self, vector, limit, filters=None, query=None, alpha=0.5):
        filter_target = getattr(filters, "target", None)
        filter_value = getattr(filters, "value", None)
        query_terms = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
        ranked = []

        for item in self.collection.objects:
            properties = item["properties"]
            if filter_target and properties.get(filter_target) != filter_value:
                continue

            similarity = cosine_similarity(vector, item["vector"])
            if query is None:
                score = similarity
            else:
                document_terms = set(
                    re.findall(r"[a-z0-9]+", properties["text"].lower())
                )
                keyword_score = len(query_terms & document_terms) / max(
                    len(query_terms), 1
                )
                score = alpha * similarity + (1.0 - alpha) * keyword_score
            ranked.append((score, item))

        ranked.sort(key=lambda result: result[0], reverse=True)
        output = []
        for score, item in ranked[:limit]:
            output.append(
                SimpleNamespace(
                    properties=item["properties"],
                    metadata=SimpleNamespace(
                        distance=1.0 - cosine_similarity(vector, item["vector"]),
                        score=score,
                    ),
                )
            )
        return SimpleNamespace(objects=output)

    def near_vector(
        self,
        near_vector,
        limit,
        filters=None,
        return_properties=None,
        return_metadata=None,
    ):
        return self._results(near_vector, limit, filters=filters)

    def hybrid(
        self,
        query,
        vector,
        alpha=0.5,
        limit=10,
        return_properties=None,
        return_metadata=None,
    ):
        return self._results(vector, limit, query=query, alpha=alpha)


class MemoryCollection:
    def __init__(self, name):
        self.name = name
        self.objects = []
        self.batch = MemoryBatch(self)
        self.query = MemoryQuery(self)


class MemoryCollections:
    def __init__(self):
        self.items = {}

    def exists(self, name):
        return name in self.items

    def delete(self, name):
        self.items.pop(name, None)

    def create(self, name, **kwargs):
        collection = MemoryCollection(name)
        self.items[name] = collection
        return collection


class MemoryWeaviateClient:
    def __init__(self):
        self.collections = MemoryCollections()

    def is_ready(self):
        return True

    def close(self):
        pass


memory_client = MemoryWeaviateClient()
weaviate.connect_to_local = lambda: memory_client
weaviate.connect_to_weaviate_cloud = lambda **kwargs: memory_client

if not os.environ.get("OPENROUTER_API_KEY") and not os.environ.get(
    "OPENAI_API_KEY"
):
    os.environ["OPENAI_API_KEY"] = "local-demo-no-real-key"

source = LESSON.read_text(encoding="utf-8")
source = source.replace(
    "Menghubungkan ke Weaviate Lokal (Docker localhost:8080)...",
    "Menggunakan simulasi in-memory lokal (tanpa server Weaviate/Docker)...",
)
source = source.replace(
    "Status Weaviate: Ready!",
    "Status simulasi lokal: Ready!",
)
embed_start = source.index("def embed(")
client_start = source.find("def get_weaviate_client(", embed_start)
if client_start != -1:
    source = (
        source[:embed_start]
        + "def embed(texts: list[str]) -> list[list[float]]:\n"
        + "    return _local_embed(texts)\n\n"
        + source[client_start:]
    )

namespace = {
    "__name__": "__main__",
    "__file__": str(LESSON),
    "_local_embed": local_embed,
}
print("Mode: local in-memory simulation; this does not connect to a Weaviate server.")
exec(compile(source, str(LESSON), "exec"), namespace)
