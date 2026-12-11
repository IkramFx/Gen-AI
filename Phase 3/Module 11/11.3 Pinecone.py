# pip install pinecone
from pinecone import Pinecone, ServerlessSpec
import os
import hashlib
import math
import re
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
module_dir = Path(__file__).resolve().parent
load_dotenv(module_dir / ".env")
load_dotenv(module_dir.parent / "Module 10" / ".env", override=False)
load_dotenv(module_dir.parent / "Module 9" / ".env", override=False)

# Requires: PINECONE_API_KEY in .env
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def embed(texts: list[str]) -> list[list[float]]:
    try:
        resp = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        return [
            e.embedding for e in sorted(resp.data, key=lambda x: x.index)
        ]
    except Exception as error:
        if getattr(error, "status_code", None) != 404:
            raise

    dimensions = 256
    embeddings = []
    for text in texts:
        vector = [0.0] * dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or [text.lower()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        length = math.sqrt(sum(value * value for value in vector)) or 1.0
        embeddings.append([value / length for value in vector])
    return embeddings

# --- Connect to Pinecone ---
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
INDEX_NAME = "ai-knowledge-base"

# Create index if it doesn't exist
if INDEX_NAME not in pc.list_indexes().names(): pc.create_index(
    name=INDEX_NAME, 
    dimension=1536, # text-embedding-3-small dimension
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(INDEX_NAME)
# --- Upsert vectors ---
documents = [
    {"id": "d1", "text": "RAG connects LLMs to external knowledge bases."},
    {"id": "d2", "text": "Fine-tuning updates model weights on task-specific data."},
    {"id": "d3", "text": "ChromaDB is an open-source local vector database."},
    ]

vectors = [
    {
        "id": doc["id"],
        "values": embed([doc["text"]])[0],
        "metadata": {"text": doc["text"], "source": "guide"},
        }
for doc in documents
]

index.upsert(vectors=vectors)
print(index.describe_index_stats())

# --- Query ---
q_vector = embed(["how to add external knowledge to an LLM?"])[0]
results = index.query(
    vector=q_vector,
    top_k=3,
    include_metadata=True,
    )
for match in results["matches"]:print(f"[{match['score']:.4f}]{match['metadata']['text']}")

# --- Metadata filter ---
filtered = index.query(
    vector=q_vector,
    top_k=3,
    filter={"source": {"$eq": "guide"}},
    include_metadata=True,
)