from pathlib import Path
import runpy

from dotenv import load_dotenv


module_dir = Path(__file__).resolve().parent
for env_file in (
    module_dir / ".env",
    module_dir.parent / "Module 10" / ".env",
    module_dir.parent / "Module 9" / ".env",
):
    if env_file.is_file():
        load_dotenv(env_file, override=False)
        break

setup_namespace = runpy.run_path(
    str(module_dir / "11.2_1 ChromaDB persistent client.py"),
    run_name="__module11_setup__",
)
collection = setup_namespace["collection"]
embed = setup_namespace["embed"]
q_embed = setup_namespace["q_embed"]

# Filter by metadata before similarity ranking
results_filtered = collection.query(
    query_embeddings=[q_embed],
    n_results=3,
    where={"category": {"$eq": "technique"}}, # pre-filter
    include=["documents", "distances"],
    )
print("\nFiltered results:")
for doc, dist in zip(
    results_filtered["documents"][0],
    results_filtered["distances"][0],
):
    print(f" [{dist:.4f}] {doc}")

# Update a document
collection.update(
    ids=["doc_0"],
    documents=["RAG retrieves external documents and injectsthem into the LLM context."],
    embeddings=embed(["RAG retrieves external documents and injects them into the LLM context."]),
    )

# Delete a document
collection.delete(ids=["doc_4"])
print(f"After delete, count:{collection.count()}")