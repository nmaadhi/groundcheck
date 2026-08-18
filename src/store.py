"""Embed chunks and store them in a persistent vector database."""

import shutil
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.chunk import Chunk, chunk_pages
from src.ingest import load_all

EMBED_MODEL = "all-MiniLM-L6-v2"
DB_PATH = "chroma_db"
COLLECTION = "groundcheck"

_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        print(f"Loading embedding model {EMBED_MODEL}...")
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Turn text into vectors. Same model must be used for chunks and queries."""
    model = get_model()
    vectors = model.encode(texts, show_progress_bar=len(texts) > 100)
    return vectors.tolist()


def get_collection(reset: bool = False):
    """Open (or recreate) the persistent collection."""
    if reset and Path(DB_PATH).exists():
        shutil.rmtree(DB_PATH)

    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},   # cosine, not the default L2
    )


def index_chunks(chunks: list[Chunk], reset: bool = True) -> None:
    """Embed every chunk and write it to the vector store."""
    collection = get_collection(reset=reset)

    texts = [c.text for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    vectors = embed(texts)

    collection.add(
        ids=[c.id for c in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {"source": c.source, "page": c.page_number, "citation": c.citation}
            for c in chunks
        ],
    )
    print(f"Indexed {collection.count()} chunks into {DB_PATH}/")


def search(query: str, k: int = 5, source: str | None = None) -> list[dict]:
    """Find the k chunks most similar in meaning to the query."""
    collection = get_collection()
    query_vector = embed([query])[0]

    where = {"source": source} if source else None

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        where=where,
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": doc,
            "citation": meta["citation"],
            "source": meta["source"],
            "page": meta["page"],
            "similarity": 1 - dist,      # Chroma returns distance, not similarity
        })
    return hits


if __name__ == "__main__":
    # --- Demo 1: what embeddings actually do ---
    print("=" * 60)
    print("Embedding demo: same meaning, different words")
    print("=" * 60)

    import numpy as np
    samples = [
        "minimum attendance of 75 percent is required",
        "how many classes am I allowed to miss?",
        "the hostel mess serves dinner until 9pm",
    ]
    vecs = np.array(embed(samples))
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    print(f"\nVector dimensions: {vecs.shape[1]}")
    print(f"\n  A vs B (related)   : {vecs[0] @ vecs[1]:.3f}")
    print(f"  A vs C (unrelated) : {vecs[0] @ vecs[2]:.3f}")

    # --- Build the index ---
    print("\n" + "=" * 60)
    print("Indexing corpus")
    print("=" * 60)

    pages = load_all(verbose=False)
    chunks = chunk_pages(pages)
    index_chunks(chunks, reset=True)

    # --- Demo 2: search it ---
    print("\n" + "=" * 60)
    print("Search demo")
    print("=" * 60)

    for q in ["what is the minimum attendance requirement",
              "what are the mess timings"]:
        print(f"\nQUERY: {q}")
        for i, hit in enumerate(search(q, k=3), 1):
            preview = hit["text"][:120].replace("\n", " ")
            print(f"  {i}. [{hit['similarity']:.3f}] {hit['citation']}")
            print(f"     {preview}...")