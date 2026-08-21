"""Embed chunks and store them in a persistent vector database."""

import shutil
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from src.chunk import Chunk, chunk_pages
from src.ingest import load_all, load_pdf

DB_PATH = "chroma_db"
COLLECTION = "groundcheck"

_embedder = None


def get_embedder():
    """ONNX MiniLM, loaded lazily.

    Same all-MiniLM-L6-v2 model as sentence-transformers, but running on
    onnxruntime instead of PyTorch - roughly 40MB of memory rather than 400.
    At query time this is one matrix multiply; shipping a full deep learning
    framework to do it is what killed the container on a 512MB free tier.
    """
    global _embedder
    if _embedder is None:
        print("Loading ONNX embedding model (all-MiniLM-L6-v2)...")
        _embedder = embedding_functions.ONNXMiniLM_L6_V2()
    return _embedder


def embed(texts: list[str]) -> list[list[float]]:
    """Turn text into vectors. Same model must be used for chunks and queries."""
    return get_embedder()(texts)


def get_collection(reset: bool = False):
    """Open (or recreate) the persistent collection."""
    if reset and Path(DB_PATH).exists():
        shutil.rmtree(DB_PATH)

    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        name=COLLECTION,
        # Chroma defaults to L2. Sentence-transformer embeddings are built
        # for cosine, and the wrong metric fails silently - no error, just
        # quietly worse rankings.
        metadata={"hnsw:space": "cosine"},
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
            # Chroma returns distance (lower is better). Humans reason about
            # similarity (higher is better). Convert at the boundary so no
            # downstream code has to remember which direction is good.
            "similarity": 1 - dist,
        })
    return hits


# --------------------------------------------------- document management

def list_sources() -> list[dict]:
    """Which documents are indexed, and how many chunks each contributed."""
    collection = get_collection()
    data = collection.get(include=["metadatas"])

    counts: dict[str, int] = {}
    for meta in data["metadatas"]:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1

    return [{"source": s, "chunks": n} for s, n in sorted(counts.items())]


def sample_text(source: str, chars: int = 220) -> str:
    """A short excerpt from one document.

    Used to describe the corpus to the Router. A filename is a label someone
    chose; the opening text is what the document actually is.
    """
    collection = get_collection()
    data = collection.get(where={"source": source}, limit=1,
                          include=["documents"])
    docs = data.get("documents") or []
    return docs[0][:chars].replace("\n", " ") if docs else ""


def add_document(path: Path) -> dict:
    """Index one PDF without touching the rest of the collection.

    Uses upsert rather than add, so re-uploading the same file replaces its
    chunks instead of duplicating them. That works because chunk IDs are
    deterministic per document - source::pN::cM - a decision made in Phase 1
    for a different reason.
    """
    pages = load_pdf(path, verbose=False)
    if not pages:
        raise ValueError("no extractable text - the PDF may be scanned")

    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("no usable chunks after splitting")

    collection = get_collection()
    vectors = embed([c.text for c in chunks])

    collection.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[
            {"source": c.source, "page": c.page_number, "citation": c.citation}
            for c in chunks
        ],
    )

    return {
        "source": path.name,
        "pages": len(pages),
        "chunks": len(chunks),
        "characters": sum(len(p.text) for p in pages),
    }


def remove_document(source: str) -> int:
    """Delete every chunk belonging to one document. Returns how many.

    Fetches IDs first rather than deleting by where clause, so the count can
    be reported - a silent delete leaves the user guessing.
    """
    collection = get_collection()
    existing = collection.get(where={"source": source}, include=[])
    ids = existing.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)


if __name__ == "__main__":
    import numpy as np

    print("=" * 60)
    print("Embedding demo: same meaning, different words")
    print("=" * 60)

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

    print("\n" + "=" * 60)
    print("Indexing corpus")
    print("=" * 60)

    pages = load_all(verbose=False)
    chunks = chunk_pages(pages)
    index_chunks(chunks, reset=True)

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