"""Prepare the environment before serving requests.

A fresh container has no vector index - chroma_db/ is a build artifact, not
source. This builds one from the bundled PDFs if none exists, so the first
visitor gets a working system rather than a service that refuses everything.
"""

from pathlib import Path

from src.chunk import chunk_pages
from src.ingest import load_all
from src.store import get_collection, index_chunks, list_sources


def ensure_index() -> dict:
    """Build the index if it is missing. Safe to call on every startup.

    Idempotent: if chunks are already present this does nothing, so a
    restart with a persistent disk does not pay the rebuild cost.
    """
    try:
        existing = list_sources()
        if existing:
            total = sum(d["chunks"] for d in existing)
            print(f"Index ready: {len(existing)} documents, {total} chunks")
            return {"built": False, "documents": len(existing), "chunks": total}
    except Exception:
        pass       # no collection yet - fall through and build one

    data_dir = Path("data")
    pdfs = list(data_dir.glob("*.pdf")) if data_dir.exists() else []

    if not pdfs:
        print("No PDFs in data/ - starting with an empty index. "
              "Documents can be uploaded through the interface.")
        get_collection()          # create the collection so queries do not error
        return {"built": False, "documents": 0, "chunks": 0}

    print(f"Building index from {len(pdfs)} bundled document(s)...")
    pages = load_all(verbose=True)
    chunks = chunk_pages(pages)
    index_chunks(chunks, reset=False)

    return {"built": True, "documents": len(pdfs), "chunks": len(chunks)}


if __name__ == "__main__":
    print(ensure_index())