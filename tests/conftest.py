"""Shared test setup. pytest loads this file before any test file."""

import os
import shutil

import pytest

# src/llm.py refuses to import without a key. Set a fake one before anything
# from src is imported. load_dotenv() never overrides a variable that already
# exists, so tests cannot use the real key from .env, even by accident.
os.environ["GROQ_API_KEY"] = "fake-key-for-tests"


@pytest.fixture
def index_copy(tmp_path, monkeypatch):
    """Point the vector store at a throwaway copy of chroma_db/.

    Chroma writes to its files even when it is only reading. chroma_db/ is
    committed to git, so testing on the original would leave it modified.
    """
    from src import store

    copy = tmp_path / "chroma_db"
    shutil.copytree(store.DB_PATH, copy)
    monkeypatch.setattr(store, "DB_PATH", str(copy))
