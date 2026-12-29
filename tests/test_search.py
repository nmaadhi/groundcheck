"""Search tests. Real embedding model, real index (a copy), no Groq calls."""

import pytest

from src import store

pytestmark = pytest.mark.usefixtures("index_copy")

HOSTEL = "hostel_mess_rules.pdf"


def test_bundled_documents_are_indexed():
    sources = {s["source"]: s["chunks"] for s in store.list_sources()}
    assert {HOSTEL, "vtv_rulebook.pdf"} <= sources.keys()
    assert all(count > 0 for count in sources.values())


@pytest.mark.parametrize("question, phrase", [
    ("Can I bring outside food into the mess?", "Outside food"),
    ("Are electrical appliances allowed in hostel rooms?",
     "electrical appliances"),
])
def test_search_finds_the_right_rule(question, phrase):
    hits = store.search(question, k=5)
    assert hits[0]["source"] == HOSTEL
    assert any(phrase in hit["text"] for hit in hits)


def test_results_are_ordered_and_limited_to_k():
    scores = [h["similarity"] for h in store.search("mess rules", k=3)]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)


def test_citation_matches_source_and_page():
    hit = store.search("mess rules", k=1)[0]
    assert hit["citation"] == f"{hit['source']} p.{hit['page']}"


def test_source_filter_only_returns_that_document():
    # The best matches are in the hostel PDF, so the filter has work to do.
    hits = store.search("outside food in the mess", k=5,
                        source="vtv_rulebook.pdf")
    assert hits
    assert {h["source"] for h in hits} == {"vtv_rulebook.pdf"}
