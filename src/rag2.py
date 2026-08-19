"""RAG with structured output. The Phase 3 version of rag.py.

rag.py (naive) is kept intact so the Phase 2 baseline stays reproducible.
"""

from src.llm import SMART_MODEL
from src.schemas import Answer
from src.store import search
from src.structured import call_structured

SYSTEM_PROMPT = """You answer questions about institutional documents using \
ONLY the CONTEXT provided.

Rules for claims:
- Each claim must be ONE fact. Do not combine several facts into one claim.
- The 'quote' field must contain words copied EXACTLY from the context, \
character for character. Never paraphrase in the quote field.
- The 'citation' must be copied exactly from the CITATION line of the source \
you used. It must look like 'filename.pdf p.3' with nothing before or after. \
Do NOT include the "Source N" label.
- Do not state anything the context does not say. If you are reasoning beyond \
what is written, say so explicitly in the claim text.

When to refuse (set answered to false):
- not_in_documents: the context does not cover this topic
- false_premise: the question assumes something the context contradicts or \
never establishes
- out_of_scope: the question is not about these documents at all

Refusing is correct behaviour, not failure. Never guess to seem helpful."""


# Appended to the answerer prompt on a retry. Without this the answerer has no
# memory of the previous attempt and simply reproduces the same claim.
RETRY_GUIDANCE = """
---

IMPORTANT - YOUR PREVIOUS ATTEMPT FAILED VERIFICATION.

These claims were rejected because they said more than the source text does:

{failures}

Rules for this attempt:
- Do NOT repeat those claims in the same form.
- State ONLY what the quote literally says. Do not extend a general rule to a
  specific case the source never names.
- If a rule mentions a category, state the category. Do not name an example
  the source does not name.
- If you cannot make a supportable claim, set answered=false with
  refusal_reason=not_in_documents. Refusing is better than overreaching.
"""


def build_context(chunks: list[dict]) -> str:
    """Label each chunk so the citation string is unambiguous."""
    blocks = [
        f"[Source {i}]\nCITATION: {c['citation']}\n\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    ]
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, chunks: list[dict]) -> str:
    """First-attempt answerer prompt."""
    context = build_context(chunks)
    return f"CONTEXT:\n\n{context}\n\n---\n\nQUESTION: {question}"


def build_retry_prompt(question: str,
                       chunks: list[dict],
                       failures: list[dict]) -> str:
    """Answerer prompt that includes what the Verifier rejected last time."""
    context = build_context(chunks)

    failure_lines = "\n".join(
        f"- claim: \"{f['claim']}\"\n  rejected because: {f['reason']}"
        for f in failures
    )

    return (
        f"CONTEXT:\n\n{context}\n\n---\n\nQUESTION: {question}\n"
        + RETRY_GUIDANCE.format(failures=failure_lines)
    )


def quote_check(answer: Answer, chunks: list[dict]) -> list[dict]:
    """Cheap deterministic check: is each quote really in the retrieved text?

    No LLM call. Catches fabricated evidence, not stretched inference.
    """
    haystack = " ".join(c["text"] for c in chunks).lower()
    results = []
    for claim in answer.claims:
        q = claim.quote.lower().strip().rstrip(".")
        results.append({
            "claim": claim.text,
            "quote": claim.quote,
            "citation": claim.citation,
            "quote_found": q in haystack,
        })
    return results


def answer_structured(question: str, k: int = 5, model: str = SMART_MODEL) -> dict:
    """Retrieve, then generate a validated Answer object."""
    chunks = search(question, k=k)
    prompt = build_prompt(question, chunks)

    result = call_structured(SYSTEM_PROMPT, prompt, Answer, model=model)
    ans: Answer = result.data

    checks = quote_check(ans, chunks)

    return {
        "question": question,
        "answer": ans,
        "rendered": ans.render(),
        "answered": ans.answered,
        "refusal_reason": ans.refusal_reason.value if ans.refusal_reason else None,
        "num_claims": len(ans.claims),
        "quote_checks": checks,
        "quotes_verified": sum(1 for c in checks if c["quote_found"]),
        "chunks": chunks,
        "top_similarity": chunks[0]["similarity"] if chunks else 0.0,
        "attempts": result.attempts,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
    }


def show(r: dict, verbose: bool = False) -> None:
    print(f"\nQ: {r['question']}")
    print(f"\n{r['rendered']}")

    if r["answered"]:
        print(f"\n   quote check: {r['quotes_verified']}/{r['num_claims']} verified")
        for c in r["quote_checks"]:
            mark = "OK  " if c["quote_found"] else "FAIL"
            print(f"   [{mark}] {c['claim'][:70]}")
            if not c["quote_found"]:
                print(f"          quote not in context: {c['quote'][:70]}")

    print(f"\n   retrieved  : {len(r['chunks'])} chunks, "
          f"top similarity {r['top_similarity']:.3f}")
    print(f"   cost       : ${r['cost_usd']:.6f} | {r['latency_ms']:.0f} ms | "
          f"{r['attempts']} attempt(s)")

    if verbose:
        print("\n   --- retrieved chunks ---")
        for i, c in enumerate(r["chunks"], start=1):
            preview = c["text"][:100].replace("\n", " ")
            print(f"   {i}. [{c['similarity']:.3f}] {c['citation']}  {preview}...")


if __name__ == "__main__":
    search("warm up")

    for q in [
        "Can students keep a refrigerator in their hostel room?",
        "What is the penalty for the third late-night curfew violation?",
        "What are the mess rules?",
    ]:
        show(answer_structured(q))
        print("\n" + "=" * 72)