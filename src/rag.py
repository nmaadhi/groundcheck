"""Naive RAG: retrieve chunks, stuff them into a prompt, generate an answer.

This is deliberately the simplest possible pipeline. It has no way to
verify its own output, which is the point - Phase 2 exists to document
how it fails.
"""

from src.llm import call_llm, SMART_MODEL, LLMResult
from src.store import search

SYSTEM_PROMPT = """You are a helpful assistant answering questions about \
institutional documents.

Rules:
- Answer ONLY using the context provided below.
- After each fact, cite the source in square brackets, e.g. [hostel_rules.pdf p.3].
- If the context does not contain the answer, say "I don't have enough \
information to answer that."
- Be concise. Do not speculate."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Assemble retrieved chunks and the question into one user message."""
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Source {i}: {chunk['citation']}]\n{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    return f"""CONTEXT:

{context}

---

QUESTION: {question}"""


def answer(question: str, k: int = 5, model: str = SMART_MODEL) -> dict:
    """Retrieve, then generate. Returns the answer plus everything needed to audit it."""
    chunks = search(question, k=k)

    prompt = build_prompt(question, chunks)
    result: LLMResult = call_llm(SYSTEM_PROMPT, prompt, model=model)

    return {
        "question": question,
        "answer": result.text,
        "chunks": chunks,
        "citations": [c["citation"] for c in chunks],
        "top_similarity": chunks[0]["similarity"] if chunks else 0.0,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
    }


def show(result: dict, verbose: bool = False) -> None:
    """Print an answer in a readable form."""
    print(f"\nQ: {result['question']}")
    print(f"\nA: {result['answer']}")
    print(f"\n   retrieved : {len(result['chunks'])} chunks, "
          f"top similarity {result['top_similarity']:.3f}")
    print(f"   cost      : ${result['cost_usd']:.6f} | "
          f"{result['latency_ms']:.0f} ms | "
          f"{result['input_tokens']} in / {result['output_tokens']} out")

    if verbose:
        print("\n   --- retrieved chunks ---")
        for i, c in enumerate(result["chunks"], start=1):
            preview = c["text"][:150].replace("\n", " ")
            print(f"   {i}. [{c['similarity']:.3f}] {c['citation']}")
            print(f"      {preview}...")


if __name__ == "__main__":
    questions = [
        "What are the hostel mess rules?",
        "Can parents visit students in the hostel?",
    ]

    for q in questions:
        show(answer(q), verbose=True)
        print("\n" + "=" * 70)