"""Central LLM access layer. Every agent calls through here."""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

_api_key = os.getenv("GROQ_API_KEY")
if not _api_key:
    raise RuntimeError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=_api_key)

# Model IDs live in ONE place. A deprecation becomes a one-line fix.
# Verified against client.models.list() - providers retire models without notice.
FAST_MODEL = "openai/gpt-oss-20b"      # Router, Verifier
SMART_MODEL = "openai/gpt-oss-120b"    # Answerer

# USD per 1 million tokens (Groq pricing)
PRICING = {
    "openai/gpt-oss-20b":  {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15,  "output": 0.60},
}

USD_TO_INR = 88.0


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float

    def summary(self) -> str:
        return (
            f"[{self.model}] {self.input_tokens} in / {self.output_tokens} out | "
            f"${self.cost_usd:.6f} (Rs {self.cost_usd * USD_TO_INR:.4f}) | "
            f"{self.latency_ms:.0f} ms"
        )


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICING.get(model)
    if price is None:
        print(f"  WARNING: no pricing entry for '{model}' - cost reported as 0")
        return 0.0
    return (input_tokens / 1_000_000) * price["input"] + \
           (output_tokens / 1_000_000) * price["output"]


def available_models() -> list[str]:
    """Ask the API what this account can actually use. Docs go stale; this does not."""
    return sorted(m.id for m in client.models.list().data)


def call_llm(system_prompt: str,
             user_prompt: str,
             model: str = FAST_MODEL,
             temperature: float = 0.2) -> LLMResult:
    """Send one prompt, return the reply plus its cost and latency."""
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )

    latency_ms = (time.perf_counter() - start) * 1000
    usage = response.usage

    return LLMResult(
        text=response.choices[0].message.content,
        model=model,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost_usd=estimate_cost(model, usage.prompt_tokens, usage.completion_tokens),
        latency_ms=latency_ms,
    )


if __name__ == "__main__":
    print("Models available to this account:")
    for model_id in available_models():
        marker = ""
        if model_id == FAST_MODEL:
            marker = "  <- FAST_MODEL"
        elif model_id == SMART_MODEL:
            marker = "  <- SMART_MODEL"
        print(f"  {model_id}{marker}")

    # Fail loudly if a configured model has been retired.
    live = set(available_models())
    for label, model_id in [("FAST_MODEL", FAST_MODEL), ("SMART_MODEL", SMART_MODEL)]:
        if model_id not in live:
            print(f"\nERROR: {label} '{model_id}' is no longer available.")

    system = "You are a precise technical assistant. Answer in exactly two sentences."
    question = "What is retrieval augmented generation?"

    # Warm-up call: absorbs DNS, TCP and TLS setup so timings below are honest.
    call_llm("You are terse.", "Say OK.", model=FAST_MODEL)

    print()
    for model in (FAST_MODEL, SMART_MODEL):
        result = call_llm(system, question, model=model)
        print("=" * 70)
        print(result.summary())
        print(result.text)