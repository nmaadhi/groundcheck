"""Get validated Pydantic objects out of the LLM, with retry on failure."""

import json
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.llm import client, SMART_MODEL, estimate_cost, LLMResult

T = TypeVar("T", bound=BaseModel)

MAX_ATTEMPTS = 3


class StructuredResult:
    """A validated object plus what it cost to get it."""

    def __init__(self, data, attempts, input_tokens, output_tokens,
                 cost_usd, latency_ms, errors):
        self.data = data
        self.attempts = attempts
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.errors = errors          # validation errors seen along the way

    def summary(self) -> str:
        retry_note = f" ({self.attempts} attempts)" if self.attempts > 1 else ""
        return (f"{self.input_tokens} in / {self.output_tokens} out | "
                f"${self.cost_usd:.6f} | {self.latency_ms:.0f} ms{retry_note}")


def _schema_instruction(model_class: type[T]) -> str:
    """Turn a Pydantic class into instructions the model can follow."""
    schema = json.dumps(model_class.model_json_schema(), indent=2)
    return (
        "Return ONLY a JSON object matching this schema. "
        "No markdown, no explanation, no code fences.\n\n"
        f"SCHEMA:\n{schema}"
    )


def call_structured(system_prompt: str,
                    user_prompt: str,
                    model_class: type[T],
                    model: str = SMART_MODEL,
                    temperature: float = 0.1,
                    max_attempts: int = MAX_ATTEMPTS) -> StructuredResult:
    """Call the LLM and return a validated instance of model_class.

    Retries with the validation error fed back when the response does not
    fit the schema.
    """
    start = time.perf_counter()

    full_system = f"{system_prompt}\n\n{_schema_instruction(model_class)}"

    messages = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_prompt},
    ]

    total_in = total_out = 0
    total_cost = 0.0
    errors: list[str] = []

    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )

        usage = response.usage
        total_in += usage.prompt_tokens
        total_out += usage.completion_tokens
        total_cost += estimate_cost(model, usage.prompt_tokens,
                                    usage.completion_tokens)

        raw = response.choices[0].message.content

        try:
            data = model_class.model_validate_json(raw)
            return StructuredResult(
                data=data,
                attempts=attempt,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                latency_ms=(time.perf_counter() - start) * 1000,
                errors=errors,
            )

        except ValidationError as e:
            errors.append(str(e))
            if attempt == max_attempts:
                raise RuntimeError(
                    f"Failed to get valid {model_class.__name__} after "
                    f"{max_attempts} attempts. Last error:\n{e}\n"
                    f"Last raw output:\n{raw[:500]}"
                ) from e

            # Feed the error back so the model can correct itself.
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"That response was invalid. Errors:\n{e}\n\n"
                    "Return corrected JSON matching the schema exactly."
                ),
            })


if __name__ == "__main__":
    from src.schemas import Answer

    system = (
        "You answer questions using only the CONTEXT provided. "
        "Every claim must have a citation and an exact quote from the context. "
        "If the context does not support an answer, set answered to false."
    )

    context = """[Source 1: hostel_mess_rules.pdf p.2]
25. Use of Motorized vehicles is not permitted for the hostellers.
26. Usage of any electrical appliances is prohibited in hostels & common room."""

    print("=" * 70)
    print("TEST 1 - answerable")
    print("=" * 70)
    r = call_structured(
        system,
        f"CONTEXT:\n{context}\n\nQUESTION: Can hostellers use motorbikes?",
        Answer,
    )
    print(r.data.render())
    print(f"\nanswered   : {r.data.answered}")
    print(f"claims     : {len(r.data.claims)}")
    print(r.summary())

    print("\n" + "=" * 70)
    print("TEST 2 - unanswerable (should refuse)")
    print("=" * 70)
    r2 = call_structured(
        system,
        f"CONTEXT:\n{context}\n\nQUESTION: What is the tuition fee?",
        Answer,
    )
    print(r2.data.render())
    print(f"\nanswered   : {r2.data.answered}")
    print(f"reason     : {r2.data.refusal_reason}")
    print(r2.summary())

    print("\n" + "=" * 70)
    print("TEST 3 - the refrigerator case")
    print("=" * 70)
    r3 = call_structured(
        system,
        f"CONTEXT:\n{context}\n\nQUESTION: Can students keep a refrigerator?",
        Answer,
    )
    print(r3.data.render())
    print("\nclaims with their quotes:")
    for c in r3.data.claims:
        print(f"  claim: {c.text}")
        print(f"  quote: {c.quote}")
        print(f"  in context? {c.quote.lower() in context.lower()}")
        print()
    print(r3.summary())