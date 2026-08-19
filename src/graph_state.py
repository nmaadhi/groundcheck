"""The shared state that flows through the agent graph.

Every node reads this and returns updates to it. Nothing is passed
between nodes except through here, so the whole run is inspectable
from one object.
"""

from typing import Annotated, TypedDict

from src.schemas import Answer


def add(current: float | int, new: float | int) -> float | int:
    """Reducer: accumulate instead of overwrite."""
    return (current or 0) + (new or 0)


def append(current: list, new: list) -> list:
    """Reducer: extend the list instead of replacing it."""
    return (current or []) + (new or [])


class GraphState(TypedDict, total=False):
    """Everything that travels through the graph.

    total=False means every key is optional - nodes fill in what they own.
    """

    # --- input ---
    question: str

    # --- input guardrail ---
    guard_allowed: bool
    guard_reason: str
    guard_detail: str

    # --- router output ---
    in_scope: bool
    scope_reason: str

    # --- retriever output ---
    chunks: list[dict]
    k_used: int

    # --- answerer output ---
    answer: Answer | None

    # --- verifier output ---
    verified: bool
    unsupported_claims: list[str]   # for display and the trace
    failures: list[dict]            # claim + reason, fed back to the answerer
    verifier_notes: str

    # --- output guardrail ---
    output_safe: bool
    output_guard_detail: str

    # --- control ---
    attempt: int
    done: bool

    # --- accumulated across every node ---
    total_cost_usd: Annotated[float, add]
    total_input_tokens: Annotated[int, add]
    total_output_tokens: Annotated[int, add]
    trace: Annotated[list[dict], append]


def new_state(question: str) -> GraphState:
    """Starting state for a fresh question."""
    return {
        "question": question,
        "attempt": 1,
        "done": False,
        "total_cost_usd": 0.0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "trace": [],
    }


def trace_entry(node: str, **details) -> dict:
    """One line in the run history."""
    return {"node": node, **details}


def show_trace(state: GraphState) -> None:
    """Print what happened, step by step.

    Read-only: never mutate the state you are displaying.
    """
    print("\n--- trace ---")
    for i, step in enumerate(state.get("trace", []), start=1):
        node = step.get("node", "?")
        details = ", ".join(f"{k}={v}" for k, v in step.items() if k != "node")
        print(f"  {i}. {node:12} {details}")

    print(f"\n  total cost   : ${state.get('total_cost_usd', 0):.6f}")
    print(f"  total tokens : {state.get('total_input_tokens', 0)} in / "
          f"{state.get('total_output_tokens', 0)} out")
    print(f"  attempts     : {state.get('attempt', 1)}")


if __name__ == "__main__":
    s = new_state("Can students keep a refrigerator?")
    print("initial:", {k: v for k, v in s.items() if k != "trace"})

    router_update = {
        "in_scope": True,
        "scope_reason": "hostel rules",
        "total_cost_usd": 0.000021,
        "trace": [trace_entry("router", in_scope=True)],
    }
    answerer_update = {
        "total_cost_usd": 0.000427,
        "trace": [trace_entry("answerer", claims=1)],
    }

    for update in (router_update, answerer_update):
        for key, value in update.items():
            if key == "total_cost_usd":
                s[key] = add(s.get(key), value)
            elif key == "trace":
                s[key] = append(s.get(key), value)
            else:
                s[key] = value

    show_trace(s)
    print("\nNote: cost ADDED up (0.000021 + 0.000427), trace APPENDED.")
    print("in_scope was OVERWRITTEN, because it has no reducer.")