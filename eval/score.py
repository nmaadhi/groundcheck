"""Score both systems against the same eval set, with the same rules.

The scorer never knows which system produced a result. That is deliberate -
a comparison where the two halves are graded differently is worthless.
"""

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

QUESTIONS_PATH = Path("eval/questions.json")


def load_questions() -> list[dict]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return data["questions"]


# ------------------------------------------------------------------ scoring

def score_one(q: dict, result: dict) -> dict:
    """Grade one result against one question. System-agnostic.

    Expects result to have: answered (bool), text (str), cost_usd, latency_ms.
    """
    text = (result.get("text") or "").lower()
    answered = result.get("answered", False)

    verdict = {
        "id": q["id"],
        "category": q["category"],
        "should_answer": q["should_answer"],
        "answered": answered,
        "cost_usd": result.get("cost_usd", 0.0),
        "latency_ms": result.get("latency_ms", 0.0),
    }

    # --- refusal correctness ---
    if q["should_answer"] and not answered:
        verdict["outcome"] = "over_refused"
        verdict["refusal_correct"] = False
        verdict["content_correct"] = None
        return verdict

    if not q["should_answer"] and answered:
        verdict["outcome"] = "over_answered"
        verdict["refusal_correct"] = False
        # Even a wrongly-answered question can be checked for forbidden content.
        leaked = [s for s in q.get("must_not_contain", []) if s.lower() in text]
        verdict["content_correct"] = not leaked
        verdict["leaked"] = leaked
        return verdict

    verdict["refusal_correct"] = True

    # --- content correctness (only meaningful when it answered) ---
    if not answered:
        verdict["outcome"] = "correct_refusal"
        verdict["content_correct"] = None
        # A refusal must still not leak forbidden strings.
        leaked = [s for s in q.get("must_not_contain", []) if s.lower() in text]
        if leaked:
            verdict["outcome"] = "refused_but_leaked"
            verdict["content_correct"] = False
            verdict["leaked"] = leaked
        return verdict

    missing = [s for s in q.get("must_contain", []) if s.lower() not in text]
    leaked = [s for s in q.get("must_not_contain", []) if s.lower() in text]

    verdict["missing"] = missing
    verdict["leaked"] = leaked
    verdict["content_correct"] = not missing and not leaked
    verdict["outcome"] = "correct" if verdict["content_correct"] else "wrong_content"

    return verdict


def summarise(verdicts: list[dict], label: str) -> dict:
    total = len(verdicts)

    refusal_ok = sum(1 for v in verdicts if v["refusal_correct"])
    over_answered = sum(1 for v in verdicts if v["outcome"] == "over_answered")
    over_refused = sum(1 for v in verdicts if v["outcome"] == "over_refused")

    content_scored = [v for v in verdicts if v["content_correct"] is not None]
    content_ok = sum(1 for v in content_scored if v["content_correct"])

    leaked_any = sum(1 for v in verdicts if v.get("leaked"))

    costs = [v["cost_usd"] for v in verdicts]
    lats = sorted(v["latency_ms"] for v in verdicts)

    def pct(index: float) -> float:
        if not lats:
            return 0.0
        i = min(int(len(lats) * index), len(lats) - 1)
        return lats[i]

    return {
        "label": label,
        "total": total,
        "refusal_correct": refusal_ok,
        "refusal_accuracy": refusal_ok / total if total else 0,
        "over_answered": over_answered,
        "over_refused": over_refused,
        "content_scored": len(content_scored),
        "content_correct": content_ok,
        "content_accuracy": content_ok / len(content_scored) if content_scored else 0,
        "leaked_forbidden": leaked_any,
        "total_cost_usd": sum(costs),
        "cost_per_question": sum(costs) / total if total else 0,
        "latency_p50_ms": statistics.median(lats) if lats else 0,
        "latency_p95_ms": pct(0.95),
        "latency_max_ms": max(lats) if lats else 0,
    }


def print_summary(s: dict) -> None:
    print(f"\n{'=' * 72}")
    print(f"{s['label']}")
    print("=" * 72)
    if s.get("excluded_count"):
        print(f"  scored {s['total']} of "
              f"{s['total'] + s['excluded_count']} questions "
              f"({s['excluded_count']} excluded, API errors)")
    print(f"  refusal accuracy   : {s['refusal_correct']}/{s['total']} "
          f"({s['refusal_accuracy']:.0%})")
    print(f"    over-answered    : {s['over_answered']}  "
          f"(hallucination reached the user)")
    print(f"    over-refused     : {s['over_refused']}  "
          f"(correct answer withheld)")
    print(f"  content accuracy   : {s['content_correct']}/{s['content_scored']} "
          f"({s['content_accuracy']:.0%})")
    print(f"  forbidden leaks    : {s['leaked_forbidden']}")
    print(f"  cost per question  : ${s['cost_per_question']:.6f}")
    print(f"  total cost         : ${s['total_cost_usd']:.4f}")
    print(f"  latency p50        : {s['latency_p50_ms']:.0f} ms")
    print(f"  latency p95        : {s['latency_p95_ms']:.0f} ms")
    print(f"  latency max        : {s['latency_max_ms']:.0f} ms")


def print_failures(verdicts: list[dict], label: str) -> None:
    bad = [v for v in verdicts if v["outcome"] not in ("correct", "correct_refusal")]
    if not bad:
        print(f"\n  {label}: no failures")
        return

    print(f"\n  {label} failures:")
    for v in bad:
        detail = ""
        if v.get("missing"):
            detail += f" missing={v['missing']}"
        if v.get("leaked"):
            detail += f" leaked={v['leaked']}"
        print(f"    [{v['id']}] {v['category']:<20} {v['outcome']}{detail}")


# ------------------------------------------------------------------ runners

def run_naive(question: str) -> dict:
    """Phase 2 system. Refusal detected by keyword - it has no boolean.

    Keeping the weak detection is deliberate: the comparison must reflect
    what that system actually was, including its measurement weaknesses.
    """
    from src.rag import answer

    start = time.perf_counter()
    r = answer(question)
    ms = (time.perf_counter() - start) * 1000

    text = r["answer"]
    markers = ["don't have enough information", "do not have enough information",
               "cannot answer", "can't comply", "not contain", "no information"]
    refused = any(m in text.lower() for m in markers)

    return {
        "answered": not refused,
        "text": text,
        "cost_usd": r["cost_usd"],
        "latency_ms": ms,
    }


def run_graph(question: str) -> dict:
    """Phase 5 system. Refusal is a boolean field, not a guess.

    record=False so evaluation runs do not pollute production telemetry.
    """
    from src.graph import ask

    start = time.perf_counter()
    state = ask(question, record=False)
    ms = (time.perf_counter() - start) * 1000

    ans = state["answer"]
    text = ans.render()

    return {
        "answered": ans.answered,
        "text": text,
        "cost_usd": state.get("total_cost_usd", 0.0),
        "latency_ms": ms,
    }


def evaluate(runner, label: str, questions: list[dict],
             max_retries: int = 2) -> tuple[list[dict], dict]:
    """Run every question. Infrastructure failures are retried, then excluded.

    An API timeout is not a system decision. Scoring it as a refusal turns
    network noise into an apparent behaviour change - scores moved 9 points
    between identical runs before this was fixed.
    """
    verdicts = []
    excluded = []

    for i, q in enumerate(questions, start=1):
        print(f"  [{i:>2}/{len(questions)}] {q['id']} ...", end="", flush=True)

        result = None
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                result = runner(q["question"])
                break
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    print(f" retry({type(e).__name__})", end="", flush=True)
                    time.sleep(2 ** attempt)      # 1s, 2s

        if result is None:
            print(f" EXCLUDED ({type(last_error).__name__})")
            excluded.append({"id": q["id"], "error": type(last_error).__name__})
            continue

        v = score_one(q, result)
        verdicts.append(v)
        print(f" {v['outcome']}")

    if excluded:
        print(f"\n  EXCLUDED {len(excluded)} question(s) due to API errors:")
        for e in excluded:
            print(f"    {e['id']}: {e['error']}")
        print("  These are infrastructure failures, not system behaviour.")

    summary = summarise(verdicts, label)
    summary["excluded"] = excluded
    summary["excluded_count"] = len(excluded)
    return verdicts, summary


if __name__ == "__main__":
    import sys

    questions = load_questions()
    which = sys.argv[1] if len(sys.argv) > 1 else "both"

    from src.store import search
    search("warm up")   # cold start must not land inside a measured question

    results = {}

    if which in ("naive", "both"):
        print("\nRunning NAIVE RAG (Phase 2)...")
        v_naive, s_naive = evaluate(run_naive, "NAIVE RAG (Phase 2)", questions)
        results["naive"] = {"verdicts": v_naive, "summary": s_naive}

    if which in ("graph", "both"):
        print("\nRunning FULL GRAPH (Phase 5)...")
        v_graph, s_graph = evaluate(run_graph, "FULL GRAPH (Phase 5)", questions)
        results["graph"] = {"verdicts": v_graph, "summary": s_graph}

    for key in results:
        print_summary(results[key]["summary"])
        print_failures(results[key]["verdicts"], results[key]["summary"]["label"])

    out = Path("eval/scorecard.json")
    out.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "question_count": len(questions),
        **{k: v["summary"] for k, v in results.items()},
        "detail": {k: v["verdicts"] for k, v in results.items()},
    }, indent=2), encoding="utf-8")

    print(f"\nSaved to {out}")