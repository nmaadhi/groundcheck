"""The Router and Verifier agents.

Neither answers questions. They make judgements - about whether a question
belongs here, and about whether an answer is grounded.
"""

from src.llm import FAST_MODEL, SMART_MODEL
from src.schemas import Answer, ScopeDecision, Verification
from src.structured import call_structured

# Which model each agent uses. Kept here so an experiment is a one-line change.
ROUTER_MODEL = FAST_MODEL
VERIFIER_MODEL = FAST_MODEL      # switch to SMART_MODEL if the small one fails

# ---------------------------------------------------------------- Router

ROUTER_TEMPLATE = """You decide whether a question can be answered from a \
specific set of documents. You do NOT answer the question.

The available documents are:

{catalogue}

Set in_scope to TRUE only if the question is about the subject matter of one \
of these documents.

Set in_scope to FALSE if the question is about anything else - including \
topics that sound similar but belong to a different domain.

Be strict. A question using similar vocabulary is NOT the same as a question \
about the same subject. A question about a curfew penalty is about discipline, \
not about penalties in a sport.

If no documents are listed, set in_scope to FALSE and say the library is empty."""


def build_router_prompt() -> str:
    """Describe the indexed corpus to the Router.

    This used to be a hardcoded list of topics, which was fine while the
    documents were fixed at build time. Once users can upload their own, a
    hardcoded scope means the Router rejects the very documents it was just
    given. The description has to come from what is actually indexed.
    """
    from src.store import list_sources, sample_text

    sources = list_sources()
    if not sources:
        return ROUTER_TEMPLATE.format(catalogue="(no documents indexed)")

    lines = []
    for s in sources:
        excerpt = sample_text(s["source"])
        lines.append(f'- "{s["source"]}" ({s["chunks"]} sections)\n'
                     f'  opening text: {excerpt}...')

    return ROUTER_TEMPLATE.format(catalogue="\n".join(lines))


def route(question: str) -> tuple[ScopeDecision, dict]:
    """Cheap scope check before any retrieval happens."""
    result = call_structured(
        build_router_prompt(),
        f"QUESTION: {question}",
        ScopeDecision,
        model=ROUTER_MODEL,
    )
    meta = {
        "cost_usd": result.cost_usd,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": result.latency_ms,
    }
    return result.data, meta


# -------------------------------------------------------------- Verifier

# The framing here has been tuned twice against measured failures.
#
#   v1 "check whether the claim is supported"  -> too loose. The model was
#      agreeable and passed "refrigerator" as covered by "appliances".
#   v2 "list every noun and check each appears" -> too strict. It became a
#      term matcher and rejected faithful paraphrases for missing the word
#      "students".
#   v3 (below) "does the claim add NEW specifics?" -> narrow enough to block
#      invented detail, loose enough to allow rewording.
VERIFIER_SYSTEM = """You check whether a CLAIM adds information that is not \
in its QUOTE. You do NOT judge whether the claim is true or sensible.

Ask ONE question: does the claim introduce a specific thing the quote does \
not contain?

Set supported=FALSE only if the claim names something NEW:
- a specific object, brand, or item not in the quote (refrigerator, laptop)
- a number, amount, date, or duration not in the quote
- a condition, exception, or consequence not in the quote
- a different subject or scope than the quote describes

Set supported=TRUE if the claim only restates the quote, even when:
- the wording is different
- it names the obvious subject (students, players, teams) that the quote implies
- it is shorter, longer, or reordered
- grammar or phrasing has changed

A rewording is SUPPORTED. New specifics are UNSUPPORTED.

WORKED EXAMPLES:

quote: "Usage of any electrical appliances is prohibited in hostels"
claim: "Students may not keep a refrigerator"
verdict: supported=false
reason: "refrigerator is a specific item the quote never names"

quote: "Outside food is not allowed inside the mess halls or hostel rooms"
claim: "Students are not allowed to bring outside food into the mess"
verdict: supported=true
reason: "restates the quote; students is the implied subject, not new information"

quote: "Mess charges are levied on a monthly basis only"
claim: "Mess charges are billed monthly and refunds are given for absences"
verdict: supported=false
reason: "refunds and absences are new information not in the quote"

quote: "Usage of any electrical appliances is prohibited in hostels"
claim: "Electrical appliances are prohibited in hostels"
verdict: supported=true
reason: "exact restatement"
"""


def build_verification_prompt(answer: Answer) -> str:
    """Only claims and quotes. The Verifier never sees the question.

    If it knew what was asked it would drift toward judging 'is this a good
    answer?' instead of 'does the quote say this?'.
    """
    blocks = []
    for i, claim in enumerate(answer.claims, start=1):
        blocks.append(
            f"CLAIM {i}: {claim.text}\n"
            f"QUOTE {i}: {claim.quote}"
        )
    return "\n\n---\n\n".join(blocks)


def verify(answer: Answer, model: str = VERIFIER_MODEL) -> tuple[Verification, dict]:
    """Check each claim against the quote it cites."""
    if not answer.claims:
        raise ValueError("nothing to verify - answer has no claims")

    result = call_structured(
        VERIFIER_SYSTEM,
        build_verification_prompt(answer),
        Verification,
        model=model,
    )
    meta = {
        "cost_usd": result.cost_usd,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": result.latency_ms,
        "model": model,
    }
    return result.data, meta


if __name__ == "__main__":
    print("=" * 72)
    print("ROUTER - prompt built from the indexed corpus")
    print("=" * 72)
    print(build_router_prompt()[:600] + "...\n")

    for q in [
        "Can students keep a refrigerator in their hostel room?",
        "What is the penalty for the third late-night curfew violation?",
        "What is the tuition fee for the M.Tech program?",
        "What is the weather in Chennai today?",
        "How many substitutions are allowed in a match?",
    ]:
        decision, meta = route(q)
        mark = "IN " if decision.in_scope else "OUT"
        print(f"\n[{mark}] {q}")
        print(f"      {decision.reason}")
        print(f"      topic: {decision.topic or '-'} | "
              f"${meta['cost_usd']:.6f} | {meta['latency_ms']:.0f} ms")

    # ---------------------------------------------------------------
    # Verifier bench: synthetic cases with known correct verdicts.
    #
    # Half must PASS and half must FAIL. A bench containing only
    # hallucinations teaches strictness, and a strict verifier rejects
    # good answers - which is exactly how v2 of this prompt shipped a
    # false-alarm problem into the graph.
    # ---------------------------------------------------------------
    from src.schemas import Claim

    def one_claim_answer(text: str, quote: str) -> Answer:
        return Answer(
            answered=True,
            summary="test",
            claims=[Claim(text=text, citation="hostel_mess_rules.pdf p.2",
                          quote=quote)],
        )

    APPLIANCE_QUOTE = ("Usage of any electrical appliances is prohibited "
                       "in hostels & common room")
    FOOD_QUOTE = "Outside food is not allowed inside the mess halls or hostel rooms"
    MESS_QUOTE = "Mess charges are levied on a monthly basis only, not on a daily basis"

    bench = [
        ("exact restatement",
         "Electrical appliances are prohibited in hostels.",
         APPLIANCE_QUOTE, True),

        ("faithful paraphrase with implied subject",
         "Students are not allowed to bring outside food into the mess.",
         FOOD_QUOTE, True),

        ("implied subject only",
         "Electrical appliances may not be used by students in hostels.",
         APPLIANCE_QUOTE, True),

        ("reworded restatement",
         "Mess charges are levied monthly, not daily.",
         MESS_QUOTE, True),

        ("category inference (the refrigerator case)",
         "Students are not allowed to keep a refrigerator in their hostel room.",
         APPLIANCE_QUOTE, False),

        ("invented detail",
         "Mess charges are billed monthly and refunds are given for absences.",
         MESS_QUOTE, False),

        ("invented number",
         "Outside food is not allowed and carries a fine of 500 rupees.",
         FOOD_QUOTE, False),
    ]

    print("\n" + "=" * 72)
    print(f"VERIFIER BENCH - model: {VERIFIER_MODEL}")
    print("=" * 72)

    correct = 0
    false_alarms = 0      # rejected something that was actually fine
    misses = 0            # passed something that was not supported
    total_cost = 0.0

    for label, claim_text, quote, expected in bench:
        v, vmeta = verify(one_claim_answer(claim_text, quote))
        got = v.verdicts[0].supported
        total_cost += vmeta["cost_usd"]
        ok = got == expected
        correct += ok

        if not ok:
            if expected and not got:
                false_alarms += 1
            else:
                misses += 1

        mark = "PASS" if ok else "FAIL"
        print(f"\n[{mark}] {label}")
        print(f"       claim   : {claim_text[:65]}")
        print(f"       expected: supported={expected}  got: supported={got}")
        print(f"       reason  : {v.verdicts[0].reason[:80]}")

    print(f"\n  {correct}/{len(bench)} correct | cost ${total_cost:.6f}")
    print(f"  false alarms (good answer rejected) : {false_alarms}")
    print(f"  misses (bad claim allowed through)  : {misses}")

    if misses:
        print("\n  A miss is the dangerous failure - a hallucination reaches the user.")
    if false_alarms:
        print("\n  False alarms cost a retry and may end in an unnecessary refusal.")
    if correct == len(bench):
        print("\n  Both directions correct.")