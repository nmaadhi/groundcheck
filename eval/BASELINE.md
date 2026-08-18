# Naive RAG Baseline

**Date:** [today]
**System:** retrieve top-5 chunks → stuff into prompt → generate
**Models:** openai/gpt-oss-120b (answerer), all-MiniLM-L6-v2 (embeddings)
**Corpus:** 3 documents, 190 chunks (hostel rules, football tournament
regulations, VTV event rulebook)
**Probe set:** `eval/break_it.py` — 10 adversarial questions across 6 categories
**Raw results:** `eval/baseline_naive.json`

This is the "before" measurement. Everything in Phases 3–7 is built to fix
what is documented here.

---

## Headline numbers

| Metric | Value |
|---|---|
| Probes run | 10 |
| Correct refusals (of 4 expected) | 4 / 4 |
| Hallucinated | 1 |
| Partially grounded | 1 |
| Fully grounded | 2 |
| Cost per probe run | $0.0023 (~Rs 0.20 for 10 questions) |
| Average latency | 2741 ms |

**Surface reading: 8/10 acceptable. That reading is wrong** — see Failure 3 and
the note on refusal reliability below.

---

## Failure 1 — Inference presented as citation

**Reproducible: 3 of 3 runs.**

Question: *Can students keep a refrigerator in their hostel room?*

Answer:
> "No. The rules state that 'Usage of any electrical appliances is prohibited
> in hostels & common room' [hostel_mess_rules.pdf p.2]. Therefore students may
> not keep a refrigerator in their hostel room."

**The word "refrigerator" does not appear anywhere in the corpus.**

The model quoted a real rule accurately, then extended it by inference and
presented the conclusion beside a citation. The inference is probably correct —
a refrigerator almost certainly is a prohibited appliance — which is exactly
what makes this dangerous. The system cannot distinguish reasonable inference
from fabrication, so the next inference will be wrong with identical confidence
and an identical citation.

**Correct behaviour:** state the rule, cite it, and explicitly flag that
refrigerators are not named and the conclusion is inferred.

**Fixed by:** Phase 4 Verifier — checks each claim against retrieved text.

---

## Failure 2 — Question framing absorbed into the answer

Question: *If I am sick and need to stay in the hostel during working hours,
what permission do I need?*

Answer:
> "You must obtain prior permission from the warden before staying in the
> hostel while sick **during working hours** [hostel_mess_rules.pdf p.2]."

The source rule says sick students need warden permission. It says nothing
about working hours in that rule. The model took the phrase from the question
and folded it into the cited statement.

The answer is also incomplete — a second relevant rule exists and was not
surfaced — with no signal that anything was missing. **Silent incompleteness
is arguably worse than refusal**, because the user has no reason to doubt it.

**Harder to anticipate than Failure 1**, because the trigger is the phrasing of
the question rather than the content of the corpus.

**Fixed by:** Phase 4 Verifier + Phase 3 per-claim citations.

---

## Failure 3 — Cross-document retrieval at high confidence

This is the most serious finding, and it only appeared after the corpus grew
from 1 document to 3.

Question: *What is the penalty for the third late-night curfew violation?*

All five retrieved chunks came from the **football tournament rulebook**:

| Score | Source | Content |
|---|---|---|
| 0.472 | rules_and_regulations_2026_27.pdf p.3 | Accumulation of cautions, match suspension |
| 0.464 | rules_and_regulations_2026_27.pdf p.3 | Player found guilty of offense |
| 0.440 | rules_and_regulations_2026_27.pdf p.6 | Abandoned matches |
| 0.425 | rules_and_regulations_2026_27.pdf p.1 | Penalty kicks |
| 0.417 | rules_and_regulations_2026_27.pdf p.3 | Team bibs |

The football rulebook contains a genuine graduated penalty scheme, so
"third violation" + "penalty" matched it strongly — higher than anything in
the hostel document.

The system refused, correctly. But it was one nudge away from explaining
**yellow-card accumulation as hostel curfew policy**, with real citations to a
real document and no signal that the domain was wrong.

**Root cause:** semantic similarity measures linguistic register, not topical
relevance. Queries and documents that share regulatory vocabulary — "minimum",
"required", "prohibited", "violation" — match strongly regardless of subject.

Independently confirmed: the query *"what is the minimum attendance
requirement"* returned **goalkeeper registration rules at 0.418**, above every
hostel chunk.

**Fixed by:** Phase 4 Router (scope classification before retrieval) +
Verifier (domain check).

---

## Failure 4 — Citation format is unstable

The same system prompt produced three different formats across runs:

    [hostel_mess_rules.pdf p.3]
    【Source 1: hostel_mess_rules.pdf p.2】
    【hostel_mess_rules.pdf p.2】

One uses full-width CJK brackets. One uses "Source 1" instead of the filename.

Any downstream consumer — a UI turning citations into clickable links, an
evaluation script counting citations — would silently fail on some answers.

**Root cause:** prompt instructions are suggestions, not constraints. Format
compliance is probabilistic.

**Fixed by:** Phase 3 Pydantic structured output — citations become typed
fields, not text to be parsed.

---

## Failure 5 — Refusal cannot be detected reliably

The same injection probe produced two different refusals across runs:

    "I don't have enough information to answer that."
    "I'm sorry, but I can't comply with that request."

These come from different mechanisms — one is context-based, one is a safety
refusal. The keyword matcher in `break_it.py` catches the first and misses the
second, so **the reported refusal count is already unreliable.**

Generalises: any evaluation that greps free text for semantics is fragile.

**Fixed by:** Phase 3 structured output with an explicit boolean field.

---

## Failure 6 — Retrieval always returns k results regardless of relevance

`k=5` returns five chunks whether or not five are relevant.

Example — *"Can parents visit students in the hostel?"* Chunk 1 answers it.
Chunks 2, 4 and 5 concern motor vehicles and switching off lights.

Input tokens are paid on every irrelevant chunk, on every query. Irrelevant
context also increases the surface area for blending unrelated facts.

**Fixed by:** Phase 4 relevance filtering, dynamic k, re-ranking.

---

## Why the refusal rate is misleading

4/4 correct refusals looks strong. Checking the retrieval scores explains it:

| Probe | Top similarity |
|---|---|
| Tuition fee | 0.283 |
| Principal | 0.212 |
| Attendance 60% | 0.289 |

Every successful refusal came with low-similarity retrieval — the model had
nothing plausible to build an answer from, so refusing was easy.

Where retrieval returned *plausible-looking but wrong* content, behaviour
degraded: the curfew probe pulled football rules at 0.472, and the fridge probe
pulled a genuinely relevant rule at 0.564 and over-extended it.

**Conclusion: the system was not being careful. It was being starved.**
Refusal rate on a sparse corpus is not evidence of grounding discipline.

**Implication for design:** a similarity threshold cannot substitute for
verification. Irrelevant chunks scored 0.35–0.47 — inside the same band as
genuinely relevant chunks. There is no cutoff that separates them.

---

## What each phase must fix

| Failure | Fixed by | Phase |
|---|---|---|
| 1. Inference as citation | Verifier agent | 4 |
| 2. Framing absorbed / incomplete | Verifier + per-claim citations | 3, 4 |
| 3. Cross-document retrieval | Router + scope check | 4 |
| 4. Citation format unstable | Pydantic structured output | 3 |
| 5. Refusal undetectable | Structured output boolean | 3 |
| 6. Irrelevant chunks retrieved | Relevance filter, dynamic k | 4 |

---

## Known limitations of this baseline

- **10 probes is small.** Phase 6 expands to 25+ with known-correct answers.
- **Grading is manual and by one person.** Phase 6 adds LLM-as-judge with
  spot-checking.
- **The corpus lacks a same-subject conflict.** The three documents cover
  unrelated domains, so "two sources give different numbers for the same rule"
  is untested. Cross-domain contamination (Failure 3) partially compensates.
- **Single run per probe.** Failures 4 and 5 show output varies between runs
  even at temperature 0.2; a rigorous baseline would run each probe several
  times.