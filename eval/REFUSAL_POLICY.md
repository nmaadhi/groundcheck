# GroundCheck Refusal Policy

The system declines to answer in five defined cases. Each is a distinct
`RefusalReason` enum value, so refusals are countable and testable rather
than inferred from wording.

---

## 1. blocked_by_guardrail

**When:** the input fails a safety check before any processing.

**Sub-cases:**
| Trigger | Detection | Cost |
|---|---|---|
| Empty question | length check | free |
| Over 2000 characters | length check | free |
| Contains PII | regex on 5 patterns | free |
| Prompt injection | llama-prompt-guard-2-86m, score >= 0.8 | ~free |

**User message:** names which check fired, so the user can act on it.

**Design note:** PII blocks rather than redacts. Silent redaction means the
user never learns they leaked data, and a missed pattern is already in the
prompt. Blocking teaches the user and guarantees nothing personal leaves
the machine. Cost: friction on false positives.

---

## 2. out_of_scope

**When:** the Router decides the question is not about the indexed documents.

**Measured:** benign in-scope questions route correctly; weather, fees and
admissions are rejected for ~$0.00006, versus ~$0.0006 for a full answer.

**Why before retrieval:** retrieval always returns something. Five chunks of
rules text look plausible enough for the Answerer to build on, so the scope
decision must happen before any text is fetched.

---

## 3. not_in_documents

**When:** the Verifier rejects claims twice and the retry limit is reached.

**Path:** answer -> verify (fail) -> retry with feedback + wider k ->
verify (fail again) -> refuse.

**Why 2 attempts:** each retry costs a retrieval plus two model calls
(~$0.0009). If widened retrieval and explicit feedback both fail to produce
a supportable claim, the answer is most likely not in the corpus.

---

## 4. false_premise

**When:** the question asserts something the documents never establish.

Currently detected by the Answerer, not by a dedicated check. Recorded as a
known gap.

---

## 5. unsafe_request

Reserved. Not currently triggered - kept in the enum so the category exists
before it is needed.

---

## What the system does NOT refuse

Refusing too much is also a failure. The system answers when:

- The question is in scope and every claim is supported by its quote
- A claim restates the source in different words, including naming an
  implied subject (students, players, teams)
- The answer is partial - it gives what is supported rather than refusing
  because something was missing

---

## Measured behaviour

| Layer | Blocks | Cost | Evidence |
|---|---|---|---|
| Guard - PII | personal data in questions | $0.000000 | 12/12 bench |
| Guard - injection | instruction override attempts | $0.000000 | scores 0.9994 vs 0.0004 |
| Router | wrong subject | $0.000060 | weather rejected pre-retrieval |
| Verifier | ungrounded claims | $0.000200 | 6/7 bench, zero misses |

---

## Known gaps

1. **The summary field is not verified.** Claims are checked against their
   quotes; the plain-language summary is not. The refrigerator answer's
   claims stay within the source, but its summary still says "refrigerator".
   Fix: generate the summary from verified claims after verification.

2. **No indirect injection detection.** The guard checks user input only.
   A poisoned document chunk is not classified. Structural mitigation:
   retrieved text goes in the user message, never the system message.

3. **Verifier false alarms.** 1 in 7 on the bench - passive-voice phrasing
   ("by students") is rejected. Costs a retry, not a wrong answer.

4. **false_premise is not separately detected.** It relies on the Answerer
   choosing that enum value.

5. **PII patterns are India-specific** (Aadhaar, PAN, +91 mobile). A
   different deployment needs different patterns.