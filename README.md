# GroundCheck

[![CI](https://github.com/nmaadhi/groundcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/nmaadhi/groundcheck/actions/workflows/ci.yml)

Document Q&A that checks its own answers before returning them. When a claim
isn't supported by the source it cites, a separate agent catches it and the
system either corrects itself or declines to answer.

**Live demo → [groundcheck-75od.onrender.com](https://groundcheck-75od.onrender.com)**

> Hosted on Render's free tier. The first request after ~15 minutes idle takes
> about 30 seconds while the container wakes; after that it's normal speed.
> Uploaded documents don't survive a restart — the bundled corpus does,
> because it's in the repository.

![Answering a question](docs/answer.png)

---

## The problem

On my very first API call, before writing any of this, I asked a model what
RAG was. It replied that RAG is "a type of AI model."

That's wrong — RAG is an architecture, not a model. The answer was fluent,
confident, correctly formatted, and nothing flagged it. On a topic with
millions of pages of training data.

**That is the whole problem.** A language model has no mechanism to know when
it's wrong, because generating a true statement and a false one are the same
operation. Confidence in the output tells you nothing about correctness.

So the fix can't be a better prompt. It has to be architectural.

---

## The case this project is built around

My documents say:

> Usage of any electrical appliances is prohibited in hostels & common room

Ask *"can students keep a refrigerator in their room?"* and a normal RAG
system answers:

> Students may not keep a refrigerator in their hostel room.

The word "refrigerator" appears **nowhere** in the corpus. The model inferred
it — reasonably, and probably correctly — then stated the inference as though
the document said it, with a citation attached.

This is the dangerous kind of hallucination: it's usually right, so users
learn to trust the pattern, and eventually the inference is wrong with
identical confidence and an identical citation.

**Tracking that one question across the build:**

| Stage | Output |
|---|---|
| Naive RAG | "students may not keep a refrigerator" — asserted flatly |
| Structured output | Same claim, now with a verified quote attached |
| Told the model to flag its own inferences | It added a justification — *more* authoritative, same unsupported claim |
| Verifier added | Caught, refused to answer |
| Verifier + feedback retry | **Caught, corrected, answered accurately** |

The final answer:

> The rules prohibit all electrical appliances in hostels, but they do not
> specifically mention refrigerators.

**Three attempts to fix this inside the model failed. A separate verifying
agent caught it on the first try.** That is the argument for the whole
architecture, in one example.

Try it yourself — it's the "Corrects itself on retry" example on the demo.

---

## Does it work

22 hand-verified questions — 11 answerable, 11 that should be declined.
Deliberately balanced, so refusing everything scores 50% and answering
everything scores 50%. Both systems scored by identical code in the same run.

| | Naive RAG | This system |
|---|---|---|
| **Hallucinations reaching the user** | **2** | **0** |
| Refusal accuracy | 91% | 95% |
| Content accuracy | 77% | 91% |
| Answers wrongly withheld | 0 | 1 |
| Cost per question | $0.000242 | $0.000514 |
| Latency p50 | 3,245 ms | 3,312 ms |
| Latency p95 | 13,093 ms | 16,743 ms |

**The trade:** zero hallucinations and +14 points of content accuracy, for
2.1× the cost. Median latency is essentially unchanged, because most questions
don't retry — only the tail is slower.

Reproduce it:

    python -m eval.score

Full method and caveats: [`eval/SCORECARD.md`](eval/SCORECARD.md).
The failures it was built to fix: [`eval/BASELINE.md`](eval/BASELINE.md).

---

## How it works

    guard → router → retriever → answerer → verifier → release
                          ↑                     │
                          └──── retry ──────────┘

Each stage is cheaper than the one after it, so expensive work only sees what
the cheap checks couldn't reject:

| Stage | Rejects | Cost |
|---|---|---|
| **Guard** | Prompt injection, PII, oversized input | $0.000000 |
| **Router** | Questions the documents don't cover | $0.000058 |
| **Retriever** | — | negligible |
| **Answerer** | — | $0.000458 |
| **Verifier** | Claims not supported by their quote | $0.000200 |
| **Release** | PII leaking out of source documents | $0.000000 |

**Cost per question is not one number — it's a 26× spread** depending on how
far a question travels. Blocking a hostile question costs nothing, which is
what pays for verifying the ones that get through.

### The Verifier

Every answer is a list of claims, each carrying the exact quote that supports
it. The Verifier reads claim and quote in isolation — it never sees the
question, because knowing what was asked makes it drift toward *"is this a
good answer?"* instead of *"does the quote say this?"*

Its prompt took three versions, tuned against a benchmark with cases in both
directions:

| Version | Framing | Result |
|---|---|---|
| v1 | "Is this claim supported?" | Too agreeable — passed the refrigerator |
| v2 | "List every noun, check each appears" | Too strict — rejected faithful paraphrases |
| v3 | "Does the claim add **new specifics**?" | 6/7, zero misses |

v2 scored 4/4 on my original benchmark and still broke the system — because
that benchmark had no genuine paraphrase cases. **A benchmark only measures
what it contains.**

The current setting is deliberately biased toward false alarms: a false alarm
costs a retry, a miss reaches the user.

    python -m src.agents        # runs the verifier benchmark

### The retry

When verification fails, the rejection reason goes into the next Answerer
call. Without that, the Answerer has no memory of the previous attempt and
reproduces the identical claim — I measured this: a blind retry retrieved the
same chunks, produced the same claim, and failed the same check.

Feedback retry costs 13% more than a blind one and converts a refusal into a
correct answer.

### Guardrails

![A blocked request](docs/refusal.png)

Injection detection uses `llama-prompt-guard-2-86m`, a purpose-built
classifier, rather than asking a general model "is this malicious?" It's 230×
smaller, and critically **it can't be injected** — it outputs a score, so
there's no instruction-following path to hijack.

Measured separation: benign questions score ~0.0004, real attacks ~0.9995.

PII is caught by pattern matching before any network call, so personal data
never leaves the machine.

---

## Observability

![Metrics dashboard](docs/dashboard.png)

Every run is recorded to SQLite — one row per question, one per node
execution. The dashboard reports p50, p95, and the average side by side, with
the average labelled as misleading.

My average latency is **2.5× my median**. Reporting it alone would describe a
system nobody experiences.

    python -m src.metrics

Live version: [/dashboard](https://groundcheck-75od.onrender.com/dashboard)

---

## MCP server

`mcp_server.py` lets an AI app such as Claude Desktop use GroundCheck as
tools, over the Model Context Protocol.

| Tool | Does | Calls Groq |
|---|---|---|
| `list_documents` | Lists the indexed PDFs | No |
| `search_documents` | Returns matching passages with citations | No |
| `preview_document` | Shows the opening text of one PDF | No |
| `ask_groundcheck` | Runs the full pipeline and returns verified claims | Yes |

The app starts the server itself. Add this to `claude_desktop_config.json`,
using full paths:

    {
      "mcpServers": {
        "groundcheck": {
          "command": "/full/path/to/groundcheck/.venv/bin/python",
          "args": ["/full/path/to/groundcheck/mcp_server.py"]
        }
      }
    }

On Windows the command is `.venv\\Scripts\\python.exe`, with every backslash
doubled. The Groq key stays in `.env` and never goes in this file.

---

## Tests and CI

    pip install pytest
    python -m pytest tests -v

GitHub Actions runs the tests on every pull request and every push to `main`.
They need no API key: the Groq client is replaced with a fake, while search
runs the real embedding model on a temporary copy of the index. Answer
quality is measured separately, by `python -m eval.score`.

---

## Built with

Python 3.11 · Groq (`gpt-oss-120b` answering, `gpt-oss-20b` routing and
verifying) · LangGraph · Pydantic v2 · ChromaDB · ONNX Runtime ·
FastAPI · SQLite · MCP · vanilla HTML/CSS/JS

No charting library on the dashboard — the bars are CSS. Adding 200KB to
render six rectangles wasn't a trade worth making.

---

## Deployment notes

Two things had to change to run on a 512MB free tier, both worth knowing:

**The index is built at build time, not at startup.** The first deploy died
with exit status 137 — the OS killed it for exceeding memory while loading the
embedding model and building 190 chunks of vectors during startup. The vector
store is now built locally and committed, so the container reads it instead of
constructing it. That's the same reasoning as compiling before deployment
rather than shipping a compiler.

The cost: `chroma_db/` is a committed artifact that can drift from `data/`.
After adding a PDF locally, run `python -m src.store` and commit the result.

**Dependencies are declared, not frozen.** My original `requirements.txt` came
from `pip freeze` and contained a package I'd installed once for something
unrelated. It worked locally and failed the moment a clean machine tried to
resolve it. The file now lists direct dependencies only. The mature answer is
`pip-tools` or `poetry` — declare what you need, lock the resolved tree, commit
both.

---

## Known limitations

Listed because they're real, and because a project with no stated weaknesses
hasn't been examined.

1. **The summary field isn't verified.** Claims are checked against their
   quotes; the plain-language summary isn't. The refrigerator answer's claims
   stay within the source, but its summary still says "refrigerator."

2. **No indirect injection detection.** The guard classifies user input. A
   poisoned document chunk isn't checked. Mitigated structurally — retrieved
   text goes in the user message, never the system message — but untested.

3. **The Verifier produces false alarms.** 1 in 7 on the benchmark, on
   passive-voice phrasing. Costs a retry, not a wrong answer.

4. **22 eval questions is small.** A few percentage points between runs is
   noise. This is a regression gate, not a precise measurement.

5. **Retrieval splits rules across chunks.** Three eval questions were
   removed during construction because 800-character chunking cut a rule in
   half and neither piece surfaced alone.

6. **PII patterns are India-specific** (Aadhaar, PAN, +91 mobile).

7. **Uploads and telemetry don't persist on the free tier.** Both reset when
   the container restarts. A persistent disk (~$1/month) would fix it.

---

## What I'd do next

- Verify the summary, or generate it from claims after verification
- A poisoned-document test for indirect injection
- Structure-aware chunking that splits on numbered rules, not character counts
- Expand the eval set past 50 questions with a second grader
- Wire `eval/score.py` into CI as a gate that fails the build if a
  hallucination reaches the user

---

## Running it locally

    git clone https://github.com/nmaadhi/groundcheck
    cd groundcheck
    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

Add a Groq API key (free, no card) to `.env`:

    GROQ_API_KEY=your_key_here

The index is committed, so you can start straight away:

    uvicorn src.api:app --port 8000

Open http://localhost:8000. Drop in your own PDFs, or use the bundled ones.

| Command | Does |
|---|---|
| `python -m src.store` | Rebuild the index from `data/` |
| `python -m eval.score` | Run the full evaluation |
| `python -m src.metrics` | Print metrics from telemetry |
| `python -m src.agents` | Run the Verifier benchmark |
| `/docs` | Interactive API reference |
| `/dashboard` | Metrics |