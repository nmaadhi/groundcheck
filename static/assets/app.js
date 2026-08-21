/* GroundCheck front end.
   Consumes the SSE stream so the pipeline fills in as the question
   travels, rather than showing a spinner for five seconds. */

const STAGES = [
  { id: "guard",     label: "Guard" },
  { id: "router",    label: "Router" },
  { id: "retriever", label: "Retrieve" },
  { id: "answerer",  label: "Answer" },
  { id: "verifier",  label: "Verify" },
  { id: "out_guard", label: "Release" },
];

const el = (id) => document.getElementById(id);
const questionInput = el("question");
const submitBtn = el("submit");

function escapeHtml(s) {
  // Claim text and quotes come from PDFs we do not control. A document
  // containing a script tag would otherwise execute in the browser - the
  // output-side equivalent of prompt injection.
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

/* ---------------------------------------------------- pipeline */

function buildStages() {
  el("stages").innerHTML = STAGES.map(s => `
    <div class="stage" data-stage="${s.id}">
      <div class="dot"></div>
      <div class="stage-name">${s.label}</div>
      <div class="stage-detail"></div>
    </div>`).join("");
}

function resetPipeline() {
  buildStages();
  el("pipeline").classList.add("live");
  el("retry-note").classList.remove("show");
  el("running-cost").textContent = "";
}

/* Describe each node in the user's terms, not the system's. */
function describe(node, d) {
  switch (node) {
    case "guard":
      return d.allowed === false ? d.reason.replace(/_/g, " ") : "clear";
    case "router":
      return d.in_scope ? (d.topic || "in scope") : "out of scope";
    case "retriever":
      return `k=${d.k} \u00b7 top ${d.top}`;
    case "answerer":
      return `${d.claims} claim${d.claims === 1 ? "" : "s"}`;
    case "verifier":
      return `${d.supported} supported`;
    case "out_guard":
      return d.safe ? "clear" : "withheld";
    default:
      return "";
  }
}

function markStage(node, detail) {
  const stage = document.querySelector(`[data-stage="${node}"]`);
  if (!stage) return;

  stage.classList.remove("active");
  stage.classList.add("done");

  // A stage that rejected something reads as flagged, not complete.
  const rejected =
    (node === "guard" && detail.allowed === false) ||
    (node === "router" && detail.in_scope === false) ||
    (node === "verifier" && detail.supported && detail.supported.startsWith("0")) ||
    (node === "out_guard" && detail.safe === false);

  if (rejected) stage.classList.add("flagged");
  stage.querySelector(".stage-detail").textContent = describe(node, detail);

  // Light the next one so the eye has somewhere to go.
  const i = STAGES.findIndex(s => s.id === node);
  const next = STAGES[i + 1];
  if (next) {
    const n = document.querySelector(`[data-stage="${next.id}"]`);
    if (n && !n.classList.contains("done")) n.classList.add("active");
  }
}

function markRetry(attempt) {
  el("retry-note").textContent =
    `Verification failed. Retrying with wider retrieval and the rejection reason \u2014 attempt ${attempt}.`;
  el("retry-note").classList.add("show");

  ["retriever", "answerer", "verifier"].forEach(id => {
    const s = document.querySelector(`[data-stage="${id}"]`);
    if (s) s.classList.remove("done", "flagged");
  });
}

function markUnreached() {
  document.querySelectorAll(".stage:not(.done)").forEach(s => {
    s.classList.remove("active");
    s.classList.add("skipped");
  });
}

/* ------------------------------------------------------ result */

function renderResult(data) {
  const refused = !data.answered;

  el("verdict").classList.toggle("refused", refused);
  el("verdict-tag").textContent = refused
    ? `Declined \u00b7 ${data.refusal_reason.replace(/_/g, " ")}`
    : "Answered \u00b7 every claim verified";
  el("verdict-text").textContent = data.summary;

  const hasClaims = data.claims.length > 0;
  el("claims-block").hidden = !hasClaims;

  if (hasClaims) {
    el("claims").innerHTML = data.claims.map(c => `
      <article class="claim">
        <p class="claim-text">${escapeHtml(c.text)}</p>
        <blockquote class="claim-quote">${escapeHtml(c.quote)}</blockquote>
        <div class="claim-foot">
          <span class="citation">${escapeHtml(c.citation)}</span>
          <span class="stamp">Verified</span>
        </div>
      </article>`).join("");
  }

  const ms = data.trace.reduce((sum, t) => sum + (t.ms || 0), 0);
  el("meta").innerHTML = [
    ["Cost", `$${data.cost_usd.toFixed(6)}`],
    ["Time", `${(ms / 1000).toFixed(1)}s`],
    ["Attempts", data.attempts],
    ["Tokens in", data.input_tokens.toLocaleString()],
    ["Tokens out", data.output_tokens.toLocaleString()],
  ].map(([label, value]) => `
      <div class="metric">
        <div class="metric-label">${label}</div>
        <div class="metric-value">${value}</div>
      </div>`).join("");

  el("trace").textContent = data.trace.map((t, i) => {
    const rest = Object.entries(t)
      .filter(([k]) => k !== "node")
      .map(([k, v]) => `${k}=${v}`).join("  ");
    return `${String(i + 1).padStart(2)}  ${t.node.padEnd(10)}  ${rest}`;
  }).join("\n");

  el("result").classList.add("show");
}

/* -------------------------------------------------------- ask */

async function ask(question) {
  submitBtn.disabled = true;
  submitBtn.textContent = "Working";
  el("result").classList.remove("show");
  el("error").classList.remove("show");
  resetPipeline();

  document.querySelector('[data-stage="guard"]').classList.add("active");

  try {
    const res = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    if (!res.ok) throw new Error(`Server returned ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop();          // keep the incomplete tail

      for (const block of blocks) {
        const evMatch = block.match(/^event: (.+)$/m);
        const dataMatch = block.match(/^data: (.+)$/m);
        if (!evMatch || !dataMatch) continue;

        const event = evMatch[1];
        const payload = JSON.parse(dataMatch[1]);

        if (event === "node") {
          if (payload.node === "retry") {
            markRetry(payload.detail.attempt);
          } else if (payload.node !== "refuse") {
            markStage(payload.node, payload.detail);
          }
          el("running-cost").textContent =
            `$${payload.cost_so_far.toFixed(6)}`;
        } else if (event === "done") {
          markUnreached();
          renderResult(payload);
        } else if (event === "error") {
          throw new Error(payload.message);
        }
      }
    }
  } catch (err) {
    el("error").textContent = `Could not complete the request. ${err.message}`;
    el("error").classList.add("show");
    markUnreached();
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Ask";
  }
}

/* ------------------------------------------------------ wiring */

submitBtn.addEventListener("click", () => {
  const q = questionInput.value.trim();
  if (q) ask(q);
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") submitBtn.click();
});

fetch("/examples")
  .then(r => r.json())
  .then(list => {
    el("examples").innerHTML = list
      .map((x, i) => `<button class="chip" data-i="${i}">${escapeHtml(x.label)}</button>`)
      .join("");
    el("examples").addEventListener("click", (e) => {
      const btn = e.target.closest(".chip");
      if (!btn) return;
      questionInput.value = list[btn.dataset.i].question;
      submitBtn.click();
    });
  })
  .catch(() => {});

/* ---------------------------------------------------- library */

const dropzone = el("dropzone");
const fileInput = el("file-input");
const uploadStatus = el("upload-status");

function status(message, kind) {
  uploadStatus.textContent = message;
  uploadStatus.className = `upload-status ${kind || ""}`;
}

function renderDocs(docs) {
  const total = docs.reduce((n, d) => n + d.chunks, 0);
  el("library-count").textContent = docs.length
    ? `${docs.length} document${docs.length === 1 ? "" : "s"} \u00b7 ${total} sections`
    : "";

  el("doc-list").innerHTML = docs.length
    ? docs.map(d => `
        <div class="doc">
          <span class="doc-name">${escapeHtml(d.source)}</span>
          <span class="doc-chunks">${d.chunks} sections</span>
          <button class="doc-remove" data-source="${escapeHtml(d.source)}">Remove</button>
        </div>`).join("")
    : `<p class="library-empty">No documents indexed. Add one to start asking questions.</p>`;
}

function loadDocs() {
  fetch("/documents")
    .then(r => r.json())
    .then(d => renderDocs(d.documents))
    .catch(() => status("Could not load the library.", "bad"));
}

async function upload(file) {
  if (!file) return;

  dropzone.classList.add("busy");
  status(`Reading ${file.name} and building the index\u2026`);

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/documents", { method: "POST", body: form });
    const body = await res.json();

    if (!res.ok) throw new Error(body.detail || `Server returned ${res.status}`);

    const s = body.indexed;
    status(`Added ${s.source} \u2014 ${s.pages} pages, ${s.chunks} sections indexed.`, "ok");
    renderDocs(body.documents);
  } catch (err) {
    status(err.message, "bad");
  } finally {
    dropzone.classList.remove("busy");
    fileInput.value = "";
  }
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => upload(fileInput.files[0]));

["dragenter", "dragover"].forEach(evt =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("over");
  }));

["dragleave", "drop"].forEach(evt =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("over");
  }));

dropzone.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

el("doc-list").addEventListener("click", async (e) => {
  const btn = e.target.closest(".doc-remove");
  if (!btn) return;

  const source = btn.dataset.source;
  status(`Removing ${source}\u2026`);

  try {
    const res = await fetch(`/documents/${encodeURIComponent(source)}`,
                            { method: "DELETE" });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || "Removal failed.");

    status(`Removed ${source} (${body.removed_chunks} sections).`, "ok");
    renderDocs(body.documents);
  } catch (err) {
    status(err.message, "bad");
  }
});

buildStages();
loadDocs();