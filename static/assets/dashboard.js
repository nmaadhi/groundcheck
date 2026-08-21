/* Metrics dashboard. Every figure comes from /metrics, which reads the
   telemetry SQLite database. */

const el = (id) => document.getElementById(id);
const USD_TO_INR = 88;

const money = (v) => `$${v.toFixed(6)}`;
const secs = (ms) => ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
const pctOf = (n, total) => total ? `${Math.round(100 * n / total)}%` : "0%";

function esc(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

/* A bar is a div with a width. That is the whole charting library. */
function bars(container, rows, { colour = () => "" } = {}) {
  const max = Math.max(...rows.map(r => r.value), 1);
  el(container).innerHTML = rows.map(r => `
    <div class="bar-row">
      <div class="bar-head">
        <span class="bar-name">${esc(r.name)}</span>
        <span class="bar-figure">${esc(r.figure)}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${colour(r)}" style="width:${(r.value / max) * 100}%"></div>
      </div>
    </div>`).join("");
}

function render(m) {
  /* ---------------------------------------------------- headline */

  el("headline").innerHTML = [
    { label: "Questions", value: m.runs, sub: "recorded" },
    { label: "Answered", value: m.answered, sub: pctOf(m.answered, m.runs) },
    { label: "Declined", value: m.refused, sub: pctOf(m.refused, m.runs) },
    { label: "Cost each", value: money(m.avg_cost),
      sub: `Rs ${(m.avg_cost * USD_TO_INR).toFixed(4)}` },
    { label: "At 10k/month", value: `Rs ${Math.round(m.avg_cost * 10000 * USD_TO_INR)}`,
      sub: "projected" },
  ].map(b => `
      <div class="big">
        <div class="big-label">${b.label}</div>
        <div class="big-value">${b.value}</div>
        <div class="big-sub">${b.sub}</div>
      </div>`).join("");

  /* ----------------------------------------------------- latency */

  const lat = m.latency;
  el("latency").innerHTML = [
    { cls: "key", label: "p50", value: secs(lat.p50),
      caption: "half of questions finish faster" },
    { cls: "tail", label: "p95", value: secs(lat.p95),
      caption: "1 in 20 waits at least this long" },
    { cls: "", label: "slowest", value: secs(lat.max), caption: "worst recorded" },
    { cls: "misleading", label: "average", value: secs(lat.avg),
      caption: "shown for contrast" },
  ].map(x => `
      <div class="lat ${x.cls}">
        <div class="lat-label">${x.label}</div>
        <div class="lat-value">${x.value}</div>
        <div class="lat-caption">${x.caption}</div>
      </div>`).join("");

  const ratio = lat.p50 ? (lat.avg / lat.p50) : 1;
  el("latency-insight").innerHTML =
    `The average is <strong>${ratio.toFixed(1)}\u00d7 the median</strong>, because a
     small number of questions fail verification and run again. Reporting the
     average alone would describe a system nobody experiences \u2014 half of
     questions finish in ${secs(lat.p50)}, and the slow ones are slow for a
     reason worth knowing about.`;

  /* -------------------------------------------------------- paths */

  const paths = m.cost_by_path.slice().sort((a, b) => b.avg_cost - a.avg_cost);
  const names = {
    out_guard: "Answered and released",
    answerer: "Model declined on its own",
    refuse: "Declined before answering",
  };

  bars("paths", paths.map(p => ({
    name: names[p.stopped_at] || p.stopped_at || "unknown",
    value: p.avg_cost,
    figure: `${money(p.avg_cost)} \u00b7 ${p.runs} run${p.runs === 1 ? "" : "s"}`,
    cheap: p.avg_cost < 0.0001,
  })), { colour: (r) => r.cheap ? "quiet" : "" });

  const dearest = paths[0], cheapest = paths[paths.length - 1];
  if (dearest && cheapest && cheapest.avg_cost > 0) {
    const spread = (dearest.avg_cost / cheapest.avg_cost).toFixed(0);
    el("path-insight").innerHTML =
      `There is no single cost per question \u2014 there is a
       <strong>${spread}\u00d7 spread</strong> depending on how far a question
       travels. Blocking a hostile question at the door costs nothing, which is
       what pays for verifying the ones that get through.`;
  }

  /* ------------------------------------------------- refusals */

  if (m.refusals.length) {
    bars("refusals", m.refusals.map(r => ({
      name: (r.refusal_reason || "unknown").replace(/_/g, " "),
      value: r.n,
      figure: `${r.n} \u00b7 ${r.pct}%`,
    })), { colour: () => "flagged" });
  } else {
    el("refusals").innerHTML = `<p class="lat-caption">Nothing declined yet.</p>`;
  }

  if (m.guard.length) {
    bars("guard", m.guard.map(g => ({
      name: (g.guard_reason || "unknown").replace(/_/g, " "),
      value: g.n,
      figure: `${g.n}`,
    })), { colour: () => "flagged" });
  } else {
    el("guard").innerHTML = `<p class="lat-caption">Nothing blocked yet.</p>`;
  }

  /* ---------------------------------------------------- nodes */

  const timed = m.nodes.filter(n => n.avg_ms > 0);
  bars("nodes", timed.map(n => ({
    name: n.node,
    value: n.avg_ms,
    figure: `${secs(n.avg_ms)} avg \u00b7 ran ${n.executions}\u00d7`,
  })));

  /* ---------------------------------------------------- retry */

  const r = m.retry;
  if (r && r.no_retry && r.retried) {
    el("retry-panel").hidden = false;
    el("retry").innerHTML = `
      <div class="compare-cell">
        <div class="compare-title">First attempt succeeded</div>
        <div class="compare-line"><span>questions</span><span>${r.no_retry.n}</span></div>
        <div class="compare-line"><span>cost</span><span>${money(r.no_retry.avg_cost)}</span></div>
        <div class="compare-line"><span>time</span><span>${secs(r.no_retry.avg_ms)}</span></div>
      </div>
      <div class="compare-cell slow">
        <div class="compare-title">Needed a second attempt</div>
        <div class="compare-line"><span>questions</span><span>${r.retried.n}</span></div>
        <div class="compare-line"><span>cost</span><span>${money(r.retried.avg_cost)}</span></div>
        <div class="compare-line"><span>time</span><span>${secs(r.retried.avg_ms)}</span></div>
      </div>`;

    const costX = (r.retried.avg_cost / r.no_retry.avg_cost).toFixed(1);
    const timeX = (r.retried.avg_ms / r.no_retry.avg_ms).toFixed(1);
    el("retry-insight").innerHTML =
      `When the verifier rejects a claim, the question runs again with the
       rejection reason attached. That costs <strong>${costX}\u00d7 more</strong>
       and takes <strong>${timeX}\u00d7 longer</strong> \u2014 and it is what turns
       an answer that overreached its source into one that does not.`;
  }

  if (m.runs < 30) {
    el("latency-insight").innerHTML +=
      `<br><br>Based on ${m.runs} runs. Percentiles are indicative at this
       sample size, not precise.`;
  }

  el("dash").hidden = false;
}

fetch("/metrics")
  .then(r => r.json())
  .then(m => {
    if (!m.runs) { el("empty").hidden = false; return; }
    render(m);
  })
  .catch(() => {
    el("empty").hidden = false;
    el("empty").innerHTML =
      `<p>Could not load metrics.</p>
       <p class="dash-empty-hint">Is the server running?</p>`;
  });