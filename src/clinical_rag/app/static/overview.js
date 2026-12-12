/* Overview: headline numbers, pipeline leaderboard, effect of rerank depth, cost per stage. */
"use strict";

function pipelines(r) {
  const best = r.models[r.models.length - 1], d = r.main_depth;
  const model = (m) => (m === "bge" ? "BGE-small" : m === "minilm" ? "MiniLM" : m);
  const rows = [["bm25", "BM25", "bm25"]];
  r.models.forEach((m) => rows.push([m, model(m) + " (dense)", "dense"]));
  rows.push([`hybrid_${best}`, `BM25 + ${model(best)} (RRF)`, "hybrid"]);
  if (r.summary.hybrid_all) rows.push(["hybrid_all", "BM25 + both dense (RRF)", "hybrid"]);
  rows.push([`rerank_bm25_d${d}`, `BM25 → rerank ${d}`, "rerank"], [`rerank_${best}_d${d}`, `${model(best)} → rerank ${d}`, "rerank"],
    [`rerank_hybrid_${best}_d${d}`, `Hybrid → rerank ${d}`, "rerank"]);
  return rows.filter(([key]) => r.summary[key]);
}

function renderOverview(root) {
  const { retrieval, latency } = App.results;
  if (!retrieval) {
    root.append(h("div", { class: "card" }, h("h2", {}, "No results yet"), h("p", { class: "muted" }, "Run the benchmark and rebuild the report:"), h("pre", {}, "make data benchmark report")));
    return;
  }
  root.append(hero(retrieval), kpis(retrieval, latency), leaderboard(retrieval), depthSection(retrieval), latency ? costSection(retrieval, latency) : "");
}

function hero(r) {
  return h("section", { class: "hero" },
    h("div", {},
      h("div", { class: "eyebrow" }, "Evidence retrieval · nutrition & medicine"),
      h("h1", {}, "Retrieve, rerank, ", h("span", { class: "grad" }, "cite.")),
      h("p", { class: "lede" }, `BM25, two dense models, rank fusion and a cross-encoder reranker over ${r.n_documents.toLocaleString("en")} biomedical abstracts, measured on ${r.n_queries} labelled queries with confidence intervals. Answers quote the evidence verbatim.`),
      h("div", { class: "hero-actions" }, h("a", { class: "btn primary", href: "#/search" }, "Open the search lab"), h("a", { class: "btn", href: "#/ask" }, "Ask a question"))),
    h("div", { class: "card", style: { alignSelf: "stretch", display: "grid", alignContent: "center", gap: "10px" } },
      h("div", { class: "eyebrow" }, "Pipeline"),
      ...["Query", "BM25 + dense retrieval", "Reciprocal rank fusion", "Cross-encoder rerank", "Quote the best sentences"].map((t, i) =>
        h("div", { style: { display: "flex", gap: "12px", alignItems: "center" } }, h("span", { class: "badge good num" }, i + 1), h("span", {}, t)))));
}

function kpis(r, latency) {
  const best = r.models[r.models.length - 1], d = r.main_depth, s = r.summary;
  const cards = [];
  const top = Object.entries(s).sort((a, b) => b[1].ndcg.mean - a[1].ndcg.mean)[0];
  const label = Object.fromEntries(pipelines(r).map(([k, l]) => [k, l]));
  cards.push(["Best nDCG@10", top[1].ndcg.mean, 3, label[top[0]] || top[0], "var(--accent)"]);
  const gain = r.paired.find((p) => p.a === `rerank_hybrid_${best}_d${d}` && p.b === `hybrid_${best}`);
  if (gain) cards.push(["Rerank gain", gain.diff, 3, `over the hybrid, adjusted p = ${gain.p_adjusted.toFixed(3)}`, "var(--rerank)", "+"]);
  const hyb = r.paired.find((p) => p.a === `hybrid_${best}` && p.b === "bm25");
  if (hyb) cards.push(["Hybrid vs BM25", hyb.diff, 3, `adjusted p = ${hyb.p_adjusted.toFixed(3)}`, "var(--hybrid)", "+"]);
  if (latency) {
    const st = latency.stages, total = (st[`hybrid_${best}`]?.p50 || 0) + (st[`rerank_${latency.depth}`]?.p50 || 0);
    if (total) cards.push(["Full pipeline latency", total, 0, "ms median per query, CPU only", "var(--bm25)", "", " ms"]);
  }
  const grid = h("div", { class: "grid cols-4", style: { marginTop: "36px" } });
  for (const [lbl, value, digits, sub, colour, prefix = "", suffix = ""] of cards) {
    const out = h("div", { class: "value num" }, "–");
    grid.append(h("div", { class: "card kpi", style: { "--kpi": colour } }, h("div", { class: "label" }, lbl), out, h("div", { class: "sub" }, sub)));
    countUp(out, Math.abs(value), digits, value < 0 ? "−" : prefix, 900);
    if (suffix) setTimeout(() => out.append(h("span", { class: "unit" }, suffix)), 950);
  }
  return grid;
}

function leaderboard(r) {
  const rows = pipelines(r);
  const lo = Math.max(0, Math.min(...rows.map(([k]) => r.summary[k].ndcg.low)) - 0.02), hi = Math.min(1, Math.max(...rows.map(([k]) => r.summary[k].ndcg.high)) + 0.02);
  const pos = (v) => ((v - lo) / (hi - lo)) * 100;
  const base = r.summary.bm25.ndcg.mean;
  const ticks = [0, 1, 2, 3, 4].map((i) => lo + ((hi - lo) * i) / 4);
  const head = h("div", { class: "lb-head" }, h("span", {}, "Pipeline"),
    h("div", { class: "lb-track" }, ticks.map((t) => h("div", { class: "gl", style: { left: pos(t) + "%" } }, h("span", {}, t.toFixed(2))))),
    h("span", { style: { textAlign: "right" } }, "nDCG@10"), h("span", { class: "lb-delta" }, "vs BM25"));
  const body = rows.map(([key, label, kind]) => {
    const m = r.summary[key], c = `var(--${kind})`;
    const row = h("div", { class: "lb-row", style: { color: c } },
      h("div", { class: "lb-name" }, h("span", { class: "swatch", style: { background: c } }), h("span", { style: { color: "var(--text)" } }, label)),
      h("div", { class: "lb-track" }, ticks.map((t) => h("div", { class: "gl", style: { left: pos(t) + "%" } })),
        h("div", { class: "ci", style: { left: pos(m.ndcg.low) + "%", width: pos(m.ndcg.high) - pos(m.ndcg.low) + "%", background: c } }),
        h("div", { class: "dot", style: { left: pos(m.ndcg.mean) + "%", background: c } })),
      h("div", { class: "lb-val num", style: { color: "var(--text)" } }, fmt(m.ndcg.mean)),
      h("div", { class: "lb-delta num" }, key === "bm25" ? "reference" : signed(m.ndcg.mean - base)));
    row.addEventListener("mousemove", (e) => showTip(`<div class="t-title">${esc(label)}</div><div class="t-row"><span>nDCG@10</span><b class="num">${fmt(m.ndcg.mean)}</b></div><div class="t-row"><span>95% CI</span><b class="num">${fmt(m.ndcg.low)} – ${fmt(m.ndcg.high)}</b></div><div class="t-row"><span>MRR@10</span><b class="num">${fmt(m.mrr.mean)}</b></div><div class="t-row"><span>Recall@10</span><b class="num">${fmt(m.recall.mean)}</b></div><div class="t-row"><span>Recall@${r.depth}</span><b class="num">${fmt(m.recall_depth.mean)}</b></div><div class="t-row"><span>Precision@3</span><b class="num">${fmt(m.precision3.mean)}</b></div>`, e));
    row.addEventListener("mouseleave", hideTip);
    return row;
  });
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "Which pipeline retrieves best?"),
      h("p", {}, `NFCorpus test: ${r.n_queries} queries, about ${r.mean_relevant.toFixed(0)} relevant abstracts each. Bars are 95% bootstrap intervals over queries; overlapping bars are not evidence of a difference, the paired tests in the README are.`))),
    h("div", { class: "card" }, h("div", { class: "lb" }, head, body)));
}

function depthSection(r) {
  const best = r.models[r.models.length - 1];
  const depths = [0, ...Object.keys(r.summary).filter((k) => k.startsWith("rerank_hybrid_")).map((k) => +k.split("_d")[1]).sort((a, b) => a - b)];
  const make = (id, name, color, first, src) => ({ id, name, color, points: depths.map((d) => ({ x: d, y: d === 0 ? r.summary[first].ndcg.mean : (r.summary[`rerank_${src}_d${d}`] || r.summary[first]).ndcg.mean })) });
  const series = [make("bm25", "BM25 candidates", cssVar("--s1"), "bm25", "bm25"), make("dense", "Dense candidates", cssVar("--s2"), best, best), make("hybrid", "Hybrid candidates", cssVar("--s3"), `hybrid_${best}`, `hybrid_${best}`)];
  const ys = series.flatMap((s) => s.points.map((p) => p.y)), lo = Math.floor((Math.min(...ys) - 0.01) * 50) / 50, hi = Math.ceil((Math.max(...ys) + 0.01) * 50) / 50;
  const host = h("div");
  lineChart(host, { series, marker: true, height: 320, label: "nDCG@10 against rerank depth",
    x: { domain: [0, depths[depths.length - 1] * 1.04], ticks: depths, format: (v) => (v === 0 ? "none" : v), label: "documents re-read by the cross-encoder (0 = no reranking)" },
    y: { domain: [lo, hi], ticks: Array.from({ length: Math.round((hi - lo) / 0.02) + 1 }, (_, i) => +(lo + i * 0.02).toFixed(2)), format: (v) => v.toFixed(2), label: "nDCG@10" },
    tooltipTitle: (x) => (x === 0 ? "No reranking" : `Rerank top ${x}`) });
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "How much should the reranker read?"),
      h("p", {}, "Reranking more candidates costs more time and can only help if relevant documents are among them. Each line starts from a different first stage."))),
    h("div", { class: "card" }, host));
}

function costSection(r, latency) {
  const best = r.models[r.models.length - 1], st = latency.stages;
  const parts = [["BM25", st.bm25?.p50, "var(--bm25)"], [`Dense (embed + search)`, st[best]?.p50, "var(--dense)"], [`Rerank ${latency.depth} documents`, st[`rerank_${latency.depth}`]?.p50, "var(--rerank)"]].filter((p) => p[1] !== undefined);
  const total = parts.reduce((a, p) => a + p[1], 0);
  const bar = h("div", { class: "stackbar" }, parts.map(([name, v, c]) => h("span", { style: { width: (v / total) * 100 + "%", background: c }, title: `${name}: ${v.toFixed(1)} ms` })));
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "What each stage costs"),
      h("p", {}, `Median time per query on a laptop CPU (${latency.queries} queries). The cross-encoder dominates: precision is bought with latency.`))),
    h("div", { class: "card" }, bar, h("div", { style: { marginTop: "14px" } },
      parts.map(([name, v, c]) => h("div", { class: "kvrow" }, h("span", { style: { display: "inline-flex", gap: "8px", alignItems: "center" } }, h("i", { class: "swatch", style: { background: c } }), name), h("b", { class: "num" }, `${v.toFixed(1)} ms`))),
      h("div", { class: "kvrow" }, h("span", {}, "Total (BM25 and dense run one after the other here)"), h("b", { class: "num" }, `${total.toFixed(1)} ms`)))));
}
