/* Evidence Q&A: extractive answers with citations and the scores behind them. */
"use strict";

const AskState = { question: "" };
const ASK_EXAMPLES = ["Does eating nuts reduce heart disease risk?", "Can turmeric help with inflammation?", "Is red meat linked to colorectal cancer?", "What does fiber do for gut health?"];

function renderAsk(root) {
  const box = h("textarea", { class: "field", placeholder: "Ask something the abstracts might answer…", "aria-label": "Question" }, AskState.question);
  const out = h("div");
  const run = async () => {
    AskState.question = box.value;
    out.replaceChildren(loading("Retrieving and reranking evidence"));
    try {
      await engine();
      out.replaceChildren(renderAnswer(await api("/api/ask", { question: box.value, k: 5 })));
    } catch (error) { out.replaceChildren(h("div", { class: "empty err" }, error.message)); }
  };
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); });
  root.append(
    h("div", { class: "eyebrow" }, "Evidence Q&A"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "Answers you can trace"),
    h("p", { class: "lede", style: { marginBottom: "20px" } }, "The cross-encoder scores every sentence of the top abstracts and the best ones are quoted, each tagged with its source. Nothing is generated, so nothing can be invented. It can still pick evidence that is off topic: check the sources."),
    box,
    h("div", { style: { display: "flex", gap: "10px", marginTop: "12px", flexWrap: "wrap", alignItems: "center" } },
      h("button", { class: "btn primary", onClick: run }, "Find evidence"), h("span", { class: "muted", style: { fontSize: "13px" } }, "or press ⌘/Ctrl + Enter"),
      h("div", { class: "chip-row" }, ASK_EXAMPLES.map((q) => h("button", { class: "chip", type: "button", onClick: () => { box.value = q; run(); } }, h("span", { class: "t" }, q))))), out);
  if (AskState.question) run();
}

function renderAnswer(data) {
  const extract = h("p", { class: "extract" });
  const parts = data.extract.split(/ \[(\d+)\]/);
  for (let i = 0; i < parts.length - 1; i += 2) {
    const n = parts[i + 1];
    extract.append(parts[i].trim() + " ", h("a", { class: "cite", href: `#p${n}`, onClick: (e) => { e.preventDefault(); document.getElementById("p" + n).scrollIntoView({ behavior: "smooth" }); } }, n), " ");
  }
  if (!parts.length || data.extract === "") extract.append("No sentence long enough to quote was found.");
  const st = data.stages, total = data.milliseconds;
  return h("div", { style: { marginTop: "22px", display: "grid", gap: "16px" } },
    h("div", { class: "card answer" },
      h("div", { style: { display: "flex", gap: "8px", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" } }, h("h3", {}, "Extracted evidence"), h("span", { class: "badge good" }, "verbatim · no generation")),
      extract,
      h("div", { class: "muted num", style: { fontSize: "12.5px", marginTop: "14px" } }, `${total.toFixed(0)} ms in total · BM25 ${st.bm25.toFixed(0)} · dense ${st.dense.toFixed(0)} · rerank ${st.rerank.toFixed(0)} ms`)),
    h("div", { class: "card" }, h("h3", { style: { marginBottom: "6px" } }, "Sources"),
      data.passages.map((p, i) => h("div", { class: "passage", id: "p" + (i + 1) }, h("div", { class: "n" }, i + 1),
        h("div", {}, h("h3", {}, p.title || `Document ${p.document}`), h("p", {}, highlight(p)),
          h("div", { class: "meta num" }, h("span", {}, `rerank score ${p.score.toFixed(2)}`), h("span", {}, `BM25 rank ${p.bm25_rank ?? "outside top 100"}`), h("span", {}, `dense rank ${p.dense_rank ?? "outside top 100"}`), h("span", {}, p.doc_id)))))));
}

function highlight(p) {
  const chosen = p.sentences.filter((s) => s.chosen).map((s) => s.text);
  if (!chosen.length) return [p.text];
  const out = []; let rest = p.text;
  for (const sentence of chosen) {
    const at = rest.indexOf(sentence);
    if (at < 0) continue;
    out.push(rest.slice(0, at), h("mark", {}, sentence)); rest = rest.slice(at + sentence.length);
  }
  out.push(rest);
  return out;
}
