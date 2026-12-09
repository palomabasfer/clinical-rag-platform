/* Search lab: one query through each stage of the pipeline, relevance labels marked. */
"use strict";

const SearchState = { text: "", example: null, k: 10 };

function renderSearch(root) {
  const input = h("input", { class: "field", type: "text", placeholder: "Ask a nutrition or medical question…", "aria-label": "Search query", value: SearchState.text });
  const results = h("div");
  const run = async () => {
    SearchState.text = input.value;
    results.replaceChildren(loading("Searching and reranking"));
    try {
      await engine();
      results.replaceChildren(renderRuns(await api("/api/search", { query: input.value, k: SearchState.k, example: SearchState.example })));
    } catch (error) { results.replaceChildren(h("div", { class: "empty err" }, error.message)); }
  };
  input.addEventListener("input", () => { SearchState.example = null; });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
  const examples = h("div", { class: "examples chip-row" });
  engine().then(() => examples.replaceChildren(...App.examples.slice(0, 14).map((ex) => h("button", { class: "chip", type: "button", title: ex.text, onClick: () => { input.value = ex.text; SearchState.example = ex.id; run(); } }, h("span", { class: "t" }, ex.text)))))
    .catch((error) => examples.replaceChildren(h("span", { class: "muted" }, error.message)));
  root.append(
    h("div", { class: "eyebrow" }, "Search lab"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "Same question, four stages"),
    h("p", { class: "lede", style: { marginBottom: "22px" } }, "Pick an example to see which abstracts the NutritionFacts editors linked to that question (green). Free text works too, but has no ground truth to mark."),
    h("div", { class: "searchbar" }, input, h("button", { class: "btn primary", onClick: run }, "Search")), examples, results);
  if (SearchState.text) run(); else results.append(h("div", { class: "empty" }, "Pick an example or type a question."));
}

function renderRuns(data) {
  const wrap = h("div");
  if (data.example !== null) wrap.append(h("p", { class: "notice", style: { marginTop: "18px" } }, `Ground truth: ${data.relevant_total} abstracts are labelled relevant. Green marks a linked abstract; solid green marks a directly cited one. Example questions reuse precomputed query embeddings, so dense times exclude embedding.`));
  const grid = h("div", { class: "runs" });
  for (const stage of App.meta.stages) {
    const run = data.runs[stage.id], colour = methodColour(stage.id);
    const hits = run.results.filter((r) => r.grade).length;
    grid.append(h("div", { class: "card run", style: { "--c": colour } },
      h("div", { class: "run-head" }, h("h3", {}, h("span", { class: "swatch", style: { background: colour } }), stage.name)),
      h("p", { class: "muted", style: { fontSize: "12.5px", margin: "4px 0 0" } }, stage.about + (stage.id === "rerank" ? ` Top ${data.depth} re-read.` : "")),
      h("div", { class: "run-stats num" }, h("span", {}, h("b", {}, run.milliseconds.toFixed(0)), " ms (cumulative)")),
      data.example !== null ? h("div", { class: "hit-count" }, h("b", {}, hits), ` of top ${data.k} relevant`) : "",
      run.results.map((r, i) => hit(r, i + 1))));
  }
  wrap.append(grid);
  return wrap;
}

function hit(r, rank) {
  const body = h("div", { class: "hit-body" }, r.snippet);
  const node = h("div", { class: "hit" + (r.grade === 2 ? " rel2" : r.grade ? " rel" : "") },
    h("div", { class: "hit-title" }, h("span", { class: "rank num" }, rank), h("span", {}, r.title || `Document ${r.id}`), r.grade ? h("span", { class: "tag" }, r.grade === 2 ? "✓ cited" : "✓ linked") : ""), body);
  node.addEventListener("click", async () => {
    node.classList.toggle("open");
    if (node.classList.contains("open") && !node.dataset.full) {
      node.dataset.full = "1";
      try { body.textContent = (await api(`/api/document/${r.id}`)).text; } catch (_) { /* keep the snippet */ }
    }
  });
  return node;
}
