/* Method page: how it works and what it cannot tell you. */
"use strict";

function renderMethod(root) {
  const step = (title, text) => h("div", { class: "card step" }, h("h3", {}, title), h("p", {}, text));
  root.append(
    h("div", { class: "eyebrow" }, "Method"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "How the pieces work"),
    h("p", { class: "lede" }, "A classic two-stage retrieval pipeline, measured honestly."),
    h("div", { class: "steps", style: { marginTop: "26px" } },
      step("First stage", "BM25 matches words; bi-encoders (MiniLM, BGE-small) match meaning. Each returns its top 100 candidates."),
      step("Fusion", "Reciprocal rank fusion merges the rankings using ranks only, so BM25 and cosine scores never need to be comparable."),
      step("Rerank", "A cross-encoder reads the query and each candidate together. It is much more precise than a bi-encoder and much slower, so it only sees the top candidates."),
      step("Quote", "The same cross-encoder scores each sentence of the top abstracts; the best are quoted with citations. No language model is involved.")),
    h("section", { class: "section" }, h("h2", {}, "Limits worth knowing"),
      h("div", { class: "card", style: { marginTop: "14px" } }, h("ul", { class: "list" },
        h("li", {}, h("b", {}, "What \"relevant\" means. "), "NFCorpus labels come from links on NutritionFacts.org pages: a document is relevant when a video cites it, directly or through another article. Good abstracts that were never cited count as misses, which caps every score."),
        h("li", {}, h("b", {}, "One benchmark. "), "Conclusions come from NFCorpus only. The ranking of methods can differ on clinical notes or guidelines."),
        h("li", {}, h("b", {}, "Reranker domain. "), "The cross-encoder was trained on web search (MS MARCO), not biomedical text."),
        h("li", {}, h("b", {}, "Extractive answers. "), "Quoted sentences are verbatim but can be off topic, and no answer-quality metric is reported."),
        h("li", {}, h("b", {}, "Not medical advice. "), "This is a retrieval demo, not a clinical decision tool.")))));
}
