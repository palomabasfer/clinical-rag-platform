"""Turn results/*.json into tables, figures and the results block of the README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
MODEL_NAMES = {"minilm": "MiniLM-L6", "bge": "BGE-small"}
KIND = {"bm25": "#f5a524", "dense": "#2563eb", "hybrid": "#059669", "rerank": "#db2777"}


def _load(config: Config, name: str) -> dict | None:
    path = Path(config.results_dir) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def labels(r: dict) -> dict[str, tuple[str, str]]:
    """Pipeline key -> (readable name, kind)."""
    best, d = r["models"][-1], r["main_depth"]
    name = lambda m: MODEL_NAMES.get(m, m)  # noqa: E731
    out = {"bm25": ("BM25", "bm25")}
    for m in r["models"]:
        out[m] = (f"{name(m)} (dense)", "dense")
        out[f"hybrid_{m}"] = (f"BM25 + {name(m)} (RRF)", "hybrid")
    out["hybrid_all"] = ("BM25 + all dense (RRF)", "hybrid")
    out[f"rerank_bm25_d{d}"] = (f"BM25 → rerank {d}", "rerank")
    out[f"rerank_{best}_d{d}"] = (f"{name(best)} → rerank {d}", "rerank")
    out[f"rerank_hybrid_{best}_d{d}"] = (f"Hybrid → rerank {d}", "rerank")
    return out


def main_rows(r: dict) -> list[str]:
    names = labels(r)
    return [k for k in names if k in r["summary"]]


def retrieval_table(r: dict) -> str:
    k, names = r["k"], labels(r)
    rows = [
        f"| Pipeline | nDCG@{k} (95% CI) | MRR@{k} | Recall@{k} | Recall@{r['depth']} | P@3 |",
        "|---|---|---|---|---|---|",
    ]
    for key in main_rows(r):
        m = r["summary"][key]
        n = m["ndcg"]
        rows.append(
            f"| {names[key][0]} | {n['mean']:.3f} ({n['low']:.3f}–{n['high']:.3f}) "
            f"| {m['mrr']['mean']:.3f} | {m['recall']['mean']:.3f} "
            f"| {m['recall_depth']['mean']:.3f} | {m['precision3']['mean']:.3f} |"
        )
    return "\n".join(rows)


def paired_table(r: dict) -> str:
    names = labels(r)
    rows = ["| Comparison | Δ nDCG@10 (95% CI) | p (BH-adjusted) |", "|---|---|---|"]
    for p in r["paired"]:
        flag = "" if p["p_adjusted"] < 0.05 else " (not significant)"
        rows.append(
            f"| {names.get(p['a'], (p['a'],))[0]} − {names.get(p['b'], (p['b'],))[0]} "
            f"| {p['diff']:+.3f} ({p['low']:+.3f}, {p['high']:+.3f}) "
            f"| {p['p_adjusted']:.3f}{flag} |"
        )
    return "\n".join(rows)


def depth_table(r: dict) -> str:
    best = r["models"][-1]
    depths = sorted(int(k.split("_d")[1]) for k in r["summary"] if k.startswith("rerank_bm25_d"))
    rows = [
        "| Candidates from | no rerank | " + " | ".join(f"rerank {d}" for d in depths) + " |",
        "|---|---|" + "---|" * len(depths),
    ]
    for label, first, src in (
        ("BM25", "bm25", "bm25"),
        (MODEL_NAMES.get(best, best), best, best),
        ("Hybrid", f"hybrid_{best}", f"hybrid_{best}"),
    ):
        cells = [f"{r['summary'][first]['ndcg']['mean']:.3f}"]
        cells += [f"{r['summary'][f'rerank_{src}_d{d}']['ndcg']['mean']:.3f}" for d in depths]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def latency_table(lat: dict) -> str:
    rows = ["| Stage | p50 ms | p95 ms |", "|---|---|---|"]
    for name, v in lat["stages"].items():
        rows.append(f"| {name} | {v['p50']:.1f} | {v['p95']:.1f} |")
    return "\n".join(rows)


def figures(r: dict, path: Path) -> None:
    names = labels(r)
    keys = main_rows(r)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    for i, key in enumerate(keys):
        n = r["summary"][key]["ndcg"]
        left.barh(i, n["mean"], color=KIND[names[key][1]], alpha=0.85)
        left.plot([n["low"], n["high"]], [i, i], color="black", lw=1.2)
    left.set_yticks(range(len(keys)), [names[k][0] for k in keys], fontsize=8)
    left.invert_yaxis()
    left.set(
        xlabel="nDCG@10 (95% CI)",
        xlim=(0, max(r["summary"][k]["ndcg"]["high"] for k in keys) * 1.08),
    )
    left.grid(axis="x", alpha=0.25)
    best = r["models"][-1]
    depths = sorted(int(k.split("_d")[1]) for k in r["summary"] if k.startswith("rerank_bm25_d"))
    for label, first, src, colour in (
        ("BM25", "bm25", "bm25", KIND["bm25"]),
        ("dense", best, best, KIND["dense"]),
        ("hybrid", f"hybrid_{best}", f"hybrid_{best}", KIND["hybrid"]),
    ):
        ys = [r["summary"][first]["ndcg"]["mean"]] + [
            r["summary"][f"rerank_{src}_d{d}"]["ndcg"]["mean"] for d in depths
        ]
        right.plot([0, *depths], ys, marker="o", color=colour, label=f"{label} candidates")
    right.set(xlabel="documents re-read by the cross-encoder (0 = none)", ylabel="nDCG@10")
    right.grid(alpha=0.25)
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def findings(r: dict | None, lat: dict | None) -> str:
    """Plain-language conclusions whose numbers are read from the results, never typed."""
    if not r:
        return ""
    s = {k: v["ndcg"]["mean"] for k, v in r["summary"].items()}
    paired = {(p["a"], p["b"]): p for p in r["paired"]}
    best, d = r["models"][-1], r["main_depth"]

    def verdict(a, b):
        p = paired.get((a, b))
        if p is None:
            return ""
        word = "significant" if p["p_adjusted"] < 0.05 else "not significant"
        return f" (Δ {p['diff']:+.3f}, 95% CI {p['low']:+.3f} to {p['high']:+.3f}, {word})"

    out = []
    for m in r["models"]:
        out.append(
            f"**{MODEL_NAMES.get(m, m)} against BM25**: {s[m]:.3f} vs {s['bm25']:.3f} nDCG@10"
            f"{verdict(m, 'bm25')}."
        )
    out.append(
        f"**Fusion**: BM25 + {MODEL_NAMES.get(best, best)} reaches {s[f'hybrid_{best}']:.3f}"
        f"{verdict(f'hybrid_{best}', best)} relative to the dense model alone."
    )
    top = f"rerank_hybrid_{best}_d{d}"
    out.append(
        f"**Reranking the hybrid's top {d}**: {s[top]:.3f} vs {s[f'hybrid_{best}']:.3f} without"
        f"{verdict(top, f'hybrid_{best}')}; against plain BM25{verdict(top, 'bm25')}."
    )
    names = labels(r)
    leader = max((k for k in names if k in s), key=lambda k: s[k])
    out.append(
        f"**Highest point estimate**: {names[leader][0]} at {s[leader]:.3f}. Several pipelines "
        "have overlapping intervals, so the ranking among the top ones is not established."
    )
    deeper = [k for k in s if k.startswith(f"rerank_hybrid_{best}_d")]
    if deeper:
        peak = max(deeper, key=lambda k: s[k])
        out.append(
            f"**Depth**: the best rerank depth tried is {peak.split('_d')[1]} ({s[peak]:.3f}); "
            "the table below shows the whole curve."
        )
    cap = r["summary"][f"hybrid_{best}"]["recall_depth"]["mean"]
    if cap < 0.7:
        out.append(
            f"**Ceiling**: the first stage finds only {cap:.0%} of the labelled relevant abstracts "
            f"in its top {r['depth']}, and NFCorpus counts abstracts nobody linked to as misses, "
            "so absolute scores stay low for every pipeline."
        )
    if lat:
        st, depth = lat["stages"], lat["depth"]
        key = f"rerank_{depth}"
        if key in st and f"hybrid_{best}" in st:
            first = st[f"hybrid_{best}"]["p50"]
            out.append(
                f"**Cost**: the first stages take {first:.0f} ms (median) and reranking {depth} "
                f"documents adds {st[key]['p50']:.0f} ms on a laptop CPU, "
                f"{st[key]['p50'] / first:.0f}× the first stages."
            )
    return "\n".join(f"- {x}" for x in out)


def build_report(config: Config, readme: str | Path | None = "README.md") -> dict:
    out = Path(config.results_dir)
    r, lat = _load(config, "retrieval"), _load(config, "latency")
    sections, summary = [], {}
    if r:
        figures(r, out / "overview.png")
        sections += [
            "### Findings",
            "",
            findings(r, lat),
            "",
            f"### Retrieval quality on NFCorpus test ({r['n_queries']} queries, "
            f"{r['n_documents']:,} documents)",
            "",
            retrieval_table(r),
            "",
            "Paired bootstrap over queries, Benjamini–Hochberg correction:",
            "",
            paired_table(r),
            "",
            "### Rerank depth (nDCG@10)",
            "",
            depth_table(r),
            "",
            "![pipelines and rerank depth](results/overview.png)",
            "",
        ]
        summary["retrieval"] = {k: v for k, v in r.items() if k != "per_query"}
    if lat:
        sections += [
            f"### Latency per stage ({lat['queries']} queries, one CPU)",
            "",
            latency_table(lat),
            "",
        ]
        summary["latency"] = lat
    block = "\n".join(sections)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text(block)
    (out / "summary.json").write_text(json.dumps(summary))
    if readme and Path(readme).exists():
        text = Path(readme).read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            Path(readme).write_text(f"{head}{START}\n{block}\n{END}{tail}")
    return summary
