"""Deterministic comparison and verification logic (no LLM calls here).

- build_comparison: methodology matrix across papers
- comparable_results: groups numbers reported on the same dataset + metric
- evidence_grounding: checks that LLM-extracted evidence quotes really appear in the paper
- check_citations: validates [n] citations in the generated review
"""

from __future__ import annotations

import re
from collections import defaultdict

from research_assistant.models import PaperAnalysis

LOWER_IS_BETTER = ("perplexity", "ppl", "error", "wer", "cer", "loss", "latency", "fid", "rmse", "mae", "time", "memory")

_METRIC_ALIASES = {
    "acc": "accuracy", "accuracy (%)": "accuracy", "top-1": "top-1 accuracy", "top1": "top-1 accuracy",
    "f1 score": "f1", "f1-score": "f1", "em": "exact match", "ppl": "perplexity", "bleu score": "bleu",
}


def normalize_metric(metric: str) -> str:
    m = metric.strip().lower().replace("%", "")
    m = re.sub(r"\(\s*\)", "", m)  # "accuracy (%)" -> "accuracy "
    m = re.sub(r"\s+", " ", m).strip()
    return _METRIC_ALIASES.get(m, m)


def normalize_dataset(dataset: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", dataset.lower())


def lower_is_better(metric: str) -> bool:
    return any(k in normalize_metric(metric) for k in LOWER_IS_BETTER)


def build_comparison(analyses: list[PaperAnalysis], code_available: dict[str, bool] | None = None) -> dict:
    """Methodology matrix + overlaps. Returns JSON-serialisable dict incl. a markdown table."""
    code_available = code_available or {}
    rows = []
    for a in analyses:
        rows.append({
            "paper_id": a.paper_id,
            "title": a.title,
            "approach_category": a.approach_category,
            "datasets": a.datasets,
            "metrics": a.metrics,
            "baselines": a.baselines,
            "compute": a.compute,
            "n_results": len(a.results),
            "evidence_level": a.evidence_level,
            "code_available": code_available.get(a.paper_id),
        })

    dataset_usage: dict[str, list[str]] = defaultdict(list)
    display: dict[str, str] = {}
    for a in analyses:
        for key, name in {normalize_dataset(x): x for x in a.datasets}.items():
            display.setdefault(key, name)  # first spelling seen becomes the label
            dataset_usage[key].append(a.paper_id)
    shared = {display[k]: pids for k, pids in dataset_usage.items() if len(pids) > 1}

    categories: dict[str, list[str]] = defaultdict(list)
    for a in analyses:
        categories[a.approach_category.strip().lower()].append(a.paper_id)

    return {
        "rows": rows,
        "approach_categories": dict(categories),
        "shared_datasets": shared,
        "markdown_table": comparison_markdown(rows),
    }


def comparison_markdown(rows: list[dict]) -> str:
    def cell(v) -> str:
        if v is None:
            return "–"
        if isinstance(v, bool):
            return "✅" if v else "❌"
        if isinstance(v, list):
            return neutralize_citations(", ".join(v[:4]) + (" …" if len(v) > 4 else "")) if v else "–"
        return neutralize_citations(str(v).replace("|", "/"))

    header = "| Paper | Approach | Datasets | Metrics | Compute | Code |\n|---|---|---|---|---|---|"
    lines = [
        f"| {cell(r['title'][:60])} | {cell(r['approach_category'])} | {cell(r['datasets'])} | "
        f"{cell(r['metrics'])} | {cell(r['compute'])} | {cell(r['code_available'])} |"
        for r in rows
    ]
    return "\n".join([header, *lines])


def comparable_results(analyses: list[PaperAnalysis], min_papers: int = 2) -> list[dict]:
    """Group each paper's best proposed-method number by (dataset, metric).

    Only groups reported by >= min_papers papers are returned, since comparing numbers
    from different benchmarks would be misleading.
    """
    groups: dict[tuple[str, str], dict] = {}
    for a in analyses:
        for r in a.results:
            if not r.is_proposed_method:
                continue
            key = (normalize_dataset(r.dataset), normalize_metric(r.metric))
            g = groups.setdefault(key, {
                "dataset": r.dataset, "metric": normalize_metric(r.metric),
                "higher_is_better": r.higher_is_better and not lower_is_better(r.metric), "entries": {},
            })
            prev = g["entries"].get(a.paper_id)
            better = prev is None or (r.value > prev["value"] if g["higher_is_better"] else r.value < prev["value"])
            if better:
                g["entries"][a.paper_id] = {"paper_id": a.paper_id, "title": a.title, "method": r.method, "value": r.value}

    out = []
    for g in groups.values():
        entries = sorted(g["entries"].values(), key=lambda e: e["value"], reverse=g["higher_is_better"])
        if len(entries) >= min_papers:
            out.append({**g, "entries": entries, "n_papers": len(entries)})
    return sorted(out, key=lambda g: g["n_papers"], reverse=True)


# --- verification ---

# A "\u00XX" escape that lost its "\u00" on the way out of the model: "70.4\x00b1.1" is "70.4±.1".
_BROKEN_ESCAPE_RE = re.compile(r"\x00([0-9a-fA-F]{2})")
# "...", ". . .", "[...]" and "…": where a quote skips part of the paper's text.
_ELLIPSIS_RE = re.compile(r"\[?\s*(?:\.\s*){3,}\]?|…")


def _repair_escapes(text: str) -> str:
    return _BROKEN_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


def _norm_text(text: str) -> str:
    text = text.lower().replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"[^a-z0-9.]+", " ", text).strip()


def _shingles(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(max(len(tokens) - n + 1, 1))}


def _part_support(part: list[str], source: str, source_shingles: set, n: int) -> float:
    if f" {' '.join(part)} " in f" {source} ":
        return 1.0
    if len(part) < n:
        return 0.0
    qs = _shingles(part, n)
    return len(qs & source_shingles) / len(qs)


def quote_support(quote: str, source_text: str, n: int = 4) -> float:
    """How much of the quote appears in the source: 1.0 = verbatim, else the share of its word 4-grams found.

    A quote that skips text with an ellipsis ("94.7 ... 87.3") is checked part by part, and scores
    as its weakest part: every part must come from the paper, so an ellipsis can't hide an invented number.
    """
    parts = [p for p in (_norm_text(s).split() for s in _ELLIPSIS_RE.split(_repair_escapes(quote))) if p]
    if not parts:
        return 0.0
    source = _norm_text(source_text)
    source_shingles = _shingles(source.split(), n)
    return min(_part_support(p, source, source_shingles, n) for p in parts)


def evidence_grounding(analysis: PaperAnalysis, source_text: str, threshold: float = 0.6) -> dict:
    """How many extracted results are backed by a quote that actually appears in the paper."""
    checked = [
        {"dataset": r.dataset, "metric": r.metric, "value": r.value,
         "support": round(quote_support(r.evidence, source_text), 2)}
        for r in analysis.results
    ]
    grounded = sum(1 for c in checked if c["support"] >= threshold)
    return {
        "paper_id": analysis.paper_id,
        "n_results": len(checked),
        "n_grounded": grounded,
        "grounding_rate": round(grounded / len(checked), 3) if checked else None,
        "ungrounded": [c for c in checked if c["support"] < threshold],
    }


_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def neutralize_citations(text: str) -> str:
    """'Environment in [23]' -> 'Environment in (ref. 23)'.

    Text extracted from a paper keeps that paper's own reference numbers. In the review they would
    look like (invalid) citations of our numbered source list, so they are rewritten.
    """
    return _CITE_RE.sub(lambda m: f"(ref. {m.group(1)})", text)


def check_citations(markdown: str, n_sources: int) -> dict:
    """Validate [n] / [1, 3] / [2-4] citations against the numbered source list."""
    body = re.split(r"\n#+\s*References\s*\n", markdown, maxsplit=1)[0]
    cited: set[int] = set()
    invalid: set[int] = set()
    for m in _CITE_RE.finditer(body):
        for part in re.split(r"\s*,\s*", m.group(1)):
            if re.search(r"[–-]", part):
                a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
                nums = range(min(a, b), max(a, b) + 1)
            else:
                nums = [int(part)]
            for n in nums:
                (cited if 1 <= n <= n_sources else invalid).add(n)
    return {
        "n_citations": len(_CITE_RE.findall(body)),
        "cited_sources": sorted(cited),
        "invalid_citations": sorted(invalid),
        "uncited_sources": sorted(set(range(1, n_sources + 1)) - cited),
        "valid": not invalid,
    }
