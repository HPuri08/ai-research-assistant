"""Unit tests for clients, parsing and deterministic analysis logic."""

from datetime import UTC, datetime

from conftest import LORA_ENTRY, PREFIX_ENTRY, arxiv_feed, make_latex_bundle, make_pdf

from research_assistant.analysis import (
    check_citations,
    comparable_results,
    evidence_grounding,
    neutralize_citations,
    normalize_metric,
    quote_support,
)
from research_assistant.clients.arxiv import build_search_query, parse_feed, unpack_latex_bundle
from research_assistant.clients.github import parse_repo, score_repo
from research_assistant.models import ExtractedResult, PaperAnalysis, clean_arxiv_id
from research_assistant.parsing.chunking import chunk_sections
from research_assistant.parsing.latex import extract_equations
from research_assistant.parsing.pdf import parse_pdf


def test_clean_arxiv_id():
    assert clean_arxiv_id("http://arxiv.org/abs/2106.09685v2") == "2106.09685"
    assert clean_arxiv_id("arxiv:2106.09685") == "2106.09685"
    assert clean_arxiv_id("hep-th/9901001v1") == "hep-th/9901001"


def test_build_search_query():
    assert build_search_query("How does LoRA compare to adapters?") == "all:LoRA AND all:compare AND all:adapters"
    assert build_search_query('"low-rank adaptation" LLM') == 'all:"low-rank adaptation" AND all:LLM'
    assert build_search_query("ti:transformer AND cat:cs.CL") == "ti:transformer AND cat:cs.CL"


def test_parse_arxiv_feed_extracts_code_links():
    papers = parse_feed(arxiv_feed(LORA_ENTRY, PREFIX_ENTRY))
    assert [p.paper_id for p in papers] == ["arxiv:2106.09685", "arxiv:2101.00190"]
    lora = papers[0]
    assert lora.year == 2021 and lora.authors[0] == "Edward J. Hu"
    assert lora.code_links == ["https://github.com/microsoft/LoRA"]
    assert lora.pdf_url.startswith("https://")


def test_pdf_sections_drop_references():
    sections, n_pages, raw = parse_pdf(make_pdf())
    titles = [s.title for s in sections]
    assert n_pages == 2
    assert "1 Introduction" in titles and "3 Experiments" in titles and "4 Conclusion" in titles
    assert not any("Vaswani" in s.text for s in sections), "references must be dropped"
    assert "github.com/microsoft/LoRA" in raw


def test_latex_equations_with_input_and_comments():
    files = unpack_latex_bundle(make_latex_bundle())
    assert set(files) == {"main.tex", "sections/appendix.tex"}
    eqs = extract_equations(files)
    assert eqs[0].latex == "h = W_0 x + \\Delta W x = W_0 x + B A x"
    assert eqs[0].label == "eq:lora" and eqs[0].section == "Method"
    assert "low-rank decomposition" in eqs[0].context
    assert any("\\frac{\\alpha}{r}" in e.latex for e in eqs), "\\input files must be inlined"
    assert not any(e.latex == "x" for e in eqs)


def test_unpack_rejects_pdf_payload():
    assert unpack_latex_bundle(b"%PDF-1.5 ...") == {}


def test_chunking_respects_sections():
    sections, _, _ = parse_pdf(make_pdf())
    chunks = chunk_sections(sections, chunk_size=200, overlap=40)
    assert chunks and all(len(c["text"]) <= 260 for c in chunks)
    assert {c["section"] for c in chunks} <= {s.title for s in sections}


def test_repo_score_is_explainable():
    score, breakdown = score_repo(
        stars=11000, license="MIT", last_push="2026-09-01T00:00:00Z", archived=False,
        has_dependency_file=True, has_dockerfile=False, readme_mentions_paper=True,
        mentions_pretrained_weights=True, readme_length=3000, now=datetime(2026, 11, 1, tzinfo=UTC),
    )
    assert score == sum(breakdown.values()) == 95
    assert parse_repo("https://github.com/microsoft/LoRA/tree/main") == "microsoft/LoRA"


def _analysis(pid, results, datasets=("GLUE",)):
    return PaperAnalysis(
        paper_id=pid, title=pid, problem="p", approach_category="low-rank", methodology="m",
        key_contributions=["c"], datasets=list(datasets), results=results,
    )


def _r(dataset, metric, value, proposed=True, evidence="x"):
    return ExtractedResult(dataset=dataset, metric=metric, value=value, method="M", is_proposed_method=proposed,
                           evidence=evidence)


def test_comparable_results_groups_and_ranks():
    a = _analysis("p1", [_r("MNLI", "Accuracy (%)", 87.5), _r("MNLI", "acc", 88.0), _r("MNLI", "accuracy", 90, proposed=False)])
    b = _analysis("p2", [_r("mnli", "accuracy", 86.0), _r("WikiText", "perplexity", 20.0)])
    c = _analysis("p3", [_r("WikiText-103", "perplexity", 18.0)])
    groups = comparable_results([a, b, c])
    assert len(groups) == 1  # WikiText vs WikiText-103 are different benchmarks
    g = groups[0]
    assert normalize_metric("Accuracy (%)") == "accuracy"
    assert [e["paper_id"] for e in g["entries"]] == ["p1", "p2"]
    assert g["entries"][0]["value"] == 88.0  # best proposed-method number, baseline ignored


def test_lower_is_better_ranking():
    a = _analysis("p1", [_r("WikiText-103", "Perplexity", 20.0)])
    b = _analysis("p2", [_r("wikitext103", "ppl", 18.0)])
    g = comparable_results([a, b])[0]
    assert g["higher_is_better"] is False
    assert g["entries"][0]["paper_id"] == "p2"


def test_evidence_grounding_flags_invented_quotes():
    text = "LoRA achieves an accuracy of 87.5 on MNLI with RoBERTa base, compared with 87.6 for full fine-tuning."
    good = _r("MNLI", "accuracy", 87.5, evidence="LoRA achieves an accuracy of 87.5 on MNLI")
    bad = _r("SST-2", "accuracy", 95.1, evidence="our method sets a new state of the art on SST-2")
    report = evidence_grounding(_analysis("p", [good, bad]), text)
    assert report["n_grounded"] == 1 and report["grounding_rate"] == 0.5
    assert report["ungrounded"][0]["dataset"] == "SST-2"
    assert quote_support("achieves an accuracy of 87.5 on MNLI with RoBERTa large", text) > 0.6


def test_check_citations():
    md = "LoRA [1] and prefix tuning [2, 3] differ; see also [2-4] and [9].\n\n## References\n[1] x\n[12] y"
    report = check_citations(md, n_sources=4)
    assert report["invalid_citations"] == [9]
    assert report["cited_sources"] == [1, 2, 3, 4]
    assert report["valid"] is False
    assert check_citations("Only [1].", 2)["uncited_sources"] == [2]


def test_neutralize_citations():
    assert neutralize_citations("Environment in [23], see [4, 5] and [2-3]") == \
        "Environment in (ref. 23), see (ref. 4, 5) and (ref. 2-3)"
    assert neutralize_citations("[[FIGURE:1]] and [x] stay") == "[[FIGURE:1]] and [x] stay"
    assert check_citations(neutralize_citations("Uses the setup in [23]."), 3)["valid"]


def test_shared_datasets_match_across_spellings():
    from research_assistant.analysis import build_comparison
    a = _analysis("p1", [], datasets=["GLUE (MNLI)"])
    b = _analysis("p2", [], datasets=["glue mnli"])
    assert build_comparison([a, b])["shared_datasets"] == {"GLUE (MNLI)": ["p1", "p2"]}
