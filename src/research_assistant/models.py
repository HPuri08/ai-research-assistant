"""Data models shared by the MCP servers and the agents.

The analysis models double as LLM structured-output schemas, so every field has a
description: the model reads them as instructions.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Papers
# ---------------------------------------------------------------------------

ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?|([a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?")


class Paper(BaseModel):
    """A paper as returned by the search tools. `paper_id` is the canonical key everywhere."""

    paper_id: str = Field(description="Canonical id: 'arxiv:<id>' when on arXiv, else 's2:<id>'")
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    venue: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    s2_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    influential_citation_count: int | None = None
    categories: list[str] = Field(default_factory=list)
    code_links: list[str] = Field(default_factory=list, description="Code URLs mentioned by the paper")
    sources: list[Literal["arxiv", "semantic_scholar"]] = Field(default_factory=list)

    def short_citation(self) -> str:
        first = self.authors[0].split()[-1] if self.authors else "Anon."
        etal = " et al." if len(self.authors) > 1 else ""
        return f"{first}{etal} ({self.year or 'n.d.'})"


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def clean_arxiv_id(raw: str) -> str:
    """'http://arxiv.org/abs/2106.09685v2' -> '2106.09685'."""
    raw = raw.strip().removeprefix("arxiv:").removeprefix("arXiv:")
    m = ARXIV_ID_RE.search(raw)
    if not m:
        return raw
    return m.group(1) or m.group(3)


def make_paper_id(arxiv_id: str | None = None, s2_id: str | None = None) -> str:
    if arxiv_id:
        return f"arxiv:{clean_arxiv_id(arxiv_id)}"
    if s2_id:
        return f"s2:{s2_id}"
    raise ValueError("Need an arXiv id or Semantic Scholar id")


def safe_filename(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)


# ---------------------------------------------------------------------------
# Parsed paper content (paper_reader)
# ---------------------------------------------------------------------------


class Equation(BaseModel):
    latex: str
    label: str | None = None
    context: str = Field("", description="Sentence(s) right before the equation")
    section: str | None = None


class Section(BaseModel):
    title: str
    text: str


class ParsedPaper(BaseModel):
    paper_id: str
    title: str = ""
    status: Literal["full_text", "abstract_only"] = "full_text"
    sections: list[Section] = Field(default_factory=list)
    equations: list[Equation] = Field(default_factory=list)
    code_links: list[str] = Field(default_factory=list)
    n_pages: int | None = None
    source: Literal["pdf", "latex+pdf", "abstract"] = "pdf"

    def full_text(self) -> str:
        return "\n\n".join(f"## {s.title}\n{s.text}" for s in self.sections)


# ---------------------------------------------------------------------------
# Paper analysis (LLM structured output, stored by comparison_tool)
# ---------------------------------------------------------------------------


class ExtractedResult(BaseModel):
    dataset: str = Field(description="Benchmark/dataset name exactly as in the paper, e.g. 'GLUE (MNLI)'")
    metric: str = Field(description="Metric name, e.g. 'accuracy', 'F1', 'BLEU', 'perplexity'")
    value: float = Field(description="Numeric value as reported (percentages as 0-100 numbers)")
    method: str = Field(description="Which method/model variant this number is for")
    is_proposed_method: bool = Field(description="True if this is the paper's own method, False for a baseline")
    higher_is_better: bool = Field(True, description="False for metrics like perplexity, error, latency")
    evidence: str = Field(
        description="Short verbatim quote (<= 30 words) from the provided excerpts that supports this number"
    )


class PaperAnalysis(BaseModel):
    paper_id: str
    title: str
    problem: str = Field(description="The problem the paper addresses, 1-2 sentences")
    approach_category: str = Field(
        description="Short label for the family of approach, e.g. 'sparse attention', 'low-rank adaptation'"
    )
    methodology: str = Field(description="How the method works, 3-6 sentences, technical")
    key_contributions: list[str] = Field(description="2-5 concrete contributions")
    key_equations: list[str] = Field(
        default_factory=list, description="Up to 3 central equations in LaTeX, copied from the provided equations"
    )
    datasets: list[str] = Field(default_factory=list, description="Datasets/benchmarks used for evaluation")
    metrics: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list, description="Methods compared against")
    results: list[ExtractedResult] = Field(default_factory=list, description="Headline quantitative results")
    compute: str | None = Field(None, description="Compute/hardware/training cost if reported")
    limitations: list[str] = Field(
        default_factory=list, description="Limitations stated by the authors or evident from the setup"
    )
    evidence_level: Literal["full_text", "abstract_only"] = "full_text"


# ---------------------------------------------------------------------------
# GitHub / reproducibility
# ---------------------------------------------------------------------------


class RepoHealth(BaseModel):
    repo: str
    url: str
    stars: int = 0
    forks: int = 0
    open_issues: int = 0
    license: str | None = None
    last_push: str | None = None
    archived: bool = False
    has_dependency_file: bool = False
    has_dockerfile: bool = False
    readme_mentions_paper: bool = False
    mentions_pretrained_weights: bool = False
    reproducibility_score: int = Field(0, description="0-100 heuristic score")
    score_breakdown: dict[str, int] = Field(default_factory=dict)


class CodeReport(BaseModel):
    """Output of the GitHub (reproducibility) agent for one paper."""

    paper_id: str
    code_available: bool
    official_repo: str | None = Field(None, description="'owner/name' of the official implementation, if found")
    confidence: Literal["high", "medium", "low", "none"] = "none"
    evidence: str = Field("", description="Why this repo is (or is not) the official implementation")
    reproducibility_score: int | None = None
    notes: list[str] = Field(default_factory=list, description="Concrete reproducibility observations")
    other_implementations: list[str] = Field(default_factory=list)
