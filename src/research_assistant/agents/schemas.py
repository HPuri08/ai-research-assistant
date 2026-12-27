"""Structured-output schemas for the agents (PaperAnalysis and CodeReport live in models.py)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    """Plan for investigating a research question."""

    restated_question: str = Field(description="The research question, made precise")
    sub_questions: list[str] = Field(description="3-5 sub-questions the review must answer")
    search_queries: list[str] = Field(
        description="3-5 keyword queries (3-8 words each) for academic search engines. Each targets ONE "
        "main approach, worded like its original paper's title; one query targets a survey of the field. "
        "Never put several method names in one query."
    )
    inclusion_criteria: list[str] = Field(description="What makes a paper relevant")
    year_from: int | None = Field(None, description="Earliest publication year worth including, if the topic implies one")


class SelectedPaper(BaseModel):
    paper_id: str = Field(description="Exact paper_id from the candidates or a tool result")
    role: Literal["seminal", "state_of_the_art", "recent_advance", "survey", "alternative_approach", "critique"] = Field(
        description="Why this paper belongs in the review"
    )
    reason: str = Field(description="One sentence on its relevance to the question")


class PaperSelection(BaseModel):
    """Final list of papers to analyse in depth."""

    papers: list[SelectedPaper] = Field(description="Selected papers, most important first")
    coverage_notes: str = Field(description="Which sub-questions are covered well and which are thin")


class ResearchGap(BaseModel):
    gap: str = Field(description="A specific open problem, phrased concretely")
    evidence: str = Field(description="What in the analysed papers shows this gap (cite paper ids)")
    paper_ids: list[str] = Field(default_factory=list)
    suggested_direction: str = Field(description="A concrete research direction that would address it")


class PaperLimitation(BaseModel):
    paper_id: str
    limitation: str
    severity: Literal["minor", "moderate", "major"]


class Critique(BaseModel):
    """Critical review across all analysed papers."""

    research_gaps: list[ResearchGap] = Field(description="3-6 research gaps")
    limitations: list[PaperLimitation] = Field(description="Most important limitations of individual papers")
    contradictions: list[str] = Field(
        default_factory=list, description="Places where papers disagree or report inconsistent results"
    )
    methodological_concerns: list[str] = Field(
        default_factory=list, description="e.g. non-comparable baselines, missing ablations, small benchmarks"
    )
    reproducibility_summary: str = Field(description="2-3 sentences on code availability and reproducibility")
    future_directions: list[str] = Field(description="3-5 promising directions")
