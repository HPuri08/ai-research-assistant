"""The multi-agent research workflow (LangGraph).

    plan ─► search ─► select ─► approve ─┬─► analyze_paper (× N, parallel) ─┐
   (Planner) (tools)  (Researcher  (human  └─► check_code    (× N, parallel) ─┴─► compare ─► critique ─► write_review ─► verify
                       agent)     in loop)    (GitHub agent)                    (tools)    (Critical      (Literature      │
                                                                                            Reviewer)      Review agent) ◄──┘ fix invalid citations

Design rule: LLMs make judgment calls (planning, selection, extraction, critique, writing);
everything that can be deterministic (search fusion, comparison tables, plots, reference lists,
citation checks) is plain code behind MCP tools. That keeps the system cheaper, testable and
much harder to hallucinate in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from research_assistant.agents import prompts
from research_assistant.agents.llm import message_text
from research_assistant.agents.mcp_client import ResearchTools, ToolCallError
from research_assistant.agents.schemas import Critique, PaperSelection, ResearchPlan
from research_assistant.analysis import check_citations, neutralize_citations
from research_assistant.config import Settings, get_settings
from research_assistant.models import CodeReport, PaperAnalysis

log = logging.getLogger(__name__)


class ResearchState(TypedDict, total=False):
    # inputs
    question: str
    max_papers: int
    year_from: int | None
    require_approval: bool
    # intermediate
    plan: dict
    candidates: list[dict]
    selection: dict
    selected: list[dict]
    analyses: Annotated[list[dict], operator.add]
    grounding: Annotated[list[dict], operator.add]
    code_reports: Annotated[list[dict], operator.add]
    comparison: dict
    result_groups: list[dict]
    figures: list[dict]
    critique: dict
    references: dict
    revisions: int
    # outputs
    draft: str  # the writer's own text, before the table, figures and references are added
    review: str
    citation_check: dict
    metrics: dict
    events: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]


def event(node: str, message: str) -> dict:
    return {"node": node, "message": message, "ts": datetime.now(UTC).isoformat(timespec="seconds")}


ASPECT_QUERIES = {
    "method": "proposed method architecture algorithm how it works",
    "data": "datasets benchmarks experimental setup evaluation metrics baselines",
    "results": "results table accuracy improvement compared to baselines outperforms",
    "limits": "limitations future work drawbacks fails assumptions computational cost",
}


class ResearchWorkflow:
    def __init__(self, tools: ResearchTools, llm: BaseChatModel, fast_llm: BaseChatModel | None = None,
                 settings: Settings | None = None):
        self.tools = tools
        self.llm = llm
        self.fast_llm = fast_llm or llm
        self.settings = settings or get_settings()
        # paper_id -> set once analyze_paper has ingested the paper. check_code waits for it, so the
        # GitHub tool can read the text around the paper's links ("our code is available at").
        self._ingested: dict[str, asyncio.Event] = {}

    # ------------------------------------------------------------------ planner
    async def plan(self, state: ResearchState) -> dict:
        planner = self.llm.with_structured_output(ResearchPlan)
        plan: ResearchPlan = await planner.ainvoke([
            SystemMessage(prompts.PLANNER),
            HumanMessage(f"Research question: {state['question']}\nCurrent year: {datetime.now().year}"),
        ])
        if state.get("year_from"):
            plan.year_from = state["year_from"]
        plan.search_queries = plan.search_queries[:5]
        return {"plan": plan.model_dump(), "revisions": 0,
                "events": [event("planner", "Search plan: " + "; ".join(plan.search_queries))]}

    # ------------------------------------------------------------------ search (deterministic)
    async def search(self, state: ResearchState) -> dict:
        plan = state["plan"]
        calls = [
            self.tools.call("paper_search", "search_papers",
                            {"query": q, "max_results": 12, "year_from": plan.get("year_from")})
            for q in plan["search_queries"]
        ]
        results = await asyncio.gather(*calls, return_exceptions=True)
        pool: dict[str, dict] = {}
        errors = []
        for query, res in zip(plan["search_queries"], results, strict=True):
            if isinstance(res, Exception):
                errors.append(f"search '{query}': {res}")
                continue
            errors += [f"search '{query}': {e}" for e in res.get("errors", [])]
            for p in res["papers"]:
                entry = pool.setdefault(p["paper_id"], {**p, "hits": 0, "best_score": 0.0})
                entry["hits"] += 1
                entry["best_score"] = max(entry["best_score"], p.get("relevance_score", 0.0))
        candidates = sorted(pool.values(), key=lambda p: (p["hits"], p["best_score"]), reverse=True)
        candidates = candidates[: self.settings.max_candidates]
        return {"candidates": candidates, "errors": errors,
                "events": [event("search", f"{len(candidates)} unique candidate papers from {len(calls)} queries")]}

    # ------------------------------------------------------------------ Researcher agent
    async def select(self, state: ResearchState) -> dict:
        max_papers = state.get("max_papers") or self.settings.max_papers
        candidates = state["candidates"]
        if not candidates:
            return {"selected": [], "errors": ["No candidate papers found"],
                    "events": [event("researcher", "No candidates to select from")]}

        tools = (await self.tools.langchain_tools("paper_search", ["search_papers", "get_paper"])
                 + await self.tools.langchain_tools("citation_tool", ["get_citing_papers", "get_references"]))
        agent = create_agent(
            self.llm, tools, system_prompt=prompts.RESEARCHER.format(max_papers=max_papers),
            response_format=ToolStrategy(PaperSelection), name="researcher",
        )
        listing = [
            {"paper_id": c["paper_id"], "title": c["title"], "year": c["year"], "venue": c.get("venue"),
             "citations": c.get("citation_count"), "abstract": (c.get("abstract") or "")[:300]}
            for c in candidates
        ]
        plan = state["plan"]
        msg = (
            f"Research question: {state['question']}\n"
            f"Sub-questions: {json.dumps(plan['sub_questions'])}\n"
            f"Inclusion criteria: {json.dumps(plan['inclusion_criteria'])}\n\n"
            f"Candidates ({len(listing)}):\n{json.dumps(listing, ensure_ascii=False)}"
        )
        result = await agent.ainvoke({"messages": [HumanMessage(msg)]}, config={"recursion_limit": 24})
        selection: PaperSelection = result["structured_response"]
        n_tool_calls = sum(1 for m in result["messages"] if isinstance(m, ToolMessage)) - 1  # minus output tool

        selected, errors = await self._resolve_papers([p.paper_id for p in selection.papers], max_papers)
        if not selected:  # model returned unusable ids: fall back to the top-ranked candidates
            errors.append("Researcher returned no valid paper ids; using top search results")
            selected, more = await self._resolve_papers([c["paper_id"] for c in candidates], max_papers)
            errors += more
        roles = {p.paper_id: p.model_dump() for p in selection.papers}
        for p in selected:
            p["selection"] = roles.get(p["paper_id"], {})
        return {
            "selection": selection.model_dump(), "selected": selected, "errors": errors,
            "events": [event("researcher", f"Selected {len(selected)} papers after {max(n_tool_calls, 0)} extra tool calls: "
                             + "; ".join(p["title"][:60] for p in selected))],
        }

    async def _resolve_papers(self, paper_ids: list[str], limit: int) -> tuple[list[dict], list[str]]:
        ids = list(dict.fromkeys(paper_ids))[:limit]
        results = await asyncio.gather(*[self.tools.call("paper_search", "get_paper", {"paper_id": pid}) for pid in ids],
                                       return_exceptions=True)
        papers, errors = [], []
        for pid, res in zip(ids, results, strict=True):
            if isinstance(res, Exception):
                errors.append(f"get_paper {pid}: {res}")
            else:
                papers.append(res)
        return papers, errors

    # ------------------------------------------------------------------ human in the loop
    async def approve(self, state: ResearchState) -> dict:
        if not state.get("require_approval"):
            return {}
        decision = interrupt({
            "type": "approve_papers",
            "selected": [{"paper_id": p["paper_id"], "title": p["title"], "year": p.get("year"),
                          "reason": p.get("selection", {}).get("reason")} for p in state["selected"]],
            "candidates": [{"paper_id": c["paper_id"], "title": c["title"], "year": c.get("year"),
                            "citation_count": c.get("citation_count")} for c in state["candidates"]],
        })
        wanted = list(dict.fromkeys((decision or {}).get("paper_ids") or []))
        if not wanted:
            return {"events": [event("human", "Approved the selection unchanged")]}
        known = {p["paper_id"]: p for p in state["selected"]}
        new, errors = await self._resolve_papers([pid for pid in wanted if pid not in known], len(wanted))
        known |= {p["paper_id"]: p for p in new}
        selected = [known[pid] for pid in wanted if pid in known]
        return {"selected": selected, "errors": errors,
                "events": [event("human", f"Adjusted the selection to {len(selected)} papers")]}

    def dispatch(self, state: ResearchState) -> list[Send] | str:
        if not state.get("selected"):
            return "compare"
        sends = []
        for paper in state["selected"]:
            self._ingested.setdefault(paper["paper_id"], asyncio.Event())
            sends.append(Send("analyze_paper", {"paper": paper, "question": state["question"]}))
            sends.append(Send("check_code", {"paper": paper}))
        return sends

    # ------------------------------------------------------------------ Paper Analysis agent
    async def analyze_paper(self, payload: dict) -> dict:
        paper, pid = payload["paper"], payload["paper"]["paper_id"]
        errors, status, passages, equations = [], "abstract_only", [], []
        try:
            args = {"paper_id": pid}
            if not pid.startswith("arxiv:") and paper.get("pdf_url"):
                args["pdf_url"] = paper["pdf_url"]
            try:
                ingest = await self.tools.call("paper_reader", "ingest_paper", args)
            finally:  # success or not: check_code must not wait any longer
                if pid in self._ingested:
                    self._ingested[pid].set()
            status = ingest["status"]
            hits = await asyncio.gather(*[
                self.tools.call("paper_reader", "search_paper", {"query": q, "paper_ids": [pid], "k": 4})
                for q in ASPECT_QUERIES.values()
            ])
            seen = set()
            for h in hits:
                for passage in h["passages"]:
                    if passage["chunk_index"] not in seen:
                        seen.add(passage["chunk_index"])
                        passages.append(passage)
            passages.sort(key=lambda p: p["chunk_index"])  # restore reading order
            equations = (await self.tools.call("paper_reader", "get_equations", {"paper_id": pid, "max_equations": 10}))["equations"]
        except ToolCallError as exc:
            errors.append(f"reading {pid}: {exc}")

        context = self._analysis_context(paper, passages, equations, status)
        try:
            extractor = self.fast_llm.with_structured_output(PaperAnalysis)
            analysis: PaperAnalysis = await extractor.ainvoke([
                SystemMessage(prompts.ANALYST),
                HumanMessage(f"Review question (for focus): {payload['question']}\n\n{context}"),
            ])
        except Exception as exc:
            return {"errors": errors + [f"analysis of {pid} failed: {exc}"],
                    "events": [event("analyst", f"Failed to analyse {paper['title'][:60]}")]}

        analysis.paper_id, analysis.title, analysis.evidence_level = pid, paper["title"], status
        analysis.results = analysis.results[:8]
        grounding = []
        try:
            saved = await self.tools.call("comparison_tool", "save_paper_analysis", {"analysis": analysis.model_dump()})
            if saved.get("grounding"):
                grounding.append(saved["grounding"])
        except ToolCallError as exc:
            errors.append(f"saving analysis {pid}: {exc}")
        msg = f"Analysed '{paper['title'][:60]}' ({status}, {len(passages)} passages, {len(analysis.results)} results)"
        return {"analyses": [analysis.model_dump()], "grounding": grounding, "errors": errors,
                "events": [event("analyst", msg)]}

    @staticmethod
    def _analysis_context(paper: dict, passages: list[dict], equations: list[dict], status: str, max_chars: int = 14000) -> str:
        parts = [
            f"paper_id: {paper['paper_id']}\nTitle: {paper['title']}\nYear: {paper.get('year')}\n"
            f"Venue: {paper.get('venue')}\nEvidence available: {status}\n\nAbstract:\n{paper.get('abstract', '')}"
        ]
        if equations:
            parts.append("Equations (LaTeX, with the sentence that introduces them):\n" + "\n".join(
                f"- {e['latex']}   [context: {e.get('context', '')[:160]}]" for e in equations))
        used = sum(len(p) for p in parts)
        excerpts = []
        for p in passages:
            block = f"[{p['section']}] {p['text']}"
            if used + len(block) > max_chars:
                break
            excerpts.append(block)
            used += len(block)
        if excerpts:
            parts.append("Excerpts from the full text:\n" + "\n\n".join(excerpts))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ GitHub (reproducibility) agent
    async def check_code(self, payload: dict) -> dict:
        paper = payload["paper"]
        pid = paper["paper_id"]
        if pid in self._ingested:
            try:
                await asyncio.wait_for(self._ingested[pid].wait(), timeout=180)
            except TimeoutError:
                log.warning("paper %s not ingested after 180 s; checking code without its text", pid)
        try:
            found = await self.tools.call("github_tool", "find_code_for_paper", {
                "title": paper["title"], "arxiv_id": paper.get("arxiv_id"), "paper_id": pid,
                "known_links": paper.get("code_links") or [],
            })
            candidates = found["candidates"]
            if not candidates:
                report = CodeReport(paper_id=pid, code_available=False, confidence="none",
                                    evidence="No candidate repositories found on GitHub.")
                path = "no candidates"
            elif candidates[0]["evidence"] == "paper_link" and candidates[0].get("own_code"):
                # Cheap path: the paper presents this link as its own code ("our code is available at"),
                # no LLM judgment needed. Links to tools or baselines the paper used go to the agent.
                top = candidates[0]
                health = await self._repo_health(top["repo"], paper)
                report = CodeReport(
                    paper_id=pid, code_available=True, official_repo=(health or {}).get("repo") or top["repo"],
                    confidence="high", evidence=f"The paper presents this repository as its code: \"…{top.get('context', '')[-100:]}\"",
                    reproducibility_score=health["reproducibility_score"] if health else None,
                    notes=health_notes(health) if health else ["Repository health could not be checked (GitHub API error)."],
                    other_implementations=[c["repo"] for c in candidates[1:4]],
                )
                path = "paper link"
            else:
                report = await self._github_agent(paper, candidates)
                path = "agent verification"
        except Exception as exc:
            log.warning("code check failed for %s: %s", pid, exc)
            return {"code_reports": [CodeReport(paper_id=pid, code_available=False, confidence="none",
                                                evidence=f"Code check failed: {exc}").model_dump()],
                    "errors": [f"code check {pid}: {exc}"]}
        status = f"{report.official_repo} ({report.confidence})" if report.code_available else "no official code found"
        return {"code_reports": [report.model_dump()],
                "events": [event("github_agent", f"{paper['title'][:50]}: {status} via {path}")]}

    async def _github_agent(self, paper: dict, candidates: list[dict]) -> CodeReport:
        tools = await self.tools.langchain_tools("github_tool", ["read_repo_readme", "get_repo_health"])
        agent = create_agent(self.fast_llm, tools, system_prompt=prompts.GITHUB_AGENT,
                             response_format=ToolStrategy(CodeReport), name="github_agent")
        msg = (f"Paper: {paper['title']}\npaper_id: {paper['paper_id']}\narXiv id: {paper.get('arxiv_id')}\n"
               f"Authors: {', '.join(paper.get('authors', [])[:8])}\n\nCandidates:\n{json.dumps(candidates, indent=1)}")
        result = await agent.ainvoke({"messages": [HumanMessage(msg)]}, config={"recursion_limit": 12})
        report: CodeReport = result["structured_response"]
        report.paper_id = paper["paper_id"]
        if report.official_repo:
            health = await self._repo_health(report.official_repo, paper)
            if report.confidence == "high" and not high_confidence_ok(report.official_repo, candidates, health, paper):
                report.confidence = "medium"
                report.notes.append("Confidence lowered to medium: the paper doesn't present this repo as its code, "
                                    "and it isn't verified as the authors' own (README cites the paper + author owner).")
            if health:
                report.official_repo = health["repo"]  # current name, if the repo moved
                if report.reproducibility_score is None:
                    report.reproducibility_score = health["reproducibility_score"]
        return report

    async def _repo_health(self, repo: str, paper: dict) -> dict | None:
        """Repo health, or None if the check failed: the repo found is still worth reporting."""
        try:
            return await self.tools.call("github_tool", "get_repo_health", {
                "repo": repo, "arxiv_id": paper.get("arxiv_id"), "title": paper["title"]})
        except Exception as exc:
            log.warning("repo health check failed for %s: %s", repo, exc)
            return None

    # ------------------------------------------------------------------ comparison + plots (deterministic)
    async def compare(self, state: ResearchState) -> dict:
        analysed = {a["paper_id"] for a in state.get("analyses", [])}
        ids = [p["paper_id"] for p in state.get("selected", []) if p["paper_id"] in analysed]
        if not ids:
            return {"comparison": {}, "result_groups": [], "figures": [],
                    "events": [event("compare", "Nothing to compare")]}
        code = {r["paper_id"]: r["code_available"] for r in state.get("code_reports", [])}
        comparison = await self.tools.call("comparison_tool", "compare_papers", {"paper_ids": ids, "code_available": code})
        groups = (await self.tools.call("comparison_tool", "get_comparable_results", {"paper_ids": ids}))["groups"]

        figures = []
        for g in groups[:3]:
            try:
                figures.append(await self.tools.call("plot_tool", "plot_results",
                                                     {"dataset": g["dataset"], "metric": g["metric"], "paper_ids": ids}))
            except ToolCallError as exc:
                log.info("plot failed: %s", exc)
        try:
            figures.append(await self.tools.call("plot_tool", "plot_publication_timeline", {"paper_ids": ids}))
        except ToolCallError:
            pass
        for i, f in enumerate(figures, 1):
            f["number"] = i
            f["filename"] = Path(f["path"]).name
        return {"comparison": comparison, "result_groups": groups, "figures": figures,
                "events": [event("compare", f"{len(groups)} like-for-like result groups, {len(figures)} figures")]}

    # ------------------------------------------------------------------ Critical Reviewer agent
    async def critique(self, state: ResearchState) -> dict:
        if not state.get("analyses"):
            return {"critique": {}, "events": [event("critic", "No analyses to critique")]}
        reviewer = self.llm.with_structured_output(Critique)
        critique: Critique = await reviewer.ainvoke([
            SystemMessage(prompts.CRITIC),
            HumanMessage(
                f"Research question: {state['question']}\n\n"
                f"Paper analyses:\n{json.dumps([compact_analysis(a) for a in state['analyses']], ensure_ascii=False)}\n\n"
                f"Methodology comparison:\n{state['comparison'].get('markdown_table', '')}\n\n"
                f"Like-for-like results:\n{json.dumps(state.get('result_groups', []))}\n\n"
                f"Code reports:\n{json.dumps(state.get('code_reports', []))}\n\n"
                f"Evidence grounding of extracted numbers:\n{json.dumps(state.get('grounding', []))}"
            ),
        ])
        return {"critique": critique.model_dump(),
                "events": [event("critic", f"{len(critique.research_gaps)} research gaps, "
                                           f"{len(critique.methodological_concerns)} methodological concerns")]}

    # ------------------------------------------------------------------ Literature Review agent
    async def write_review(self, state: ResearchState) -> dict:
        papers = state.get("selected", [])
        ids = [p["paper_id"] for p in papers]
        number = {pid: i for i, pid in enumerate(ids, 1)}
        out: dict[str, Any] = {"revisions": state.get("revisions", 0) + (1 if state.get("review") else 0)}

        references = state.get("references")
        if not references:
            try:
                references = await self.tools.call("citation_tool", "format_references", {"paper_ids": ids})
            except ToolCallError as exc:
                references = {"markdown": "\n".join(f"[{i}] {p['title']} ({p.get('year')})" for i, p in enumerate(papers, 1)),
                              "bibtex": ""}
                out["errors"] = [f"format_references: {exc}"]
            out["references"] = references

        def renumber(obj: Any) -> Any:
            return to_source_numbers(obj, number)

        sources = "\n".join(f"[{number[p['paper_id']]}] {p['title']} ({p.get('year')}) — {p.get('venue') or 'arXiv'}"
                            for p in papers)
        figures = "\n".join(f"Figure {f['number']}: {f.get('caption', '')}" for f in state.get("figures", [])) or "none"
        analyses = renumber([compact_analysis(a) for a in state.get("analyses", [])])
        code = renumber([{k: r[k] for k in ("paper_id", "code_available", "official_repo", "confidence",
                                            "reproducibility_score", "notes")} for r in state.get("code_reports", [])])
        prompt = (
            f"Research question: {state['question']}\n"
            f"Sub-questions to answer: {json.dumps(state['plan']['sub_questions'])}\n\n"
            f"SOURCES (cite only these numbers):\n{sources}\n\n"
            f"PAPER ANALYSES:\n{json.dumps(analyses, ensure_ascii=False)}\n\n"
            f"LIKE-FOR-LIKE RESULT GROUPS:\n{json.dumps(renumber(state.get('result_groups', [])))}\n\n"
            f"FIGURES available:\n{figures}\n\n"
            f"CODE / REPRODUCIBILITY:\n{json.dumps(code)}\n\n"
            f"CRITICAL REVIEW:\n{json.dumps(renumber(state.get('critique', {})), ensure_ascii=False)}"
        )
        check = state.get("citation_check")
        if state.get("review") and check and not check.get("valid", True):
            prompt += (f"\n\nYour previous draft cited sources that do not exist: {check['invalid_citations']}. "
                       f"There are only {len(ids)} sources. Rewrite the review using only [1]-[{len(ids)}].")

        response = await self.llm.ainvoke([SystemMessage(prompts.WRITER), HumanMessage(prompt)])
        draft = re.sub(r"\n#+\s*References\b.*", "", message_text(response), flags=re.S | re.I).strip()  # we add our own
        review = self._assemble(draft, state, references["markdown"])
        out |= {"draft": draft, "review": review,
                "events": [event("writer", f"Wrote review draft ({len(review.split())} words)")]}
        return out

    @staticmethod
    def _assemble(draft: str, state: ResearchState, references_md: str) -> str:
        """Insert the generated comparison table, figures and reference list into the writer's draft."""
        table = state.get("comparison", {}).get("markdown_table", "")
        if "[[COMPARISON_TABLE]]" in draft:
            draft = draft.replace("[[COMPARISON_TABLE]]", table)
        elif table:
            draft = re.sub(r"(## Methodology Comparison[^\n]*\n)", lambda m: m.group(1) + "\n" + table + "\n\n", draft, count=1) \
                if "## Methodology Comparison" in draft else draft + "\n\n## Methodology Comparison\n\n" + table
        figures = {f["number"]: f for f in state.get("figures", [])}

        def figure(m: re.Match) -> str:
            f = figures.get(int(m.group(1)))
            return f"![Figure {f['number']}: {f.get('caption', '')}](plots/{f['filename']})" if f else ""

        draft = re.sub(r"\[\[FIGURE:\s*(\d+)\]\]", figure, draft)
        title = f"# Literature Review: {state['question']}\n\n"
        return f"{title}{draft}\n\n## References\n\n{references_md}\n"

    # ------------------------------------------------------------------ verification (deterministic)
    async def verify(self, state: ResearchState) -> dict:
        n = len(state.get("selected", []))
        # Check only what the writer wrote: that is what a rewrite can fix. The table, figures and
        # references are generated from data and inserted afterwards by _assemble.
        check = check_citations(state.get("draft") or state["review"], n)
        grounding = [g for g in state.get("grounding", []) if g.get("grounding_rate") is not None]
        total = sum(g["n_results"] for g in grounding)
        metrics = {
            "n_papers": n,
            "n_analysed": len(state.get("analyses", [])),
            "n_full_text": sum(1 for a in state.get("analyses", []) if a.get("evidence_level") == "full_text"),
            "n_with_code": sum(1 for r in state.get("code_reports", []) if r.get("code_available")),
            "evidence_grounding_rate": round(sum(g["n_grounded"] for g in grounding) / total, 3) if total else None,
            "citation_validity": check["valid"],
            "citation_coverage": round(len(check["cited_sources"]) / n, 3) if n else None,
            "review_words": len(state["review"].split()),
            "revisions": state.get("revisions", 0),
        }
        msg = f"Citations valid: {check['valid']}, sources cited: {len(check['cited_sources'])}/{n}"
        if not check["valid"]:
            msg += f", invalid: {check['invalid_citations']}"
        return {"citation_check": check, "metrics": metrics, "events": [event("verify", msg)]}

    def after_verify(self, state: ResearchState) -> str:
        if not state["citation_check"]["valid"] and state.get("revisions", 0) < self.settings.max_review_revisions:
            return "write_review"
        return END

    # ------------------------------------------------------------------ graph
    def build(self, checkpointer=None):
        g = StateGraph(ResearchState)
        g.add_node("plan", self.plan)
        g.add_node("search", self.search)
        g.add_node("select", self.select)
        g.add_node("approve", self.approve)
        g.add_node("analyze_paper", self.analyze_paper)
        g.add_node("check_code", self.check_code)
        g.add_node("compare", self.compare)
        g.add_node("critique", self.critique)
        g.add_node("write_review", self.write_review)
        g.add_node("verify", self.verify)

        g.add_edge(START, "plan")
        g.add_edge("plan", "search")
        g.add_edge("search", "select")
        g.add_edge("select", "approve")
        g.add_conditional_edges("approve", self.dispatch, ["analyze_paper", "check_code", "compare"])
        g.add_edge("analyze_paper", "compare")
        g.add_edge("check_code", "compare")
        g.add_edge("compare", "critique")
        g.add_edge("critique", "write_review")
        g.add_edge("write_review", "verify")
        g.add_conditional_edges("verify", self.after_verify, ["write_review", END])
        return g.compile(checkpointer=checkpointer or InMemorySaver())


def to_source_numbers(obj: Any, number: dict[str, int]) -> Any:
    """Replace paper ids with their source number [n] in every string of obj, so the LLM cites consistently.

    Bracketed numbers already in the text are the analysed papers' own references ("Environment in [23]");
    they are rewritten first so the LLM never sees them as citations to copy.
    """
    if isinstance(obj, dict):
        return {k: to_source_numbers(v, number) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_source_numbers(v, number) for v in obj]
    if not isinstance(obj, str):
        return obj
    text = neutralize_citations(obj)
    for pid, n in sorted(number.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(pid, f"[{n}]")
    return text


def compact_analysis(a: dict) -> dict:
    """Analysis without the bulky evidence quotes, for downstream prompts."""
    out = {k: v for k, v in a.items() if k != "results"}
    out["results"] = [{k: r[k] for k in ("dataset", "metric", "value", "method", "is_proposed_method")} for r in a.get("results", [])]
    return out


def high_confidence_ok(repo: str, candidates: list[dict], health: dict | None, paper: dict) -> bool:
    """'high' needs hard evidence: the paper links the repo (and not as a tool it used), or the README
    cites the paper AND the owner is one of the authors. Re-implementations also cite the paper."""
    cand = next((c for c in candidates if c["repo"].lower() == repo.lower()), None)
    if cand and cand["evidence"] == "paper_link" and cand.get("own_code") is not False:
        return True
    if not (health and health.get("readme_mentions_paper")):
        return False
    owner = repo.split("/")[0].lower()
    names = {w.lower() for a in paper.get("authors", []) for w in re.findall(r"[A-Za-z]+", a) if len(w) >= 4}
    return any(n in owner for n in names)


def health_notes(health: dict) -> list[str]:
    notes = []
    notes.append("Has a dependency file" if health.get("has_dependency_file") else "No requirements/environment file")
    if health.get("mentions_pretrained_weights"):
        notes.append("README mentions pretrained weights/checkpoints")
    if not health.get("license"):
        notes.append("No license")
    if health.get("archived"):
        notes.append("Repository is archived")
    notes.append(f"{health.get('stars', 0)} stars, last push {str(health.get('last_push', '?'))[:10]}")
    return notes
