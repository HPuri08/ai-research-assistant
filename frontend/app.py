"""Streamlit UI for the AI Research Assistant. Talks only to the FastAPI backend.

Run: streamlit run frontend/app.py   (API_URL defaults to http://127.0.0.1:8000)

Pages (top navigation, st.navigation)
  New research   /          question, examples and options; how it works; recent reviews
  Research       /research  the open job (?job=<id>, shareable):
                   progress  pipeline stepper, progress bar and live activity log (polls only while active)
                   approval  editable table: tick the papers to analyse, then approve
                   results   tabs: Review · Ask · Papers · Compare · Code · Gaps · Plan & run · Export
  History        /history   searchable, filterable table of every job; click a row to open it
Dialogs
  paper details  opened from a row of the Papers tab or a source in the Review tab
"""

from __future__ import annotations

import base64
import json
import os
import re
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

# 127.0.0.1 rather than localhost: on Windows "localhost" tries IPv6 first, which adds ~2 s per request.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="AI Research Assistant", page_icon="📚", layout="wide")

API_DOWN_HELP = f"""**Cannot reach the backend API at `{API_URL}`.**

The UI only displays results; the work happens in the API. Make sure it is running in its own terminal
and that the terminal stays open:

```
ra-api
```

If it is running, check that terminal for an error. The API also needs the MCP servers (`ra-servers` in another
terminal), or set `MCP_IN_PROCESS=true` in `.env` to run everything inside the API process.
Then refresh this page. Finished results are saved to disk and are still there after a restart."""

# (event node, label, icon). Order = pipeline order; analyst and github_agent run in parallel.
STAGES = [
    ("planner", "Plan", "🧭"), ("search", "Search", "🔎"), ("researcher", "Select", "📚"), ("human", "Approve", "🙋"),
    ("analyst", "Analyse", "🔬"), ("github_agent", "Code", "🐙"), ("compare", "Compare", "📊"),
    ("critic", "Critique", "🧐"), ("writer", "Write", "✍️"), ("verify", "Verify", "✅"),
]
NODE_LABELS = {
    "planner": "🧭 Planner", "search": "🔎 Search", "researcher": "📚 Researcher", "human": "🙋 You",
    "analyst": "🔬 Paper Analysis", "github_agent": "🐙 GitHub", "compare": "📊 Compare",
    "critic": "🧐 Critical Reviewer", "writer": "✍️ Literature Review", "verify": "✅ Verify",
}
STATUS_STYLE = {  # status -> (label, badge colour, icon)
    "queued": ("Queued", "gray", "🕒"), "running": ("Running", "blue", "⏳"),
    "awaiting_approval": ("Waiting for your approval", "orange", "🙋"),
    "done": ("Done", "green", "✅"), "failed": ("Failed", "red", "❌"),
}
STEP_STYLE = {  # stepper state -> (badge colour, material icon)
    "done": ("green", ":material/check:"), "active": ("blue", ":material/progress_activity:"),
    "pending": ("gray", ":material/radio_button_unchecked:"), "skipped": ("gray", ":material/skip_next:"),
    "failed": ("red", ":material/error:"),
}
SEVERITY = {"major": "🔴 major", "moderate": "🟠 moderate", "minor": "🟡 minor"}
CHAT_STARTERS = [
    "What are the key differences between these approaches?",
    "Which paper has the strongest evidence, and why?",
    "What datasets and hyperparameters did [1] use?",
    "Suggest a first experiment for the biggest research gap.",
]
TOOL_LABELS = {"search_full_text": "Searched the full text", "read_section": "Read a section",
               "get_equations": "Read the equations", "get_paper_analysis": "Checked the analysis"}
EXAMPLES = {
    "PEFT for LLMs": "How do parameter-efficient fine-tuning methods for LLMs compare in accuracy and memory cost?",
    "RAG evaluation": "What are the main approaches to retrieval-augmented generation and how are they evaluated?",
    "LLM hallucination": "Which methods reduce hallucination in large language models, and how well do they work?",
    "Diffusion for time series": "How effective are diffusion models for time-series forecasting compared to transformers?",
}
CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")
FIGURE_RE = re.compile(r"!\[([^\]]*)\]\(plots/(plot_[a-f0-9]{12}\.png)\)")


# ====================================================================== API access
def api(method: str, path: str, **kwargs):
    """Call the API. Shows a helpful message instead of a traceback when it is down or the job is gone."""
    try:
        resp = httpx.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
    except httpx.TransportError:
        st.error(API_DOWN_HELP)
        st.stop()
    if resp.status_code == 404 and path.startswith("/research/"):
        st.warning("This job is not known to the API. Jobs that had not finished are lost when the API restarts. "
                   "Start a new one on the New research page.")
        st.session_state.pop("job_id", None)
        st.query_params.clear()
        st.stop()
    if resp.status_code >= 400:
        st.error(f"API error {resp.status_code} on {path}: {resp.text[:500]}")
        st.stop()
    return resp.json() if "json" in resp.headers.get("content-type", "") else resp.text


@st.cache_data(show_spinner=False)
def plot_bytes(filename: str) -> bytes | None:
    """Fetch figures server-side: the browser can't reach the API's internal Docker hostname."""
    try:
        resp = httpx.get(f"{API_URL}/plots/{filename}", timeout=30)
        return resp.content if resp.status_code == 200 else None
    except httpx.HTTPError:
        return None


@st.cache_data(show_spinner=False, max_entries=20)
def fetch_result(job_id: str) -> dict:
    """A finished result never changes, so fetch it once rather than on every click."""
    resp = httpx.get(f"{API_URL}/research/{job_id}/result", timeout=30)
    resp.raise_for_status()
    return resp.json()


def chat_call(method: str, path: str, **kwargs) -> tuple[dict | None, str | None]:
    """Like api(), but returns (data, error) instead of stopping the page, so one failed question
    doesn't blank the other tabs."""
    try:
        resp = httpx.request(method, f"{API_URL}{path}", **kwargs)
    except httpx.TimeoutException:
        return None, "The answer took too long. Try a narrower question."
    except httpx.TransportError:
        return None, f"Cannot reach the backend API at `{API_URL}`. Is `ra-api` still running?"
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        if resp.status_code == 404 and method == "GET":
            detail = "This API version has no chat endpoint yet. Restart `ra-api` to load it."
        return None, str(detail)[:1500]
    return resp.json(), None


def voice_chat(job_id: str, question: str) -> Iterator[dict]:
    """Events of a voice-mode answer as they arrive. Problems come as an "error" event."""
    try:
        with httpx.stream("POST", f"{API_URL}/research/{job_id}/chat/voice", json={"message": question}, timeout=300) as resp:
            if resp.status_code >= 400:
                resp.read()
                detail = resp.json().get("detail") if "json" in resp.headers.get("content-type", "") else resp.text
                yield {"type": "error", "detail": str(detail)[:1500]}
                return
            for line in resp.iter_lines():
                if line:
                    yield json.loads(line)
    except httpx.TimeoutException:
        yield {"type": "error", "detail": "The answer took too long. Try a narrower question."}
    except httpx.TransportError:
        yield {"type": "error", "detail": f"The connection to the backend API at `{API_URL}` was lost. Is `ra-api` running?"}


def list_jobs() -> list[dict] | None:
    try:
        return httpx.get(f"{API_URL}/research", timeout=10).json()
    except (httpx.HTTPError, ValueError):
        return None


# ====================================================================== small helpers
def paper_url(paper_id: str) -> str:
    if paper_id.startswith("arxiv:"):
        return f"https://arxiv.org/abs/{paper_id.removeprefix('arxiv:')}"
    return f"https://www.semanticscholar.org/paper/{paper_id.removeprefix('s2:')}"


def cited_numbers(citation: str) -> set[int]:
    """'1, 3' / '2-4' (the inside of [...]) -> {1, 3} / {2, 3, 4}."""
    nums: set[int] = set()
    for part in re.split(r"\s*,\s*", citation):
        bounds = re.split(r"\s*[–-]\s*", part)
        a, b = int(bounds[0]), int(bounds[-1])
        nums.update(range(min(a, b), max(a, b) + 1))
    return nums


def short(text: str | None, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def is_live(status: dict) -> bool:
    """Active jobs are polled. Right after an approval the API may still report the pause for a moment."""
    return status["status"] in ("queued", "running") or (
        status["status"] == "awaiting_approval" and st.session_state.get(f"approved_{status['job_id']}", False))


@dataclass
class Ctx:
    """A finished result plus the lookups every tab needs."""

    result: dict
    papers: list[dict]
    number: dict[str, int]
    analyses: dict[str, dict]
    grounding: dict[str, dict]
    code: dict[str, dict]

    @classmethod
    def build(cls, result: dict) -> Ctx:
        papers = result.get("selected") or []
        return cls(
            result=result, papers=papers,
            number={p["paper_id"]: i for i, p in enumerate(papers, 1)},
            analyses={a["paper_id"]: a for a in result.get("analyses") or []},
            grounding={g["paper_id"]: g for g in result.get("grounding") or []},
            code={r["paper_id"]: r for r in result.get("code_reports") or []},
        )

    def title(self, paper_id: str, n: int = 60) -> str:
        p = next((p for p in self.papers if p["paper_id"] == paper_id), None)
        return short(p["title"], n) if p else paper_id

    def with_numbers(self, text: str) -> str:
        """Replace paper ids in LLM text (e.g. 'arxiv:2106.09685') with their citation number [n]."""
        for pid, n in sorted(self.number.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(pid, f"[{n}]")
        return text


# ====================================================================== navigation helpers
# The Page objects (NEW_PAGE, JOB_PAGE, HISTORY_PAGE) are created at the bottom of this file, before any page runs.
def open_job_page(job_id: str) -> None:
    st.session_state.job_id = job_id
    st.switch_page(JOB_PAGE, query_params={"job": job_id})


def use_example() -> None:
    if choice := st.session_state.get("example"):
        st.session_state.question = EXAMPLES[choice]
    st.session_state.example = None


# ====================================================================== page: new research
HOW_IT_WORKS = [
    ("🔎", "Find", "Plans searches, queries arXiv and Semantic Scholar, and picks the papers that matter."),
    ("🔬", "Read", "Reads each paper and extracts methods, equations and results, each backed by a quote."),
    ("🐙", "Check code", "Finds the official GitHub repository and scores how reproducible it is."),
    ("✍️", "Write", "Compares approaches, finds research gaps and writes a review with checked citations."),
]


def new_research_page() -> None:
    # "Ask again" on the Research page leaves the question here. A plain key, not the widget's: Streamlit drops
    # a widget's state when you leave the page it lives on.
    if draft := st.session_state.pop("draft_question", None):
        st.session_state.question = draft

    st.title("📚 AI Research Assistant")
    st.markdown("Ask a research question. A team of agents finds the right papers, reads them in full, checks their "
                "code and writes a **cited literature review** whose numbers and references are verified.")
    with st.container(border=True):
        st.text_area(
            "Research question", key="question", height=110,
            placeholder="e.g. How do parameter-efficient fine-tuning methods for LLMs compare in accuracy and memory cost?",
        )
        st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
        papers, recency, approve = st.columns(3, gap="large")
        max_papers = papers.slider("Papers to analyse", 2, 12, 6,
                                   help="More papers = a broader review, but slower and costlier.")
        with recency:
            recent = st.toggle("Only recent papers")
            year_from = st.number_input("From year", 1990, 2100, 2020) if recent else None
        approval = approve.toggle("Let me approve the paper list first", value=True,
                                  help="Pause after paper selection so you can add or remove papers before analysis.")
        question = (st.session_state.get("question") or "").strip()
        if st.button("Start research", type="primary", icon=":material/rocket_launch:",
                     disabled=len(question) < 10, help="At least 10 characters"):
            job = api("POST", "/research", json={"question": question, "max_papers": max_papers,
                                                  "year_from": year_from, "require_approval": approval})
            open_job_page(job["job_id"])

    st.subheader("How it works")
    for col, (icon, title, text) in zip(st.columns(4), HOW_IT_WORKS, strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"### {icon}\n**{title}**")
            st.caption(text)

    jobs = list_jobs()
    if jobs is None:
        st.error(API_DOWN_HELP)
        return
    done = [j for j in jobs if j["status"] == "done"][:4]
    if done:
        title, more = st.columns([4, 1], vertical_alignment="bottom")
        title.subheader("Recent reviews")
        more.page_link(HISTORY_PAGE, label="All research", icon=":material/arrow_forward:")
        for col, j in zip(st.columns(4), done, strict=False):
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{short(j['question'], 90)}**")
                st.caption(j["created_at"][:10])
                if st.button("Open", key=f"open_{j['job_id']}", icon=":material/arrow_forward:"):
                    open_job_page(j["job_id"])


# ====================================================================== page: history
def history_page() -> None:
    st.header("History")
    jobs = list_jobs()
    if jobs is None:
        st.error(API_DOWN_HELP)
        return
    if not jobs:
        st.info("No research yet.", icon=":material/history:")
        st.page_link(NEW_PAGE, label="Start your first research", icon=":material/add_circle:")
        return

    search, filters = st.columns([3, 2], vertical_alignment="bottom")
    query = search.text_input("Filter by question", placeholder="Filter by question", icon=":material/search:",
                              label_visibility="collapsed")
    present = [s for s in STATUS_STYLE if any(j["status"] == s for j in jobs)]
    wanted = filters.pills("Status", present, selection_mode="multi", key="history_status",
                           format_func=lambda s: f"{STATUS_STYLE[s][2]} {STATUS_STYLE[s][0]}", label_visibility="collapsed")
    shown = [j for j in jobs if query.lower() in j["question"].lower() and (not wanted or j["status"] in wanted)]
    if not shown:
        st.info("No research matches the filter.")
        return
    st.caption(f"{len(shown)} of {len(jobs)} · click a row to open it")
    current = st.session_state.get("job_id")
    table = pd.DataFrame([{
        "status": f"{STATUS_STYLE.get(j['status'], ('', '', '•'))[2]} {STATUS_STYLE.get(j['status'], (j['status'],))[0]}",
        "question": ("● " if j["job_id"] == current else "") + j["question"],
        "started": pd.to_datetime(j["created_at"], utc=True, errors="coerce"),
        "job": j["job_id"],
    } for j in shown])
    event = st.dataframe(
        table, key="history_table", on_select="rerun", selection_mode="single-row", hide_index=True, width="stretch",
        column_config={
            "status": st.column_config.TextColumn("Status", width="medium"),
            "question": st.column_config.TextColumn("Question", width="large", help="● the research that is open now"),
            "started": st.column_config.DatetimeColumn("Started (UTC)", format="D MMM YYYY, HH:mm"),
            "job": st.column_config.TextColumn("Job", width="small"),
        },
    )
    if event.selection.rows:
        open_job_page(shown[event.selection.rows[0]]["job_id"])


# ====================================================================== progress
def pipeline_state(events: list[dict], status: str) -> tuple[dict[str, str], float, str]:
    """Work out each stage's state from the event log. Returns (states, progress 0-1, caption)."""
    order = [node for node, _, _ in STAGES]
    counts = Counter(ev["node"] for ev in events)
    reached = max((order.index(ev["node"]) for ev in events if ev["node"] in order), default=-1)
    n_papers = 0
    for ev in events:
        if m := re.search(r"(?:Selected|selection to) (\d+) papers", ev["message"]):
            n_papers = int(m.group(1))

    states: dict[str, str] = {}
    for i, node in enumerate(order):
        if node in ("analyst", "github_agent"):  # parallel per-paper work: finished once compare has run
            done = counts["compare"] > 0
        else:
            done = counts[node] > 0
        if done:
            states[node] = "done"
        elif node == "human" and reached > i:
            states[node] = "skipped"  # approval was not requested
        else:
            states[node] = "pending"

    if status == "awaiting_approval":
        states["human"] = "active"
    elif status in ("queued", "running", "failed"):
        first = next((n for n in order if states[n] == "pending"), None)
        if first:
            mark = "failed" if status == "failed" else "active"
            states[first] = mark
            if first in ("analyst", "github_agent"):
                states["analyst"] = states["github_agent"] = mark

    finished = sum(1 for s in states.values() if s in ("done", "skipped"))
    caption = "Done" if status == "done" else "Starting…"
    if states["analyst"] == "active" and n_papers:
        partial = (min(counts["analyst"], n_papers) + min(counts["github_agent"], n_papers)) / (2 * n_papers)
        finished += 2 * partial
        caption = f"Analysed {counts['analyst']}/{n_papers} papers · code checked {counts['github_agent']}/{n_papers}"
    elif status == "awaiting_approval":
        caption = "Waiting for you to approve the paper list"
    elif events and status in ("queued", "running"):
        active = next((label for node, label, _ in STAGES if states[node] == "active"), None)
        caption = f"{active}…" if active else "Finishing…"
    return states, min(finished / len(STAGES), 1.0), caption


def job_header(status: dict, actions: bool = True) -> None:
    label, color, icon = STATUS_STYLE.get(status["status"], (status["status"], "gray", "•"))
    events = status.get("events") or []
    left, right = st.columns([6, 1], vertical_alignment="bottom")
    with left:
        st.subheader(status["question"])
        with st.container(horizontal=True, gap="small"):
            st.badge(label, icon=icon, color=color)
            if events:
                end = parse_ts(events[-1]["ts"]) if status["status"] in ("done", "failed") else datetime.now(UTC)
                st.badge(fmt_duration((end - parse_ts(events[0]["ts"])).total_seconds()),
                         icon=":material/schedule:", color="gray")
            st.badge(f"job {status['job_id']}", icon=":material/tag:", color="gray")
    if actions and right.button("Ask again", icon=":material/edit:", width="stretch",
                                help="Open this question on the New research page to run it again with different options."):
        st.session_state.draft_question = status["question"]
        st.switch_page(NEW_PAGE)


def render_progress(status: dict) -> None:
    events = status.get("events") or []
    states, fraction, caption = pipeline_state(events, status["status"])
    with st.container(horizontal=True, gap="small"):
        for node, label, _ in STAGES:
            color, icon = STEP_STYLE[states[node]]
            st.badge(label, icon=icon, color=color, help=states[node])
    live = status["status"] in ("queued", "running", "awaiting_approval")
    if live:
        st.progress(fraction, text=caption)
    with st.expander(f"Activity log · {len(events)} events", expanded=live, icon=":material/list_alt:"):
        with st.container(height=300 if len(events) > 8 else "content"):
            for ev in reversed(events) if live else events:  # newest first while it is running
                st.markdown(f"`{ev['ts'][11:19]}` **{NODE_LABELS.get(ev['node'], ev['node'])}** — {ev['message']}")
            if not events:
                st.caption("Waiting for the first step…")


@st.fragment(run_every=2)
def live_progress(job_id: str) -> None:
    """Re-runs on its own every 2 s while the job is active; a full rerun takes over when it stops."""
    status = api("GET", f"/research/{job_id}")
    if not is_live(status):
        st.rerun()
    job_header(status, actions=False)  # no page switch from inside a polling fragment
    render_progress(status)


# ====================================================================== approval
def approval_view(job_id: str, request: dict) -> None:
    picks = {p["paper_id"]: p for p in request["selected"]}
    cites = {c["paper_id"]: c.get("citation_count") for c in request["candidates"]}
    rows = [{"include": True, "pick": "⭐", "title": p["title"], "year": p.get("year"),
             "citations": cites.get(p["paper_id"]), "reason": p.get("reason") or "", "link": paper_url(p["paper_id"]),
             "paper_id": p["paper_id"]} for p in request["selected"]]
    rows += [{"include": False, "pick": "", "title": c["title"], "year": c.get("year"), "citations": c.get("citation_count"),
              "reason": "", "link": paper_url(c["paper_id"]), "paper_id": c["paper_id"]}
             for c in request["candidates"] if c["paper_id"] not in picks]

    st.info(f"The Researcher agent picked **{len(picks)} papers** (⭐) from {len(request['candidates'])} candidates. "
            "Tick or untick papers, then approve to start the in-depth analysis.", icon="🙋")
    key = f"approve_{job_id}"
    edited = st.data_editor(
        pd.DataFrame(rows), key=key, hide_index=True, width="stretch", height=420,
        disabled=["pick", "title", "year", "citations", "reason", "link"],
        column_order=["include", "pick", "title", "year", "citations", "reason", "link"],
        column_config={
            "include": st.column_config.CheckboxColumn("Analyse", width="small"),
            "pick": st.column_config.TextColumn("Agent", width="small", help="Chosen by the Researcher agent"),
            "title": st.column_config.TextColumn("Title", width="large"),
            "year": st.column_config.NumberColumn("Year", format="%d", width="small"),
            "citations": st.column_config.NumberColumn("Citations", width="small"),
            "reason": st.column_config.TextColumn("Why the agent chose it", width="large"),
            "link": st.column_config.LinkColumn("Link", display_text="Open", width="small"),
        },
    )
    chosen = edited.loc[edited["include"], "paper_id"].tolist()
    unchanged = chosen == list(picks)
    st.caption("Papers are cited as [1], [2], … in the order shown: the agent's picks first, then the ones you add.")
    if not chosen:
        st.warning("Select at least one paper.")
    elif len(chosen) > 12:
        st.warning(f"{len(chosen)} papers is a lot: each one adds reading time and LLM cost.")
    with st.container(horizontal=True):
        if st.button(f"Approve {len(chosen)} papers and continue", type="primary", icon=":material/check:",
                     disabled=not chosen):
            # An empty list tells the API "approved unchanged", which reads better in the activity log.
            api("POST", f"/research/{job_id}/approve", json={"paper_ids": [] if unchanged else chosen})
            st.session_state[f"approved_{job_id}"] = True
            st.session_state.pop(key, None)
            st.toast("Approved. Analysis is starting.", icon="🔬")
            st.rerun()
        if not unchanged and st.button("Reset to the agent's picks", icon=":material/undo:"):
            st.session_state.pop(key, None)
            st.rerun()


# ====================================================================== results
def metrics_row(ctx: Ctx) -> None:
    m = ctx.result.get("metrics") or {}
    check = ctx.result.get("citation_check") or {}
    rate = m.get("evidence_grounding_rate")
    cols = st.columns(6)
    cols[0].metric("Papers analysed", f"{m.get('n_analysed', 0)}/{m.get('n_papers', 0)}", border=True)
    cols[1].metric("Full text read", f"{m.get('n_full_text', 0)}/{m.get('n_analysed', 0)}", border=True,
                   help="The rest were analysed from their abstract only (no PDF available).")
    cols[2].metric("Official code", f"{m.get('n_with_code', 0)}/{m.get('n_papers', 0)}", border=True)
    cols[3].metric("Evidence grounding", f"{rate:.0%}" if rate is not None else "–", border=True,
                   help="Share of extracted numbers whose supporting quote was found in the paper text.")
    invalid = check.get("invalid_citations") or []
    cols[4].metric("Citations", "Valid" if m.get("citation_validity") else f"{len(invalid)} invalid", border=True,
                   help=f"{(m.get('citation_coverage') or 0):.0%} of sources are cited."
                        + (f" Invalid numbers: {invalid}" if invalid else ""))
    revisions = m.get("revisions", 0)
    cols[5].metric("Review", f"{m.get('review_words', 0):,} words", border=True,
                   delta=f"{revisions} rewrite{'s' if revisions != 1 else ''}" if revisions else None, delta_color="off")


def render_review_text(text: str) -> None:
    """Markdown with the review's figure links replaced by the actual images."""
    parts = FIGURE_RE.split(text)
    for i in range(0, len(parts), 3):
        if parts[i].strip():
            st.markdown(parts[i])
        if i + 2 < len(parts) and (png := plot_bytes(parts[i + 2])):
            st.image(png, caption=parts[i + 1])


def review_tab(ctx: Ctx) -> None:
    review = ctx.result.get("review") or ""
    if not review:
        st.info("No review was written.")
        return
    body = re.split(r"\n#+\s*References\s*\n", review, maxsplit=1)[0]
    sections = [(s.split("\n", 1)[0].strip(), "## " + s) for s in re.split(r"(?m)^## ", review)[1:]]
    check = ctx.result.get("citation_check") or {}

    main, side = st.columns([3, 1], gap="large")
    with side:
        mode = st.segmented_control("Reading mode", ["Full", "Section", "By source"], default="Full",
                                    key="review_mode", help="Read the whole review, one section, or every passage "
                                                            "that cites a particular paper.") or "Full"
        if mode == "Section" and sections:
            section = st.radio("Section", range(len(sections)), format_func=lambda i: sections[i][0], key="review_section")
        if mode == "By source" and ctx.papers:
            source = st.radio("Source", list(ctx.number.values()), key="review_source",
                              format_func=lambda n: f"[{n}] {short(ctx.papers[n - 1]['title'], 45)}")
        st.markdown("**Sources**")
        st.caption("Click a source to see its details.")
        uncited = set(check.get("uncited_sources") or [])
        for p in ctx.papers:
            n = ctx.number[p["paper_id"]]
            note = " · *not cited*" if n in uncited else ""
            st.button(f"**[{n}]** {short(p['title'], 70)} ({p.get('year') or 'n.d.'}){note}", key=f"source_{n}",
                      type="tertiary", on_click=open_paper, args=(p["paper_id"],))
        if check.get("invalid_citations"):
            st.warning(f"The review cites numbers that are not sources: {check['invalid_citations']}.")

    with main:
        if mode == "Section" and sections:
            render_review_text(sections[section][1])
        elif mode == "By source" and ctx.papers:
            hits = [para for para in re.split(r"\n\s*\n", body)
                    if any(source in cited_numbers(m.group(1)) for m in CITE_RE.finditer(para))]
            st.caption(f"{len(hits)} passage{'s' if len(hits) != 1 else ''} citing [{source}] "
                       f"{ctx.papers[source - 1]['title']}")

            def mark(m: re.Match) -> str:
                return f"**:blue[{m.group(0)}]**" if source in cited_numbers(m.group(1)) else m.group(0)

            for para in hits:
                with st.container(border=True):
                    st.markdown(CITE_RE.sub(mark, FIGURE_RE.sub("", para)))
        else:
            render_review_text(review)


def papers_tab(ctx: Ctx) -> None:
    if not ctx.papers:
        st.info("No papers were selected.")
        return
    left, right = st.columns([2, 3], vertical_alignment="bottom")
    query = left.text_input("Filter papers", placeholder="Search titles, methods, datasets…", icon=":material/search:")
    categories = sorted({a.get("approach_category", "") for a in ctx.analyses.values()} - {""})
    wanted = right.pills("Approach", categories, selection_mode="multi", key="paper_categories")

    rows = []
    for p in ctx.papers:
        pid, a = p["paper_id"], ctx.analyses.get(p["paper_id"], {})
        haystack = " ".join([p["title"], a.get("methodology", ""), " ".join(a.get("datasets", []))]).lower()
        if (query and query.lower() not in haystack) or (wanted and a.get("approach_category") not in wanted):
            continue
        g, r = ctx.grounding.get(pid) or {}, ctx.code.get(pid) or {}
        rows.append({
            "#": ctx.number[pid], "title": p["title"], "year": p.get("year"),
            "approach": a.get("approach_category", "–"), "role": (p.get("selection") or {}).get("role", "–"),
            "citations": p.get("citation_count"),
            "evidence": {"full_text": "📄 full text", "abstract_only": "📝 abstract"}.get(a.get("evidence_level"), "⚠️ not analysed"),
            "grounding": round(100 * g["grounding_rate"]) if g.get("grounding_rate") is not None else None,
            "code": f"✅ {r['official_repo']}" if r.get("code_available") and r.get("official_repo") else "❌",
            "paper_id": pid,
        })
    if not rows:
        st.info("No paper matches the filter.")
        return
    table = pd.DataFrame(rows)
    st.session_state.papers_table_ids = [r["paper_id"] for r in rows]
    st.dataframe(
        table, key=f"papers_table_{st.session_state.get('papers_table_n', 0)}", on_select=open_selected_paper,
        selection_mode="single-row", hide_index=True, width="stretch",
        column_order=["#", "title", "year", "approach", "role", "citations", "evidence", "grounding", "code"],
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "title": st.column_config.TextColumn("Title", width="large"),
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "approach": "Approach", "role": "Role", "citations": "Citations", "evidence": "Read from", "code": "Code",
            "grounding": st.column_config.ProgressColumn(
                "Grounding", min_value=0, max_value=100, format="%d%%",
                help="Share of this paper's extracted numbers whose quote was found in the paper."),
        },
    )
    st.caption("Click a row to see that paper's analysis.")

    candidates = ctx.result.get("candidates") or []
    if candidates:
        with st.expander(f"All {len(candidates)} search candidates", icon=":material/manage_search:"):
            st.dataframe(
                pd.DataFrame([{"selected": c["paper_id"] in ctx.number, "title": c["title"], "year": c.get("year"),
                               "citations": c.get("citation_count"), "hits": c.get("hits"),
                               "score": c.get("best_score"), "link": paper_url(c["paper_id"])} for c in candidates]),
                hide_index=True, width="stretch",
                column_config={
                    "selected": st.column_config.CheckboxColumn("Selected", width="small"),
                    "title": st.column_config.TextColumn("Title", width="large"),
                    "year": st.column_config.NumberColumn("Year", format="%d"),
                    "hits": st.column_config.NumberColumn("Queries", help="How many search queries found it"),
                    "score": st.column_config.NumberColumn("Search score", format="%.4f"),
                    "link": st.column_config.LinkColumn("Link", display_text="Open"),
                },
            )


def open_paper(paper_id: str) -> None:
    st.session_state.open_paper = paper_id  # results_view opens the dialog on this run


def open_selected_paper() -> None:
    """on_select of the Papers table. The table then gets a new key, so no row stays selected and the same
    row can be clicked again."""
    n = st.session_state.get("papers_table_n", 0)
    rows = st.session_state[f"papers_table_{n}"]["selection"]["rows"]
    ids = st.session_state.get("papers_table_ids") or []
    if rows and rows[0] < len(ids):
        open_paper(ids[rows[0]])
        st.session_state.papers_table_n = n + 1


@st.dialog("Paper details", width="large", icon=":material/description:")
def paper_dialog(ctx: Ctx, pid: str) -> None:
    paper_detail(ctx, pid)


def paper_detail(ctx: Ctx, pid: str) -> None:
    p = next(p for p in ctx.papers if p["paper_id"] == pid)
    a, g, r = ctx.analyses.get(pid), ctx.grounding.get(pid) or {}, ctx.code.get(pid) or {}
    selection = p.get("selection") or {}
    with st.container():
        st.markdown(f"### [{ctx.number[pid]}] {p['title']}")
        authors = ", ".join(p.get("authors", [])[:6]) + (" et al." if len(p.get("authors", [])) > 6 else "")
        st.caption(f"{authors} · {p.get('venue') or 'arXiv'} · {p.get('year') or 'n.d.'} · "
                   f"{p.get('citation_count') or 0} citations")
        with st.container(horizontal=True, gap="small"):
            if selection.get("role"):
                st.badge(selection["role"].replace("_", " "), icon=":material/star:", color="violet")
            if a:
                st.badge(a["approach_category"], icon=":material/category:", color="blue")
                full = a.get("evidence_level") == "full_text"
                st.badge("full text" if full else "abstract only", icon=":material/description:",
                         color="green" if full else "orange")
            if g.get("grounding_rate") is not None:
                st.badge(f"{g['n_grounded']}/{g['n_results']} numbers grounded", icon=":material/fact_check:",
                         color="green" if g["grounding_rate"] >= 0.8 else "orange")
        if selection.get("reason"):
            st.markdown(f"*Why it was selected:* {selection['reason']}")
        with st.container(horizontal=True, gap="small"):
            st.link_button("Paper", p.get("url") or paper_url(pid), icon=":material/open_in_new:")
            if p.get("pdf_url"):
                st.link_button("PDF", p["pdf_url"], icon=":material/picture_as_pdf:")
            if r.get("official_repo"):
                st.link_button(r["official_repo"], f"https://github.com/{r['official_repo']}", icon=":material/code:")

        if not a:
            st.warning("This paper could not be analysed. See the warnings in the Plan & run tab.")
            return
        if a.get("evidence_level") == "abstract_only":
            st.warning("Analysed from the abstract only (the full text was not available), so treat the details "
                       "below with care.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown(f"**Problem**\n\n{a['problem']}\n\n**Method**\n\n{a['methodology']}")
            if a.get("key_contributions"):
                st.markdown("**Key contributions**\n" + "\n".join(f"- {c}" for c in a["key_contributions"]))
        with right:
            for label, key in (("Datasets", "datasets"), ("Metrics", "metrics"), ("Baselines", "baselines")):
                if a.get(key):
                    st.markdown(f"**{label}:** " + ", ".join(a[key]))
            if a.get("compute"):
                st.markdown(f"**Compute:** {a['compute']}")
            if a.get("limitations"):
                st.markdown("**Limitations**\n" + "\n".join(f"- {x}" for x in a["limitations"]))
        if a.get("key_equations"):
            with st.expander(f"Key equations ({len(a['key_equations'])})", icon=":material/function:"):
                for eq in a["key_equations"]:
                    st.latex(eq)
        if a.get("results"):
            weak = {(u["dataset"], u["metric"], u["value"]) for u in g.get("ungrounded") or []}
            df = pd.DataFrame(a["results"])
            df.insert(0, "quote found", [("⚠️" if (x["dataset"], x["metric"], x["value"]) in weak else "✅")
                                         if g else "–" for x in a["results"]])
            st.markdown("**Extracted results**")
            st.dataframe(df, hide_index=True, width="stretch",
                         column_order=["quote found", "dataset", "metric", "value", "method", "is_proposed_method",
                                       "evidence"],
                         column_config={
                             "quote found": st.column_config.TextColumn(
                                 "Quote", width="small", help="✅ the evidence quote appears in the paper text; "
                                                              "⚠️ it could not be found (possible hallucination)"),
                             "is_proposed_method": st.column_config.CheckboxColumn("Proposed", width="small"),
                             "evidence": st.column_config.TextColumn("Evidence quote", width="large"),
                         })


def compare_tab(ctx: Ctx) -> None:
    comparison = ctx.result.get("comparison") or {}
    rows = comparison.get("rows") or []
    if not rows:
        st.info("No comparison available.")
        return
    st.markdown("#### Methodology matrix")
    st.dataframe(
        pd.DataFrame([{"#": ctx.number.get(r["paper_id"]), "paper": r["title"], "approach": r["approach_category"],
                       "datasets": r["datasets"], "metrics": r["metrics"], "baselines": r["baselines"],
                       "compute": r.get("compute"), "code": r.get("code_available")} for r in rows]),
        hide_index=True, width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "paper": st.column_config.TextColumn("Paper", width="large"),
            "datasets": st.column_config.ListColumn("Datasets"), "metrics": st.column_config.ListColumn("Metrics"),
            "baselines": st.column_config.ListColumn("Baselines"),
            "code": st.column_config.CheckboxColumn("Code"),
        },
    )
    families, shared = comparison.get("approach_categories") or {}, comparison.get("shared_datasets") or {}
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Approach families")
        for family, pids in sorted(families.items(), key=lambda kv: -len(kv[1])):
            st.markdown(f"**{family}** — " + ", ".join(f"[{ctx.number.get(pid, '?')}]" for pid in pids))
    with right:
        st.markdown("#### Shared benchmarks")
        if shared:
            for dataset, pids in shared.items():
                st.markdown(f"**{dataset}** — used by " + ", ".join(f"[{ctx.number.get(pid, '?')}]" for pid in pids))
        else:
            st.caption("No dataset is used by more than one paper.")

    st.markdown("#### Results")
    groups = ctx.result.get("result_groups") or []
    if groups:
        i = st.selectbox("Benchmark", range(len(groups)), key="result_group",
                         format_func=lambda i: f"{groups[i]['dataset']} · {groups[i]['metric']} ({groups[i]['n_papers']} papers)")
        g = groups[i]
        df = pd.DataFrame([{"method": f"[{ctx.number.get(e['paper_id'], '?')}] {e['method']}", "value": e["value"]}
                           for e in g["entries"]])
        st.caption(f"{g['metric']} on {g['dataset']}: " + ("↑ higher is better" if g["higher_is_better"] else "↓ lower is better"))
        st.bar_chart(df, x="method", y="value", horizontal=True, sort=False, x_label=g["metric"], y_label="")
    else:
        st.info("No dataset + metric was reported by two or more papers, so the numbers can't be compared "
                "like-for-like. You can still explore every extracted number below.")

    all_results = [{"#": ctx.number.get(pid), "paper": ctx.title(pid, 50), **{k: r.get(k) for k in
                    ("dataset", "metric", "value", "method", "is_proposed_method")}}
                   for pid, a in ctx.analyses.items() for r in a.get("results") or []]
    if all_results:
        with st.expander(f"All {len(all_results)} extracted results", icon=":material/table_chart:"):
            df = pd.DataFrame(all_results)
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            datasets = c1.multiselect("Datasets", sorted(df["dataset"].dropna().unique()), key="result_datasets")
            proposed = c2.toggle("Proposed methods only", key="result_proposed")
            if datasets:
                df = df[df["dataset"].isin(datasets)]
            if proposed:
                df = df[df["is_proposed_method"]]
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"is_proposed_method": st.column_config.CheckboxColumn("Proposed")})

    figures = ctx.result.get("figures") or []
    if figures:
        with st.expander(f"Generated figures ({len(figures)})", icon=":material/image:"):
            for col, f in zip(st.columns(2) * ((len(figures) + 1) // 2), figures, strict=False):
                if png := plot_bytes(f["filename"]):
                    col.image(png, caption=f"Figure {f['number']}: {f.get('caption', '')}")


def code_tab(ctx: Ctx) -> None:
    summary = (ctx.result.get("critique") or {}).get("reproducibility_summary")
    if summary:
        st.info(ctx.with_numbers(summary), icon="🐙")
    reports = ctx.result.get("code_reports") or []
    if not reports:
        st.caption("No code reports.")
        return
    st.dataframe(
        pd.DataFrame([{
            "#": ctx.number.get(r["paper_id"]), "paper": ctx.title(r["paper_id"]), "available": r["code_available"],
            "repo": f"https://github.com/{r['official_repo']}" if r.get("official_repo") else None,
            "confidence": r["confidence"], "score": r.get("reproducibility_score"), "notes": r.get("notes") or [],
        } for r in sorted(reports, key=lambda r: ctx.number.get(r["paper_id"], 99))]),
        hide_index=True, width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "paper": st.column_config.TextColumn("Paper", width="large"),
            "available": st.column_config.CheckboxColumn("Code"),
            "repo": st.column_config.LinkColumn("Official repo", display_text=r"https://github\.com/(.*)"),
            "confidence": "Confidence",
            "score": st.column_config.ProgressColumn("Reproducibility", min_value=0, max_value=100, format="%d",
                                                     help="0-100 heuristic: dependency file, README, weights, "
                                                          "license, Docker, stars, recent activity"),
            "notes": st.column_config.ListColumn("Notes", width="large"),
        },
    )
    with st.expander("How the GitHub agent decided", icon=":material/psychology:"):
        for r in reports:
            st.markdown(f"**[{ctx.number.get(r['paper_id'], '?')}] {ctx.title(r['paper_id'])}** — {r.get('evidence') or '–'}")
            if r.get("other_implementations"):
                st.caption("Other implementations: " + ", ".join(r["other_implementations"]))


def gaps_tab(ctx: Ctx) -> None:
    c = ctx.result.get("critique") or {}
    if not c:
        st.info("No critique available.")
        return
    gaps = c.get("research_gaps") or []
    if gaps:
        st.markdown(f"#### Research gaps ({len(gaps)})")
        cols = st.columns(2, gap="medium")
        for i, gap in enumerate(gaps):
            with cols[i % 2].container(border=True):
                refs = " ".join(f"[{ctx.number[pid]}]" for pid in gap.get("paper_ids") or [] if pid in ctx.number)
                st.markdown(f"**{i + 1}. {ctx.with_numbers(gap['gap'])}** {refs}")
                st.caption(ctx.with_numbers(gap["evidence"]))
                st.markdown(f":material/arrow_forward: *{ctx.with_numbers(gap['suggested_direction'])}*")

    limitations = c.get("limitations") or []
    if limitations:
        st.markdown("#### Limitations of individual papers")
        levels = [s for s in SEVERITY if any(x.get("severity") == s for x in limitations)]
        shown = st.pills("Severity", levels, selection_mode="multi", default=levels, format_func=SEVERITY.get,
                         key="limit_severity") or levels
        rank = {s: i for i, s in enumerate(SEVERITY)}
        rows = [{"severity": SEVERITY.get(x["severity"], x["severity"]), "#": ctx.number.get(x["paper_id"]),
                 "paper": ctx.title(x["paper_id"], 50), "limitation": ctx.with_numbers(x["limitation"])}
                for x in sorted(limitations, key=lambda x: rank.get(x.get("severity"), 9)) if x.get("severity") in shown]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"#": st.column_config.NumberColumn(width="small"),
                                    "limitation": st.column_config.TextColumn("Limitation", width="large")})

    lists = [("Contradictions", "contradictions"), ("Methodological concerns", "methodological_concerns"),
             ("Future directions", "future_directions")]
    for col, (title, key) in zip(st.columns(3, gap="medium"), lists, strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            items = c.get(key) or []
            st.markdown("\n".join(f"- {ctx.with_numbers(x)}" for x in items) if items else "*None reported.*")


def plan_tab(ctx: Ctx) -> None:
    plan = ctx.result.get("plan") or {}
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Research plan")
        if plan.get("restated_question"):
            st.markdown(f"*{plan['restated_question']}*")
        st.markdown("**Sub-questions**\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(plan.get("sub_questions") or [], 1)))
    with right:
        st.markdown("**Search queries**")
        with st.container(horizontal=True, gap="small"):
            for q in plan.get("search_queries") or []:
                st.badge(q, icon=":material/search:", color="gray")
        if plan.get("year_from"):
            st.markdown(f"**Papers from:** {plan['year_from']} onwards")
        st.markdown("**Inclusion criteria**\n" + "\n".join(f"- {x}" for x in plan.get("inclusion_criteria") or []))

    events = sorted(ctx.result.get("events") or [], key=lambda e: e["ts"])
    if events:
        st.markdown("#### Run timeline")
        times = [parse_ts(e["ts"]) for e in events]
        rows = [{"time": e["ts"][11:19], "stage": NODE_LABELS.get(e["node"], e["node"]), "message": e["message"],
                 "seconds": (t - prev).total_seconds()} for e, t, prev in zip(events, times, [times[0], *times], strict=False)]
        df = pd.DataFrame(rows)
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            st.metric("Total run time", fmt_duration((times[-1] - times[0]).total_seconds()), border=True)
            per_stage = df.groupby("stage", sort=False)["seconds"].sum().reset_index()
            st.bar_chart(per_stage, x="stage", y="seconds", horizontal=True, sort=False, x_label="seconds", y_label="")
            st.caption("Approximate: time between one logged step and the next. Parallel steps overlap.")
        with c2:
            st.dataframe(df, hide_index=True, width="stretch", height=420,
                         column_config={"message": st.column_config.TextColumn("Message", width="large"),
                                        "seconds": st.column_config.NumberColumn("+s", format="%.0f", width="small")})

    errors = ctx.result.get("errors") or []
    if errors:
        with st.expander(f"{len(errors)} warnings during the run", icon=":material/warning:"):
            st.markdown("\n".join(f"- `{short(e, 300)}`" for e in errors))


def export_tab(ctx: Ctx, job_id: str) -> None:
    review = ctx.result.get("review") or ""
    bibtex = (ctx.result.get("references") or {}).get("bibtex") or ""
    cols = st.columns(3)
    cols[0].download_button("Review (Markdown)", review, "literature_review.md", mime="text/markdown",
                            icon=":material/article:", width="stretch")
    cols[1].download_button("References (BibTeX)", bibtex, "references.bib", mime="application/x-bibtex",
                            icon=":material/menu_book:", width="stretch")
    cols[2].download_button("Full result (JSON)", json.dumps(ctx.result, indent=2, ensure_ascii=False),
                            "result.json", mime="application/json", icon=":material/data_object:", width="stretch")
    st.caption(f"Saved on the server in `data/jobs/{job_id}/`. Use the copy button on the blocks below to paste "
               "into Overleaf or a notes app.")
    if bibtex:
        st.markdown("**BibTeX**")
        st.code(bibtex, language="bibtex", height=260)
    with st.expander("Markdown source of the review", icon=":material/code:"):
        st.code(review, language="markdown", height=400, wrap_lines=True)


def step_label(step: dict) -> str:
    args = step.get("args") or {}
    parts = [TOOL_LABELS.get(step["tool"], step["tool"])]
    if args.get("source"):
        parts.append(f"of [{args['source']}]")
    if args.get("section"):
        parts.append(f"“{args['section']}”")
    if args.get("query"):
        parts.append(f"for “{args['query']}”")
    return " ".join(parts)


speaker_button = st.components.v2.component(
    "speaker_button",
    html="""<button type="button" aria-label="Read this answer aloud">
      <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">
      <path class="speak" d="M3 9v6h4l5 5V4L7 9H3Zm13.5 3A4.5 4.5 0 0 0 14 7.97v8.05A4.5 4.5 0 0 0 16.5 12ZM14
      3.23v2.06a7 7 0 0 1 0 13.42v2.06a9 9 0 0 0 0-17.54Z"/><path class="stop" d="M6 6h12v12H6z"/></svg>
      <span>Listen</span></button>""",
    css="""button { display: inline-flex; align-items: center; gap: .4rem; padding: .25rem .5rem; margin-left: -.5rem; border: 0;
               cursor: pointer; border-radius: var(--st-button-radius); background: transparent; color: var(--st-text-color);
               font: inherit; font-size: .85rem; opacity: .7; }
           button:hover, button:focus-visible { opacity: 1; background: var(--st-border-color); }
           button.active { opacity: 1; color: var(--st-primary-color); }
           .stop, .active .speak { display: none; } .active .stop { display: inline; }
           .loading { animation: pulse 1.2s ease-in-out infinite; } @keyframes pulse { 50% { opacity: .45; } }""",
    js=Path(__file__).with_name("speaker_button.js").read_text(encoding="utf-8"),
)


voice_part = st.components.v2.component(
    "voice_part",
    html='<button type="button">■ Stop speaking</button>',
    css="""button { display: none; padding: .25rem .6rem; border: 0; cursor: pointer; font: inherit; font-size: .85rem;
               border-radius: var(--st-button-radius); background: transparent; color: var(--st-primary-color); }
           button:hover, button:focus-visible { background: var(--st-border-color); }
           button.playing { display: inline-block; }""",
    js=Path(__file__).with_name("voice_parts.js").read_text(encoding="utf-8"),
)


def fetch_speech(key: str, text: str) -> None:
    """The speaker button asked for the next part of the answer: get it from the API for the coming run."""
    if want := st.session_state[key].get("want"):
        data, error = chat_call("POST", "/speech", json={"text": text, "part": want["part"]}, timeout=600)
        st.session_state[f"{key}_data"] = {"request": want["request"], "error": error, **(data or {})}


@st.fragment
def speaker(key: str, text: str) -> None:
    """Reads an answer aloud. A fragment, so fetching the next part doesn't redraw the chat."""
    data = st.session_state.get(f"{key}_data")
    speaker_button(key=key, data=data, on_want_change=lambda: fetch_speech(key, text))
    if data and data["error"]:
        st.error(data["error"], icon=":material/volume_off:")


def render_chat_message(message: dict, speaker_key: str | None = None) -> None:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "📚"):
        st.markdown(message["content"])
        if steps := message.get("steps"):
            with st.expander(f"{len(steps)} lookup{'s' if len(steps) != 1 else ''} in the papers",
                             icon=":material/manage_search:"):
                st.markdown("\n".join(f"- {step_label(s)}" for s in steps))
        if speaker_key and message["role"] == "assistant":
            speaker(speaker_key, message["content"])


def ask_starter() -> None:
    if choice := st.session_state.get("chat_starter"):
        st.session_state.chat_pending = choice
    st.session_state.chat_starter = None


# Streamlit's own recorders need a click to stop, so the mic is a small component that also detects silence.
mic_button = st.components.v2.component(
    "mic_button",
    html="""<button type="button" title="Ask by voice" aria-label="Ask by voice" aria-pressed="false">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor" aria-hidden="true"><path d="M12 14a3 3 0 0 0
      3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11Z"/></svg>
      </button>""",
    css="""button { display: grid; place-items: center; width: 2rem; height: 2rem; padding: 0; border: 0; cursor: pointer;
               border-radius: var(--st-button-radius); background: transparent; color: var(--st-text-color); opacity: .7; }
           button:hover, button:focus-visible { opacity: 1; background: var(--st-border-color); }
           button.recording { opacity: 1; color: #fff; background: #dc2626;
                              box-shadow: 0 0 0 calc(var(--level, 0) * 8px) rgb(220 38 38 / .35); }""",
    js=Path(__file__).with_name("mic_button.js").read_text(encoding="utf-8"),
)
# Places the mic inside the chat box, left of the send button, and keeps the text and character counter clear of it.
ASK_BOX_CSS = """<style>
.st-key-ask_box { position: relative; }
.st-key-voice_parts { gap: 0; }
.st-key-ask_mic { position: absolute; right: 3.3rem; bottom: .83rem; width: 2rem; z-index: 1; }
.st-key-ask_box [data-testid="stChatInput"] textarea { padding-right: 2.5rem; }
.st-key-ask_box [data-testid="InputInstructions"] { margin-right: 2.4rem; }
</style>"""
MIC_PROBLEMS = {
    "blocked": "The browser blocked the microphone. Allow it for this page in the address bar, then try again.",
    "no_mic": "No microphone could be opened. Check that one is connected and not in use by another app.",
    "insecure": "Browsers only allow the microphone on `localhost` or over HTTPS.",
    "no_speech": "No speech was heard. Check your microphone and try again.",
    "failed": "The recording could not be processed. Please try again.",
}


def warm_up_voice() -> None:
    """Voice mode was switched on: load the models now, so the first question doesn't wait for them."""
    if st.session_state.voice_mode:
        _, st.session_state.voice_problem = chat_call("POST", "/voice/warmup", timeout=10)


def answer_aloud(job_id: str, question: str, answer, speaker_key: str) -> None:
    """Voice mode: show the answer as it is written and play its speech as it is generated."""
    with answer.container(), st.chat_message("assistant", avatar="📚"):
        status, body = st.empty(), st.empty()
    status.caption("Thinking…")
    parts = st.container(key="voice_parts")
    turn, n_parts, text = uuid.uuid4().hex, 0, ""
    for event in voice_chat(job_id, question):
        match event["type"]:
            case "step":
                status.caption(f"{step_label(event)}…")
            case "text":
                text += event["delta"]
                body.markdown(text)
            case "reset":
                text = ""
                body.empty()
            case "audio":
                with parts:
                    voice_part(key=f"voice_{turn}_{n_parts}", data={"turn": turn, "index": n_parts, "audio": event["audio"]})
                n_parts += 1
            case "done":
                with answer.container():
                    render_chat_message(event["message"], speaker_key)
            case "speech_error":
                parts.warning(f"The answer can't be read aloud. {event['detail']}", icon=":material/volume_off:")
            case "error":
                with answer.container(), st.chat_message("assistant", avatar="📚"):
                    st.error(event["detail"], icon=":material/error:")


def voice_input(job_id: str, status) -> str | None:
    """The mic in the chat box. Voice mode sends the question at once: it is returned. Otherwise the transcript
    is put in the box, where it can be corrected before sending.
    Must run before the chat box is drawn: a widget's value can't be set afterwards."""
    with st.container(key="ask_mic"):
        mic = mic_button(key="mic", on_audio_change=lambda: None, on_problem_change=lambda: None)
    if mic.problem:
        status.warning(MIC_PROBLEMS.get(mic.problem, MIC_PROBLEMS["failed"]), icon=":material/mic_off:")
    if not mic.audio:
        return None
    with status, st.spinner("Transcribing… (the first time also downloads the speech model)"):
        data, error = chat_call("POST", f"/research/{job_id}/transcribe", content=base64.b64decode(mic.audio),
                                headers={"Content-Type": "audio/wav"}, timeout=600)
    if error:
        status.error(error, icon=":material/error:")
    elif not data["text"]:
        status.warning(MIC_PROBLEMS["no_speech"], icon=":material/mic_off:")
    elif st.session_state.get("voice_mode"):
        return data["text"]
    else:
        st.session_state.chat_input = data["text"]
    return None


@st.fragment
def ask_tab(ctx: Ctx, job_id: str) -> None:
    """A fragment: sending a question reruns only this function, not the whole page. The other tabs aren't
    rebuilt and the Ask tab stays open. The new turn is drawn in place, so no st.rerun() is needed."""
    data, error = chat_call("GET", f"/research/{job_id}/chat", timeout=30)
    if error:
        st.error(error, icon=":material/error:")
        return
    history = data["messages"]

    intro, sources, clear = st.columns([5, 1, 1], vertical_alignment="center")
    intro.caption("Ask follow-up questions about these papers. Answers are looked up in the papers' full text and "
                  "cite sources as [n]. The conversation is saved with this job.")
    with sources.popover("Sources", icon=":material/menu_book:", width="stretch"):
        for p in ctx.papers:
            level = (ctx.analyses.get(p["paper_id"]) or {}).get("evidence_level")
            note = " · *abstract only*" if level == "abstract_only" else ""
            st.markdown(f"**[{ctx.number[p['paper_id']]}]** {short(p['title'], 80)} ({p.get('year') or 'n.d.'}){note}")
    if history and clear.button("Clear chat", icon=":material/delete:", key="chat_clear", width="stretch"):
        _, error = chat_call("DELETE", f"/research/{job_id}/chat", timeout=30)
        if error:
            st.error(error)
        else:
            history = []

    for i, message in enumerate(history):
        render_chat_message(message, f"speaker_{job_id}_{i}")
    new_turn = st.container()  # above the input box, so the new question and answer appear in order
    starters = st.empty()
    if not history:
        starters.pills("Try asking", CHAT_STARTERS, key="chat_starter", on_change=ask_starter)

    st.html(ASK_BOX_CSS)
    st.toggle("Voice mode", key="voice_mode", on_change=warm_up_voice,
              help="Spoken questions are sent as soon as you stop speaking, and answers are read aloud while they are "
                   "written. Answers are shorter, with any details shown on screen.")
    voice_status = st.container()
    if st.session_state.get("voice_mode") and (problem := st.session_state.get("voice_problem")):
        voice_status.error(problem, icon=":material/error:")
    with st.container(key="ask_box"):
        spoken = voice_input(job_id, voice_status)
        question = st.chat_input("Ask about these papers…", key="chat_input", max_chars=2000)
    question = spoken or question or st.session_state.pop("chat_pending", None)
    if not question:
        return
    starters.empty()
    with new_turn:
        render_chat_message({"role": "user", "content": question})
        answer = st.empty()
        speaker_key = f"speaker_{job_id}_{len(history) + 1}"  # its place in the saved history
        if st.session_state.get("voice_mode"):
            answer_aloud(job_id, question, answer, speaker_key)
            return
        with answer.container(), st.chat_message("assistant", avatar="📚"), st.spinner("Looking it up in the papers…"):
            reply, error = chat_call("POST", f"/research/{job_id}/chat", json={"message": question}, timeout=300)
        with answer.container():
            if error:
                with st.chat_message("assistant", avatar="📚"):
                    st.error(error, icon=":material/error:")
            else:
                render_chat_message(reply, speaker_key)


def results_view(job_id: str) -> None:
    try:
        result = fetch_result(job_id)
    except httpx.HTTPError:
        result = api("GET", f"/research/{job_id}/result")  # shows the right error message and stops
    ctx = Ctx.build(result)
    metrics_row(ctx)
    tabs = st.tabs(["📝 Review", "💬 Ask", "📄 Papers", "📊 Compare", "🐙 Code", "🧐 Gaps", "🧭 Plan & run",
                    "⬇️ Export"])
    with tabs[0]:
        review_tab(ctx)
    with tabs[1]:
        ask_tab(ctx, job_id)
    with tabs[2]:
        papers_tab(ctx)
    with tabs[3]:
        compare_tab(ctx)
    with tabs[4]:
        code_tab(ctx)
    with tabs[5]:
        gaps_tab(ctx)
    with tabs[6]:
        plan_tab(ctx)
    with tabs[7]:
        export_tab(ctx, job_id)
    if (pid := st.session_state.pop("open_paper", None)) in ctx.number:
        paper_dialog(ctx, pid)


# ====================================================================== page: research (the open job)
def job_page() -> None:
    job_id = st.session_state.get("job_id")
    if not job_id:
        st.info("No research is open. Start a new one, or open one from your history.", icon=":material/science:")
        with st.container(horizontal=True):
            st.page_link(NEW_PAGE, label="New research", icon=":material/add_circle:")
            st.page_link(HISTORY_PAGE, label="History", icon=":material/history:")
        return
    st.query_params["job"] = job_id  # the address bar is now a shareable link to this job

    status = api("GET", f"/research/{job_id}")
    if status["status"] != "awaiting_approval":
        st.session_state.pop(f"approved_{job_id}", None)
    if is_live(status):
        live_progress(job_id)
        return

    job_header(status)
    render_progress(status)
    if status["status"] == "failed":
        st.error(status.get("error") or "The job failed.")
    elif status["status"] == "awaiting_approval" and status.get("interrupt"):
        approval_view(job_id, status["interrupt"])
    elif status["status"] == "done":
        results_view(job_id)


# ====================================================================== app
if job := st.query_params.get("job"):  # a shareable link (?job=<id>) opens that job
    st.session_state.job_id = job
has_job = bool(st.session_state.get("job_id"))

NEW_PAGE = st.Page(new_research_page, title="New research", icon=":material/add_circle:", default=True)
JOB_PAGE = st.Page(job_page, title="Research", icon=":material/science:", url_path="research",
                   visibility="visible" if has_job else "hidden")
HISTORY_PAGE = st.Page(history_page, title="History", icon=":material/history:", url_path="history")
page = st.navigation([NEW_PAGE, JOB_PAGE, HISTORY_PAGE], position="top")
if page is NEW_PAGE and "job" in st.query_params:  # older links pointed at /?job=<id>
    st.switch_page(JOB_PAGE, query_params={"job": st.query_params["job"]})
page.run()
