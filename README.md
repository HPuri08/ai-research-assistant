# 📚 AI Research Assistant: an Autonomous Multi-Agent Literature Reviewer

Give it a research question. A team of agents searches arXiv and Semantic Scholar, picks the right papers,
reads them in full, extracts methods, equations, datasets and results, checks whether the code is on GitHub
and how reproducible it is, compares the approaches, finds research gaps, and writes a **cited literature review**.
Then you can keep asking follow-up questions, answered from the papers' full text with citations.

**Stack:** LangGraph · LangChain · Model Context Protocol (6 custom MCP servers) · Chroma + Sentence Transformers (RAG) · FastAPI · Streamlit · Docker

<!-- Record a 60-second demo (e.g. with ScreenToGif/Kap) and put it here: ![demo](docs/demo.gif) -->

---

## What makes it different from a "chat with arXiv" demo

| Problem with typical LLM research tools | How this project handles it |
|---|---|
| LLMs invent references | The reference list and BibTeX are built from API metadata by the `citation_tool` server, never written by the LLM. Every `[n]` the writer produces is checked, and a draft with invalid citations goes back to the writer. A paper's own reference numbers (`[23]` in its text) are rewritten so they can't pose as citations. |
| Extracted numbers can't be trusted | Every extracted result must include a verbatim evidence quote. The system checks each quote against the paper text and reports an **evidence-grounding rate**. |
| Comparing numbers across different benchmarks | Results are only compared within the same dataset + metric group (with metric-name normalisation and lower-is-better detection). |
| PDF text destroys equations | For arXiv papers, equations are extracted from the **LaTeX source**, not the PDF. |
| No idea if a paper is reproducible | A GitHub agent finds the official repo (paper link > README cites arXiv id > title match) and scores reproducibility with a transparent, explainable heuristic. |
| Agents are expensive and unpredictable | LLMs only make judgment calls. Search fusion, comparison tables, plots, references and citation checks are deterministic code behind MCP tools. The GitHub agent only calls the LLM when the evidence is ambiguous. |
| Fully autonomous = no control | Optional **human-in-the-loop** step (LangGraph `interrupt`) to approve or edit the paper list before the expensive analysis starts. |
| The review is a dead end | A **follow-up chat** per review: an agent answers questions by looking things up in the papers' full text (RAG), cites `[n]`, and shows which lookups it made. |

## Architecture

```mermaid
flowchart LR
    Q([Research question]) --> P[🧭 Planner]
    P --> S[🔎 Search<br/>RRF fusion]
    S --> R[📚 Researcher agent<br/>ReAct + citation graph]
    R --> H{🙋 Human approval<br/>optional}
    H --> A1[🔬 Paper Analysis agent<br/>× N in parallel]
    H --> G1[🐙 GitHub agent<br/>× N in parallel]
    A1 --> C[📊 Compare + plots]
    G1 --> C
    C --> CR[🧐 Critical Reviewer]
    CR --> W[✍️ Literature Review agent]
    W --> V[✅ Verify citations]
    V -- invalid citations --> W
    V --> OUT([Review.md + BibTeX + figures])
    OUT --> ASK[💬 Follow-up chat agent]

    subgraph MCP["MCP servers (streamable HTTP)"]
      direction TB
      m1[paper_search]
      m2[paper_reader + Chroma]
      m3[citation_tool]
      m4[comparison_tool]
      m5[plot_tool]
      m6[github_tool]
    end
    S & R -.-> m1
    R -.-> m3
    A1 -.-> m2
    A1 -.-> m4
    G1 -.-> m6
    C -.-> m4 & m5
    W -.-> m3
    ASK -.-> m2
```

### Agents

| Agent | Type | Model | Job |
|---|---|---|---|
| Planner | structured output | main | Sub-questions, 3–5 search queries, inclusion criteria |
| Researcher | **ReAct agent** with MCP tools | main | Selects papers; may run extra searches or walk the citation graph (`get_citing_papers`, `get_references`) |
| Paper Analysis | RAG + structured output, fan-out with `Send` | fast | Extracts problem, method, equations, datasets, results with evidence quotes, limitations |
| GitHub | deterministic path or **ReAct agent** | fast | Finds the official code and scores reproducibility |
| Critical Reviewer | structured output | main | Research gaps, limitations, contradictions, methodological concerns |
| Literature Review | generation | main | Writes the review with numbered citations, comparison table and figures |
| Follow-up chat | **ReAct agent** with lookup tools | main (fast for summaries) | Answers questions about a finished review from the papers' full text; cites `[n]`; older turns are summarised so long chats fit the context |

### MCP servers

| Server | Tools | Resources / prompts |
|---|---|---|
| `paper_search` | `search_papers` (arXiv + Semantic Scholar, de-duplicated, reciprocal rank fusion), `get_paper` | `papers://cached`, prompt `literature_review` |
| `paper_reader` | `ingest_paper` (PDF → sections, LaTeX → equations, chunks → Chroma), `search_paper`, `get_paper_section`, `get_equations`, `list_ingested_papers` | `paper://{id}/fulltext` |
| `citation_tool` | `get_citation_info`, `get_citing_papers`, `get_references`, `get_bibtex`, `format_references` (APA/IEEE) | |
| `comparison_tool` | `save_paper_analysis`, `get_paper_analysis`, `compare_papers`, `get_comparable_results`, `check_evidence_grounding` | |
| `plot_tool` | `plot_results`, `plot_custom`, `plot_publication_timeline` (returns MCP image content) | |
| `github_tool` | `find_code_for_paper`, `get_repo_health`, `read_repo_readme`, `search_repositories` | |

All servers are independent processes, so they also work in **Claude Desktop** or any other MCP client (see below).
Tools carry MCP annotations (`readOnlyHint`, `openWorldHint`) so clients can tell read-only tools from tools that write.

---

## Quick start

Requirements: Python 3.11+, an LLM API key (Anthropic by default; OpenAI or local Ollama also work).

```bash
git clone <your-repo-url> && cd ai-research-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[rag,ui,dev]"
cp .env.example .env          # Windows: copy .env.example .env  — then add ANTHROPIC_API_KEY
```

**Using OpenAI instead of Anthropic:** run `pip install -e ".[openai]"`, then in `.env` set `OPENAI_API_KEY`,
`LLM_MODEL=openai:gpt-5.4` and `LLM_FAST_MODEL=openai:gpt-5.4-mini` (any model your account has works). Remove or
comment out the `anthropic:` model lines.

**Strongly recommended: two free keys in `.env`.** Without them, Semantic Scholar and GitHub requests fall under
low anonymous rate limits, so searches and code checks fail with HTTP 429 and reviews are built from fewer papers.
- `SEMANTIC_SCHOLAR_API_KEY`: request one at [semanticscholar.org/product/api](https://www.semanticscholar.org/product/api) (approval can take a while).
- `GITHUB_TOKEN`: GitHub → Settings → Developer settings → fine-grained token with read-only access to public repositories.

**Option 1: one command (MCP servers run in-process)**
```bash
ra-research "How do parameter-efficient fine-tuning methods for LLMs compare?" --in-process --approve
# -> data/jobs/<id>/review.md, references.bib, plots/, result.json
```

**Option 2: full app (servers + API + UI) in three terminals**
```bash
ra-servers                      # 6 MCP servers on :8101-8106
ra-api                          # FastAPI on :8000  (docs at /docs)
streamlit run frontend/app.py   # UI on :8501
```

Keep all three terminals open (activate the venv in each). The UI only shows results; the API does the work.
On Windows, the simplest way is to skip `ra-servers` and add `MCP_IN_PROCESS=true` to `.env`, so you only need
`ra-api` and `streamlit run frontend/app.py`.

**Option 3: Docker**
```bash
docker compose up --build       # UI http://localhost:8501 · API http://localhost:8000/docs
# Lighter image without PyTorch:  docker compose build --build-arg INSTALL_EMBEDDINGS=false  (+ EMBEDDING_BACKEND=hash)
```

### Using the app

1. **Ask** a question in the sidebar (or click an example). Under *Options*: number of papers, a year filter, and
   whether to approve the paper list yourself.
2. **Watch it run:** a step-by-step pipeline view, a progress bar ("Analysed 3/6 papers") and a live activity log.
3. **Approve the papers** (optional): tick or untick papers in a table of the agent's picks and all search candidates,
   with the agent's reason for each pick.
4. **Read the results**, in tabs:

| Tab | What's there |
|---|---|
| 📝 Review | The cited review with figures. Read it whole, one section at a time, or *by source* (every passage citing a chosen paper). |
| 💬 Ask | Follow-up chat. Answers are looked up in the papers' full text and list the lookups they made. Saved with the job. |
| 📄 Papers | Click a paper for its analysis: method, equations, extracted results with a ✅/⚠️ evidence check, links to paper, PDF and code. |
| 📊 Compare | Methodology matrix, approach families, shared benchmarks, an interactive chart per benchmark, all extracted numbers. |
| 🐙 Code | Official repositories and reproducibility scores, with the GitHub agent's reasoning. |
| 🧐 Gaps | Research gaps, limitations by severity, contradictions, methodological concerns, future directions. |
| 🧭 Plan & run | The search plan, a run timeline with time per stage, and warnings. |
| ⬇️ Export | Markdown review, BibTeX and full JSON, with copy buttons. |

Every job is saved under `data/jobs/<id>/` and stays in the sidebar history after restarts.

### Use the MCP servers from Claude Desktop

Add to `claude_desktop_config.json` (use absolute paths):
```json
{
  "mcpServers": {
    "paper_search": {
      "command": "/abs/path/ai-research-assistant/.venv/bin/python",
      "args": ["-m", "research_assistant.mcp_servers.paper_search"],
      "env": {"DATA_DIR": "/abs/path/ai-research-assistant/data"}
    },
    "paper_reader": {
      "command": "/abs/path/ai-research-assistant/.venv/bin/python",
      "args": ["-m", "research_assistant.mcp_servers.paper_reader"],
      "env": {"DATA_DIR": "/abs/path/ai-research-assistant/data"}
    }
  }
}
```
Add the other four the same way. Then choose the `literature_review` prompt in Claude Desktop. To debug a single server, use `make inspector` (MCP Inspector).

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| UI: "Cannot reach the backend API" / `ConnectError ... actively refused` | The API isn't running on port 8000. Start `ra-api` in its own terminal and keep it open. If it exits, the error is in that terminal. |
| API log: errors connecting to `127.0.0.1:810x` | The MCP servers aren't running. Start `ra-servers`, or set `MCP_IN_PROCESS=true` in `.env`. |
| "This job is not known to the API" | The API restarted while the job was running (in-progress jobs live in memory). Finished jobs are saved and still load. |
| Warnings like `semantic_scholar: HTTP 429` or `arxiv: HTTP 429` | The source refused the search (rate limit), so the review was built from the other source only. For Semantic Scholar, add `SEMANTIC_SCHOLAR_API_KEY` (see Quick start). arXiv has no keys; its limit resets after a few minutes. For GitHub errors in code checks, add `GITHUB_TOKEN`. |
| `ra-api` / `ra-servers` not found | The venv isn't active in that terminal, or you didn't run `pip install -e .`. |
| Ask tab: "This API version has no chat endpoint yet" | `ra-api` was started before the chat feature existed. Restart it. |

---

## Testing and evaluation

```bash
pytest -q        # 51 tests, ~75 s, no network or API keys needed
```

* **MCP servers** are tested through a real MCP client session against recorded API responses (arXiv Atom XML, Semantic Scholar, GitHub), a generated PDF and a LaTeX source bundle.
* **The whole multi-agent graph** runs end-to-end with a scripted chat model. That covers the Researcher agent's real tool calls, a hallucinated paper id being dropped, the human-approval interrupt, an invented evidence quote being caught, an invalid citation `[7]` triggering exactly one rewrite, and a paper's own reference number `[23]` (copied into the comparison table) *not* triggering one.
* **Follow-up chat:** full-text lookups by source number, invalid source numbers, paper reference numbers in passages, history saved and summarised, the lookup limit, and the chat API endpoints.
* **Transport:** all six servers start over streamable HTTP and are reached through `langchain-mcp-adapters`.
* **API:** full job lifecycle (start → approval pause → approve → results/BibTeX/plots), finished jobs surviving an API restart, plus path-traversal checks.
* **UI and Windows:** the Streamlit progress, approval, results and Ask screens are driven against a mocked API (including a failing answer that must not break the other tabs). The app shows guidance instead of crashing when the API is down, and storage is tested under a non-UTF-8 system encoding (as on Windows).

**Evals** run the real pipeline on benchmark questions with known key papers and known official repos:

```bash
python evals/run_evals.py --in-process
```

| Metric | Meaning |
|---|---|
| candidate / selection recall | share of known key papers found by search / chosen by the Researcher |
| grounding rate | share of extracted numbers whose evidence quote appears in the paper |
| citation validity / coverage | every `[n]` is a real source / share of sources actually cited |
| repo accuracy | official repo correctly identified |
| tokens, seconds | cost and latency per review |

<!-- Paste your results table here after running the evals, e.g. -->
<!-- | question | cand. recall | sel. recall | grounding | citations valid | repo acc. | tokens | s | -->

---

## Design decisions (interview talking points)

* **Why MCP instead of plain LangChain tools?** The tools are reusable outside this app (Claude Desktop, other agents), each runs as its own service that can scale independently in Docker, and the protocol gives a clean contract between agents and capabilities.
* **Why pin `mcp<2`?** The MCP Python SDK 2.x renamed `FastMCP` to `MCPServer`, but `langchain-mcp-adapters` still imports the v1 module. The pin keeps the stack compatible; migrating is a small rename once the adapter supports v2.
* **Deterministic where possible:** search ranking (reciprocal rank fusion), comparison tables, plots, references and citation checks need no LLM. That cuts cost, removes a hallucination surface, and makes those parts unit-testable.
* **Two model tiers:** a strong model for planning, selection, critique and writing; a cheaper one for per-paper extraction and the GitHub agent, which run N times in parallel.
* **Graceful degradation:** if one search source fails, the other is used. If a PDF can't be downloaded, the paper is analysed from its abstract and clearly flagged as `abstract_only`, both in the UI and to the writer.
* **Polite API usage:** per-host rate limiting (arXiv asks for 3 s between requests), retries with exponential backoff and jitter, and `Retry-After` support.
* **Check only what the LLM can fix:** the citation check runs on the writer's own draft, before the generated table, figures and references are inserted. An earlier version checked the assembled review, so a dataset name copied from a paper ("Environment in [23]") failed the check, and the writer was sent back to fix a citation it never wrote. Reference numbers from paper text are now rewritten as "(ref. 23)" everywhere they reach an LLM or the reader.
* **Follow-up chat without a giant prompt:** the chat agent gets a compact view of the job (sources, analyses, critique, review) and retrieves details from the papers' full text on demand, by source number. Older turns are summarised by the cheaper model, so a conversation can run far longer than one context window.

## Project structure

```
src/research_assistant/
  clients/        arXiv, Semantic Scholar, GitHub clients (rate limiting, retries)
  parsing/        PDF sections, LaTeX equations, section-aware chunking
  rag/            Chroma store + embedders
  mcp_servers/    the 6 MCP servers + run_all
  agents/         LangGraph workflow, follow-up chat agent, prompts, schemas, MCP client, runner
  api/            FastAPI backend
  analysis.py     deterministic comparison, grounding and citation checks
frontend/app.py   Streamlit UI
evals/            benchmark questions + eval harness
tests/            unit, MCP, graph, chat, transport, API and UI tests
```

## Limitations and roadmap

* **Built for local, single-user use.** The API has no authentication, every user sees every job, and `ra-api`
  listens on all network interfaces. Run it only on a trusted network, and don't expose it to the internet: anyone
  who can reach it can start jobs on your LLM key.
* Job state lives in memory in the API process. For production, move it to Redis/Postgres with a task queue.
* The Researcher agent often selects fewer papers than `MAX_PAPERS`, which makes reviews of broad topics thin and
  like-for-like result comparisons rare.
* PDF section detection is heuristic. GROBID would give better structure for non-arXiv papers.
* Tables in PDFs are read as text. A table extractor would improve result extraction.
* Chat answers arrive in one piece (no streaming).
* Ideas: web search (e.g. Tavily) to find official code linked from project pages, export to LaTeX/Overleaf,
  scheduled "what's new on my topic" digests, LangSmith tracing dashboards, MCP OAuth for remote deployment.

## License

MIT
