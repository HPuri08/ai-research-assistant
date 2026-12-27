# 📚 Research Assistant: an Autonomous Multi-Agent Literature Reviewer

[![CI](https://github.com/HPuri08/ai-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/HPuri08/ai-research-assistant/actions/workflows/ci.yml)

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
| No idea if a paper is reproducible | A GitHub agent finds the official repo and scores reproducibility with a transparent, explainable heuristic. A link in the paper counts as its code only if the text around it says so ("code is available at"), not when it points to a tool the paper used. Re-implementations that merely cite the paper are never rated high confidence. |
| Agents are expensive and unpredictable | LLMs only make judgment calls. Search fusion, comparison tables, plots, references and citation checks are deterministic code behind MCP tools. The GitHub agent only calls the LLM when the evidence is ambiguous. |
| Fully autonomous = no control | Optional **human-in-the-loop** step (LangGraph `interrupt`) to approve or edit the paper list before the expensive analysis starts. |
| The review is a dead end | A **follow-up chat** per review: an agent answers questions by looking things up in the papers' full text (RAG), cites `[n]`, and shows which lookups it made. |

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph clients["Clients"]
        direction TB
        UI["Streamlit UI"]
        CLI["CLI<br/>ra-research"]
    end

    API["FastAPI backend<br/>ra-api"]
    WF["LangGraph workflow<br/>agents + deterministic steps"]
    LLM["LLM<br/>main + fast model"]

    subgraph mcp["MCP servers · ra-servers"]
        direction TB
        PS["paper_search"]
        PR["paper_reader"]
        CT["citation_tool"]
        CMP["comparison_tool"]
        PL["plot_tool"]
        GH["github_tool"]
    end

    subgraph ext["External APIs"]
        direction TB
        ARX["arXiv"]
        S2["Semantic Scholar"]
        GIT["GitHub"]
    end

    DATA[("data/<br/>papers · Chroma · jobs")]

    UI -->|REST| API --> WF
    CLI --> WF
    WF --> LLM
    WF -->|MCP · streamable HTTP| mcp
    PS --> ARX & S2
    PR -->|PDF + LaTeX| ARX
    CT --> S2
    GH --> GIT
    mcp --- DATA
```

### Agent workflow

```mermaid
flowchart TD
    Q([Research question])

    subgraph stage1["1 · Find papers"]
        P["Planner"] --> S["Search<br/>arXiv + Semantic Scholar, rank fusion"] --> R["Researcher agent<br/>selects papers, walks the citation graph"]
    end

    H{"Human approval<br/>(optional)"}

    subgraph stage2["2 · Read and check every paper, in parallel"]
        A["Paper Analysis agent<br/>methods, results + evidence quotes"]
        G["GitHub agent<br/>official code, reproducibility"]
    end

    subgraph stage3["3 · Compare and write"]
        C["Compare + plots"] --> CR["Critical Reviewer"] --> W["Literature Review agent"] --> V{"Verify citations"}
        V -- "invalid [n]: rewrite once" --> W
    end

    OUT(["review.md · references.bib · figures"])
    CHAT["Follow-up chat agent<br/>answers from the papers' full text"]

    Q --> P
    R --> H
    H --> A & G
    A & G --> C
    V -- valid --> OUT
    OUT --> CHAT

    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
    classDef code fill:#e0f2fe,stroke:#0284c7,color:#082f49
    classDef human fill:#fef3c7,stroke:#d97706,color:#451a03
    class P,R,A,G,CR,W,CHAT llm
    class S,C,V code
    class H human
```

<sub>Purple: LLM step · Blue: deterministic code · Amber: you. LLMs only make judgment calls; search fusion, comparison tables, plots, references and citation checks are plain code.</sub>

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

| Server | Used by | Tools | Resources / prompts |
|---|---|---|---|
| `paper_search` | Search, Researcher | `search_papers` (arXiv + Semantic Scholar, de-duplicated, reciprocal rank fusion), `get_paper` | `papers://cached`, prompt `literature_review` |
| `paper_reader` | Paper Analysis, Follow-up chat | `ingest_paper` (PDF → sections, LaTeX → equations, chunks → Chroma), `search_paper`, `get_paper_section`, `get_equations`, `list_ingested_papers` | `paper://{id}/fulltext` |
| `citation_tool` | Researcher, Literature Review | `get_citation_info`, `get_citing_papers`, `get_references`, `get_bibtex`, `format_references` (APA/IEEE) | |
| `comparison_tool` | Paper Analysis, Compare | `save_paper_analysis`, `get_paper_analysis`, `compare_papers`, `get_comparable_results`, `check_evidence_grounding` | |
| `plot_tool` | Compare | `plot_results`, `plot_custom`, `plot_publication_timeline` (returns MCP image content) | |
| `github_tool` | GitHub agent | `find_code_for_paper`, `get_repo_health`, `read_repo_readme`, `search_repositories` | |

All servers are independent processes, so they also work in **Claude Desktop** or any other MCP client (see below).
Tools carry MCP annotations (`readOnlyHint`, `openWorldHint`) so clients can tell read-only tools from tools that write.

---

## Quick start

Requirements: Python 3.11+, an LLM API key (Anthropic by default; OpenAI or local Ollama also work).

```bash
git clone https://github.com/HPuri08/ai-research-assistant.git && cd ai-research-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[rag,ui,voice,dev]"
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
| 💬 Ask | Follow-up chat. Answers are looked up in the papers' full text and list the lookups they made. Saved with the job. Type, or click the mic in the chat box and speak: the question is transcribed locally and put in the box so you can correct it before sending. **Listen** under an answer reads it aloud, and **Voice mode** makes it a spoken conversation. |
| 📄 Papers | Click a paper for its analysis: method, equations, extracted results with a ✅/⚠️ evidence check, links to paper, PDF and code. |
| 📊 Compare | Methodology matrix, approach families, shared benchmarks, an interactive chart per benchmark, all extracted numbers. |
| 🐙 Code | Official repositories and reproducibility scores, with the GitHub agent's reasoning. |
| 🧐 Gaps | Research gaps, limitations by severity, contradictions, methodological concerns, future directions. |
| 🧭 Plan & run | The search plan, a run timeline with time per stage, and warnings. |
| ⬇️ Export | Markdown review, BibTeX and full JSON, with copy buttons. |

Every job is saved under `data/jobs/<id>/` and stays in the sidebar history after restarts.

### Voice

**Asking.**
Click the mic in the Ask tab's chat box and speak. Recording stops about 2 seconds after you stop speaking (or when
you click the mic again).

Voice questions are transcribed on the machine running `ra-api` by [faster-whisper](https://github.com/SYSTRAN/faster-whisper);
recordings are not sent to a third party. It is the optional `voice` extra (`pip install -e ".[voice]"`). The first
recording downloads the model. The titles of the review's papers are given to the model as a spelling hint. Settings
in `.env`: `STT_MODEL` (default `base`; `small` is more accurate but slower), `STT_LANGUAGE` (default: detected) and
`STT_DEVICE` (`cpu` or `cuda`).

**Voice mode.** The switch above the chat box makes this a conversation: your question is sent as soon as you stop
speaking, and the answer is read aloud *while it is being written*. The agent answers in 2-3 spoken sentences and puts
numbers, tables and quotes under a "Details" heading, which is shown but not read. The models load when you switch it
on. To respond faster, set `STT_LANGUAGE=en` (skips language detection, about 1 s per question). If the computer is
busy, generating speech can be slower than speaking, which you hear as longer pauses between sentences.

**Listening.** *Listen* under an answer reads it aloud with [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), also
on the `ra-api` machine. The first use downloads the voice (about 120 MB, to `data/models/`). Speech is generated in
short parts, so it starts after a few seconds however long the answer is. Tables, code and equations are announced
instead of read. Settings: `TTS_VOICE` (default `af_heart`; `b…` voices are British) and `TTS_SPEED`. The voices used
here speak English.

Browsers only allow the microphone on `localhost` or over HTTPS.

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
On Windows, use the full path to `python.exe` and double every backslash:
```json
{
  "mcpServers": {
    "paper_search": {
      "command": "C:\\path\\to\\ai-research-assistant\\.venv\\Scripts\\python.exe",
      "args": ["-m", "research_assistant.mcp_servers.paper_search"],
      "env": {
        "DATA_DIR": "C:\\path\\to\\ai-research-assistant\\data",
        "SEMANTIC_SCHOLAR_API_KEY": "your-key"
      }
    }
  }
}
```
If you installed without a virtual environment, use the path printed by `python -c "import sys; print(sys.executable)"`.

**API keys:** Claude Desktop may not find your `.env`, because the servers look for it starting from the folder they are
launched in. Put the keys in each server's `env` block instead: `SEMANTIC_SCHOLAR_API_KEY` for `paper_search` and
`citation_tool`, `GITHUB_TOKEN` for `github_tool`. Both are optional; leave out any you don't have. No LLM key is needed.

Add the other four the same way. Then choose the `literature_review` prompt in Claude Desktop. To debug a single server, use `make inspector` (MCP Inspector).

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| UI: "Cannot reach the backend API" / `ConnectError ... actively refused` | The API isn't running on port 8000. Start `ra-api` in its own terminal and keep it open. If it exits, the error is in that terminal. |
| API log: errors connecting to `127.0.0.1:810x` | The MCP servers aren't running. Start `ra-servers`, or set `MCP_IN_PROCESS=true` in `.env`. |
| "This job is not known to the API" | The API restarted while the job was running (in-progress jobs live in memory). Finished jobs are saved and still load. |
| Warnings like `semantic_scholar: HTTP 429` or `arxiv: HTTP 429` | The source refused the search (rate limit), so the review was built from the other source only. For Semantic Scholar, add `SEMANTIC_SCHOLAR_API_KEY` (see Quick start). arXiv has no keys; its limit resets after a few minutes. For GitHub errors in code checks, add `GITHUB_TOKEN`. |
| `ra-api` / `ra-servers` not found | The venv isn't active in that terminal, or you didn't run `pip install -e .`. |
| Ask tab: "Voice input is not installed" or "Reading aloud is not installed" | Run `pip install -e ".[voice]"` in the environment that runs `ra-api`, then restart it. |
| Ask tab: recording or *Listen* fails with "Not Found" | `ra-api` was started before the feature existed. Restart it. |
| Ask tab: "This API version has no chat endpoint yet" | `ra-api` was started before the chat feature existed. Restart it. |

---

## Testing and evaluation

```bash
pytest -q        # 92 tests, all passing, ~3 min, no network or API keys needed
```

* **MCP servers** are tested through a real MCP client session against recorded API responses (arXiv Atom XML, Semantic Scholar, GitHub), a generated PDF and a LaTeX source bundle.
* **The whole multi-agent graph** runs end-to-end with a scripted chat model. That covers the Researcher agent's real tool calls, a hallucinated paper id being dropped, the human-approval interrupt, an invented evidence quote being caught, an invalid citation `[7]` triggering exactly one rewrite, and a paper's own reference number `[23]` (copied into the comparison table) *not* triggering one.
* **Follow-up chat:** full-text lookups by source number, invalid source numbers, paper reference numbers in passages, history saved and summarised, the lookup limit, and the chat API endpoints.
* **Voice input:** the transcription endpoint and its errors, with a fake speech model; the transcript must land in the chat box unsent.
* **Reading aloud:** Markdown to speakable text, splitting, the endpoint, the verified model download and the Listen button, with a fake voice.
* **Voice mode:** speech starts before the answer is finished, details stay silent, and a broken voice or a listener who leaves doesn't break the chat.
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

Results: mean of 3 runs, with the range across runs in brackets (2026-12-27, `--max-papers 6`):

| question | cand. recall | sel. recall | grounding | citations valid | citation coverage | repo acc. | tokens | s |
|---|---|---|---|---|---|---|---|---|
| efficient-attention | 0.50 [0.50–0.50] | 0.78 [0.67–0.83] | 0.95 [0.91–1.0] | 3/3 | 1.0 | 1.0 [1.0–1.0] | 126k | 172 |
| rag | 0.53 [0.40–0.60] | 0.60 [0.60–0.60] | 0.91 [0.85–1.0] | 3/3 | 1.0 | –* | 118k | 181 |
| peft | 0.47 [0.40–0.60] | 0.67 [0.40–0.80] | 0.96 [0.94–1.0] | 3/3 | 1.0 | 0.67 [0.60–0.75] | 122k | 162 |

\* None of the selected papers has a known official repo in the benchmark (DPR and Self-RAG weren't selected).

Selection recall is higher than candidate recall because the Researcher agent finds missing key papers
with its own tool calls. The PEFT repo misses are Prompt Tuning (2 of 3 runs: GitHub search doesn't
return `google-research/prompt-tuning` for its title or arXiv id) and BitFit (2 of 3 runs).

Each run also writes `evals/results/eval_<time>_details.json` with the queries, the selected and missed
key papers, the repos found, every result that failed grounding (with its evidence quote) and all errors.
Results vary from run to run, so compare changes over several runs.

---

## Project structure

```
src/research_assistant/
  clients/        arXiv, Semantic Scholar, GitHub clients (rate limiting, retries)
  parsing/        PDF sections, LaTeX equations, section-aware chunking
  rag/            Chroma store + embedders
  mcp_servers/    the 6 MCP servers + run_all
  agents/         LangGraph workflow, follow-up chat agent, prompts, schemas, MCP client, runner
  api/            FastAPI backend
  voice.py        local speech-to-text for the Ask tab
  voice_mode.py   speaks an answer while the agent is still writing it
  speech.py       local text-to-speech: Markdown to speakable text, Kokoro
  analysis.py     deterministic comparison, grounding and citation checks
frontend/         Streamlit UI (app.py), the mic button with silence detection (mic_button.js), the Listen button (speaker_button.js), voice mode playback (voice_parts.js)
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
* Typed chat answers arrive in one piece; only voice mode streams them.
* Ideas: web search (e.g. Tavily) to find official code linked from project pages, export to LaTeX/Overleaf,
  scheduled "what's new on my topic" digests, LangSmith tracing dashboards, MCP OAuth for remote deployment.

## License

MIT
