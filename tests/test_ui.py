"""Streamlit UI: guidance when the API is down, plus the progress, approval and results screens (API mocked)."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import respx
import streamlit as st
from httpx import Response
from PIL import Image
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "frontend" / "app.py")
API = "http://127.0.0.1:8765"
JOB = "abcdef123456"
LORA, PREFIX = "arxiv:2106.09685", "arxiv:2101.00190"


def test_ui_when_api_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["job"] = JOB
    at.run()
    assert not at.exception
    assert any("Cannot reach the backend API" in e.value for e in at.error)


def test_ui_start_page_without_api(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value.endswith("AI Research Assistant")
    assert any("Cannot reach the backend API" in e.value for e in at.error)


# ---------------------------------------------------------------------------- mocked API

def event(node, message, second):
    return {"node": node, "message": message, "ts": f"2026-11-24T10:00:{second:02d}+00:00"}


EVENTS = [
    event("planner", "Search plan: LoRA; prefix tuning", 0),
    event("search", "30 unique candidate papers from 3 queries", 5),
    event("researcher", "Selected 2 papers after 1 extra tool calls: LoRA; Prefix-Tuning", 10),
    event("human", "Approved the selection unchanged", 12),
    event("analyst", "Analysed 'LoRA' (full_text, 12 passages, 2 results)", 20),
    event("github_agent", "LoRA: microsoft/LoRA (high) via paper link", 21),
    event("analyst", "Analysed 'Prefix-Tuning' (abstract_only, 1 passages, 1 results)", 25),
    event("github_agent", "Prefix-Tuning: no official code found via agent verification", 26),
    event("compare", "1 like-for-like result groups, 2 figures", 30),
    event("critic", "2 research gaps, 1 methodological concerns", 40),
    event("writer", "Wrote review draft (120 words)", 50),
    event("verify", "Citations valid: True, sources cited: 2/2", 51),
]

PAPERS = [
    {"paper_id": LORA, "title": "LoRA: Low-Rank Adaptation of Large Language Models", "year": 2021,
     "authors": ["Edward Hu", "Yelong Shen"], "venue": "ICLR", "citation_count": 9000,
     "url": "https://arxiv.org/abs/2106.09685", "pdf_url": "https://arxiv.org/pdf/2106.09685",
     "selection": {"role": "seminal", "reason": "Introduced low-rank adapters."}},
    {"paper_id": PREFIX, "title": "Prefix-Tuning: Optimizing Continuous Prompts", "year": 2021,
     "authors": ["Xiang Lisa Li"], "venue": None, "citation_count": 3000,
     "selection": {"role": "alternative_approach", "reason": "Prompt-based alternative."}},
]


def analysis(pid, title, category, level, results):
    return {"paper_id": pid, "title": title, "problem": "Fine-tuning is expensive.", "approach_category": category,
            "methodology": "Train a small number of extra parameters.", "key_contributions": ["Cheap tuning"],
            "key_equations": ["h = W_0 x + BAx"] if pid == LORA else [], "datasets": ["GLUE (MNLI)"],
            "metrics": ["accuracy"], "baselines": ["full fine-tuning"], "compute": None,
            "limitations": ["Only tested on English"], "evidence_level": level, "results": results}


def res(value, method, evidence):
    return {"dataset": "GLUE (MNLI)", "metric": "accuracy", "value": value, "method": method,
            "is_proposed_method": True, "higher_is_better": True, "evidence": evidence}


RESULT = {
    "question": "How do parameter-efficient fine-tuning methods compare?",
    "plan": {"restated_question": "Compare PEFT methods", "sub_questions": ["Which is most accurate?"],
             "search_queries": ["LoRA", "prefix tuning"], "inclusion_criteria": ["PEFT method"], "year_from": None},
    "candidates": [{**p, "hits": 2, "best_score": 0.03} for p in PAPERS]
                  + [{"paper_id": "arxiv:2305.14314", "title": "QLoRA", "year": 2023, "citation_count": 2000,
                      "hits": 1, "best_score": 0.01}],
    "selected": PAPERS,
    "analyses": [
        analysis(LORA, PAPERS[0]["title"], "low-rank adaptation", "full_text",
                 [res(90.7, "LoRA", "LoRA reaches 90.7 on MNLI"), res(88.0, "LoRA-small", "an invented quote")]),
        analysis(PREFIX, PAPERS[1]["title"], "prompt tuning", "abstract_only", [res(86.2, "Prefix", "86.2 accuracy")]),
    ],
    "grounding": [
        {"paper_id": LORA, "n_results": 2, "n_grounded": 1, "grounding_rate": 0.5,
         "ungrounded": [{"dataset": "GLUE (MNLI)", "metric": "accuracy", "value": 88.0, "support": 0.1}]},
    ],
    "code_reports": [
        {"paper_id": LORA, "code_available": True, "official_repo": "microsoft/LoRA", "confidence": "high",
         "evidence": "The paper links this repository.", "reproducibility_score": 85, "notes": ["Has a dependency file"],
         "other_implementations": ["huggingface/peft"]},
        {"paper_id": PREFIX, "code_available": False, "official_repo": None, "confidence": "none",
         "evidence": "No candidate repositories found.", "reproducibility_score": None, "notes": [],
         "other_implementations": []},
    ],
    "comparison": {
        "rows": [{"paper_id": a, "title": t, "approach_category": c, "datasets": ["GLUE (MNLI)"], "metrics": ["accuracy"],
                  "baselines": ["full fine-tuning"], "compute": None, "n_results": 1, "evidence_level": "full_text",
                  "code_available": a == LORA}
                 for a, t, c in [(LORA, "LoRA", "low-rank adaptation"), (PREFIX, "Prefix-Tuning", "prompt tuning")]],
        "approach_categories": {"low-rank adaptation": [LORA], "prompt tuning": [PREFIX]},
        "shared_datasets": {"GLUE (MNLI)": [LORA, PREFIX]},
        "markdown_table": "| Paper |\n|---|\n| LoRA |",
    },
    "result_groups": [{"dataset": "GLUE (MNLI)", "metric": "accuracy", "higher_is_better": True, "n_papers": 2,
                       "entries": [{"paper_id": LORA, "title": "LoRA", "method": "LoRA", "value": 90.7},
                                   {"paper_id": PREFIX, "title": "Prefix", "method": "Prefix", "value": 86.2}]}],
    "figures": [{"path": "data/plots/plot_aaaaaaaaaaaa.png", "caption": "accuracy on GLUE", "number": 1,
                 "filename": "plot_aaaaaaaaaaaa.png"}],
    "critique": {
        "research_gaps": [{"gap": f"No study at 70B scale for {LORA}", "evidence": f"{PREFIX} tested small models",
                           "paper_ids": [LORA, PREFIX], "suggested_direction": "Scale up"}],
        "limitations": [{"paper_id": PREFIX, "limitation": "Abstract-only evidence", "severity": "major"},
                        {"paper_id": LORA, "limitation": "English only", "severity": "minor"}],
        "contradictions": [], "methodological_concerns": ["Different baselines"],
        "reproducibility_summary": f"{LORA} has official code.", "future_directions": ["Combine methods"],
    },
    "references": {"markdown": "[1] Hu et al.\n[2] Li et al.", "bibtex": "@article{hu2021lora,\n  title = {LoRA}\n}"},
    "review": ("# Literature Review: PEFT\n\n## Introduction\n\nLoRA adds low-rank adapters [1].\n\n"
               "Prefix tuning learns prompts [2], and both beat baselines [1, 2].\n\n"
               "## Experimental Results\n\n![Figure 1: accuracy](plots/plot_aaaaaaaaaaaa.png)\n\n"
               "## References\n\n[1] Hu et al.\n[2] Li et al.\n"),
    "citation_check": {"valid": True, "cited_sources": [1, 2], "invalid_citations": [], "uncited_sources": []},
    "metrics": {"n_papers": 2, "n_analysed": 2, "n_full_text": 1, "n_with_code": 1, "evidence_grounding_rate": 0.667,
                "citation_validity": True, "citation_coverage": 1.0, "review_words": 120, "revisions": 0},
    "events": EVENTS,
    "errors": ["code check arxiv:2101.00190: timeout"],
}


def png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, format="PNG")
    return buf.getvalue()


def status(state, events, interrupt=None):
    return {"job_id": JOB, "question": RESULT["question"], "status": state, "events": events,
            "n_events": len(events), "interrupt": interrupt, "metrics": None, "error": None}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("API_URL", API)
    with respx.mock(base_url=API, assert_all_called=False) as mock:
        mock.get("/research").mock(return_value=Response(200, json=[
            {"job_id": JOB, "question": RESULT["question"], "status": "done", "created_at": "2026-11-24T10:00:00+00:00"}]))
        mock.get(f"/research/{JOB}/chat").mock(return_value=Response(200, json={"messages": []}))
        mock.get(f"/plots/{RESULT['figures'][0]['filename']}").mock(
            return_value=Response(200, content=png(), headers={"content-type": "image/png"}))
        yield mock


def open_job() -> AppTest:
    """Open the Research page the way a shareable link does: ?job=<id>."""
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["job"] = JOB
    return at.run()


def test_ui_start_research_opens_the_research_page(api):
    start = api.post("/research").mock(return_value=Response(202, json={"job_id": JOB, "status": "queued"}))
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("running", EVENTS[:2])))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Recent reviews" in h.value for h in at.subheader)
    at.text_area(key="question").set_value("How do adapters compare to LoRA for LLM fine-tuning?").run()
    next(b for b in at.button if b.label == "Start research").click().run()
    assert not at.exception
    assert start.called and b'"require_approval":true' in start.calls.last.request.content
    assert at.session_state["job_id"] == JOB
    assert at.query_params["job"] == JOB
    assert at.get("progress")  # the Research page with the live progress bar


def test_ui_ask_again_fills_the_new_research_form(api):
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("done", EVENTS)))
    api.get(f"/research/{JOB}/result").mock(return_value=Response(200, json=RESULT))
    at = open_job()
    next(b for b in at.button if b.label == "Ask again").click().run()
    assert not at.exception
    assert at.text_area(key="question").value == RESULT["question"]


def test_ui_source_opens_paper_dialog(api):
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("done", EVENTS)))
    api.get(f"/research/{JOB}/result").mock(return_value=Response(200, json=RESULT))
    at = open_job()
    assert not any(md.value.startswith("### [2]") for md in at.markdown)
    at.button(key="source_2").click().run()
    assert not at.exception
    assert any(md.value.startswith(f"### [2] {PAPERS[1]['title']}") for md in at.markdown)
    at.run()  # any later rerun leaves the dialog closed
    assert not any(md.value.startswith("### [2]") for md in at.markdown)


def test_ui_results_page(api):
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("done", EVENTS)))
    api.get(f"/research/{JOB}/result").mock(return_value=Response(200, json=RESULT))
    at = open_job()
    assert not at.exception
    assert len(at.tabs) == 8
    labels = {m.label: m.value for m in at.metric}
    assert labels["Papers analysed"] == "2/2"
    assert labels["Evidence grounding"] == "67%"
    assert any("LoRA adds low-rank adapters [1]" in md.value for md in at.markdown)
    # paper ids in LLM text are shown as citation numbers
    assert any("No study at 70B scale for [1]" in md.value for md in at.markdown)

    # "By source" reading mode: only the passages citing the chosen paper, with its citation highlighted
    at.button_group(key="review_mode").set_value("By source").run()
    at.radio(key="review_source").set_value(2).run()
    assert not at.exception
    assert any("1 passage citing [2]" in c.value for c in at.caption)
    assert any("**:blue[[2]]**" in md.value and "LoRA adds" not in md.value for md in at.markdown)

    at.button_group(key="review_mode").set_value("Section").run()
    at.radio(key="review_section").set_value(1).run()
    at.toggle(key="result_proposed").set_value(True).run()
    assert not at.exception


def test_ui_approval_page(api):
    interrupt = {
        "type": "approve_papers",
        "selected": [{"paper_id": p["paper_id"], "title": p["title"], "year": p["year"],
                      "reason": p["selection"]["reason"]} for p in PAPERS],
        "candidates": RESULT["candidates"],
    }
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("awaiting_approval", EVENTS[:3], interrupt)))
    approve = api.post(f"/research/{JOB}/approve").mock(return_value=Response(200, json={"status": "resuming"}))
    at = open_job()
    assert not at.exception
    button = next(b for b in at.button if b.label.startswith("Approve 2 papers"))
    button.click().run()
    assert not at.exception
    assert approve.called
    assert approve.calls.last.request.content == b'{"paper_ids":[]}'  # unchanged selection


def test_ui_progress_page(api):
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("running", EVENTS[:5])))
    at = open_job()
    assert not at.exception
    bar = at.get("progress")[0]
    assert "Analysed 1/2 papers" in bar.proto.text
    assert any("Analysed 'LoRA'" in md.value for md in at.markdown)


def done_job(api):
    api.get(f"/research/{JOB}").mock(return_value=Response(200, json=status("done", EVENTS)))
    api.get(f"/research/{JOB}/result").mock(return_value=Response(200, json=RESULT))


def test_ui_ask_tab(api):
    done_job(api)
    history = [{"role": "user", "content": "What rank does LoRA use?", "ts": "t"},
               {"role": "assistant", "content": "LoRA uses rank r = 8 [1].", "ts": "t",
                "steps": [{"tool": "search_full_text", "args": {"query": "rank r", "source": 1}}]}]
    api.get(f"/research/{JOB}/chat").mock(return_value=Response(200, json={"messages": history}))
    ask = api.post(f"/research/{JOB}/chat").mock(return_value=Response(200, json=history[1]))
    at = open_job()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert any("Searched the full text of [1] for “rank r”" in md.value for md in at.markdown)

    at.chat_input(key="chat_input").set_value("Which datasets did [2] use?").run()
    assert not at.exception
    assert ask.called and ask.calls.last.request.content == b'{"message":"Which datasets did [2] use?"}'
    # the new turn is drawn in place below the saved history, without a page rerun
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]
    assert any("Which datasets did [2] use?" in md.value for md in at.markdown)


def test_ui_ask_error_does_not_break_other_tabs(api):
    done_job(api)
    api.post(f"/research/{JOB}/chat").mock(return_value=Response(502, json={"detail": "Your anthropic API key was rejected."}))
    at = open_job()
    at.chat_input(key="chat_input").set_value("Hello there?").run()
    assert not at.exception
    assert any("API key was rejected" in e.value for e in at.error)
    assert len(at.tabs) == 8 and len(at.get("download_button")) == 3  # later tabs still rendered


@pytest.fixture
def mic(monkeypatch):
    """Stands in for the browser's mic button. Like the real one, each value is delivered to one run only."""
    pending = {}

    def mount(**kwargs):
        return SimpleNamespace(audio=pending.pop("audio", None), problem=pending.pop("problem", None))

    monkeypatch.setattr("streamlit.components.v2.component",
                        lambda name, **kwargs: mount if name == "mic_button" else lambda **kwargs: None)
    return pending


def test_ui_voice_question_is_transcribed_into_the_chat_box(api, mic):
    done_job(api)
    stt = api.post(f"/research/{JOB}/transcribe").mock(
        return_value=Response(200, json={"text": "What rank does Laura use?"}))
    ask = api.post(f"/research/{JOB}/chat").mock(
        return_value=Response(200, json={"role": "assistant", "content": "r = 8 [1].", "steps": []}))
    at = open_job()
    mic["audio"] = base64.b64encode(b"RIFF").decode()
    at.run()
    assert not at.exception
    assert stt.call_count == 1 and stt.calls.last.request.content == b"RIFF"
    assert at.chat_input(key="chat_input").proto.value == "What rank does Laura use?"
    assert not ask.called  # waits for the user to check it

    at.chat_input(key="chat_input").set_value("What rank does LoRA use?").run()
    assert not at.exception
    assert ask.calls.last.request.content == b'{"message":"What rank does LoRA use?"}'
    assert stt.call_count == 1


@pytest.mark.parametrize("sent, response, shown", [
    ({"audio": "UklGRg=="}, Response(503, json={"detail": "Voice input is not installed."}), "Voice input is not installed"),
    ({"audio": "UklGRg=="}, Response(200, json={"text": ""}), "No speech was heard"),
    ({"problem": "blocked"}, None, "blocked the microphone"),
])
def test_ui_voice_problems_leave_the_chat_usable(api, mic, sent, response, shown):
    done_job(api)
    stt = api.post(f"/research/{JOB}/transcribe").mock(return_value=response)
    at = open_job()
    mic.update(sent)
    at.run()
    assert not at.exception
    assert any(shown in e.value for e in [*at.error, *at.warning])
    assert stt.called == ("audio" in sent)
    assert at.chat_input(key="chat_input") and len(at.tabs) == 8


def test_ui_reads_an_answer_aloud(api, monkeypatch):
    done_job(api)
    history = [{"role": "user", "content": "Rank?", "ts": "t"}, {"role": "assistant", "content": "Rank 8 [1].", "ts": "t"}]
    api.get(f"/research/{JOB}/chat").mock(return_value=Response(200, json={"messages": history}))
    speech = api.post("/speech").mock(side_effect=[
        Response(200, json={"audio": "UklGRg==", "parts": 1}), Response(503, json={"detail": "Reading aloud is not installed."})])
    wants, shown = [], []

    def mount(key, data, on_want_change):  # the browser side: its trigger's callback runs before the script
        shown.append((key, data))
        if wants:
            st.session_state[key] = {"want": wants.pop()}
            on_want_change()
            del st.session_state[key]

    monkeypatch.setattr("streamlit.components.v2.component",
                        lambda name, **kwargs: mount if name == "speaker_button"
                        else lambda **kwargs: SimpleNamespace(audio=None, problem=None))
    at = open_job()
    assert shown == [(f"speaker_{JOB}_1", None)]  # only the answer gets a button
    wants.append({"part": 0, "request": "r1"})
    at.run()
    at.run()
    assert not at.exception and not at.error
    assert speech.calls.last.request.content == b'{"text":"Rank 8 [1].","part":0}'
    assert shown[-1][1] == {"request": "r1", "error": None, "audio": "UklGRg==", "parts": 1}

    wants.append({"part": 0, "request": "r2"})
    at.run()
    at.run()
    assert any("Reading aloud is not installed" in e.value for e in at.error)
    assert at.chat_input(key="chat_input") and len(at.tabs) == 8


def test_ui_voice_mode_sends_and_speaks_at_once(api, monkeypatch):
    done_job(api)
    pending, parts = {}, []

    def component(name, **kwargs):
        if name == "mic_button":
            return lambda **kw: SimpleNamespace(audio=pending.pop("audio", None), problem=None)
        return (lambda key, data: parts.append(data)) if name == "voice_part" else (lambda **kw: None)

    monkeypatch.setattr("streamlit.components.v2.component", component)
    warm = api.post("/voice/warmup").mock(return_value=Response(202, json={"status": "loading"}))
    api.post(f"/research/{JOB}/transcribe").mock(return_value=Response(200, json={"text": "What rank?"}))
    reply = {"role": "assistant", "content": "Rank 8 [1].", "steps": [], "ts": "t"}
    events = [{"type": "step", "tool": "get_equations", "args": {"source": 1}}, {"type": "audio", "audio": "AAA="},
              {"type": "text", "delta": "Hm."}, {"type": "reset"}, {"type": "text", "delta": "Rank 8 [1]."},
              {"type": "done", "message": reply}, {"type": "audio", "audio": "BBB="}]
    ask = api.post(f"/research/{JOB}/chat/voice").mock(
        return_value=Response(200, text="".join(json.dumps(e) + "\n" for e in events)))
    at = open_job()
    assert not warm.called
    at.toggle(key="voice_mode").set_value(True).run()
    assert warm.called
    pending["audio"] = "UklGRg=="
    at.run()
    assert not at.exception and not at.error
    assert ask.calls.last.request.content == b'{"message":"What rank?"}'  # sent without pressing Enter
    assert [(p["index"], p["audio"]) for p in parts] == [(0, "AAA="), (1, "BBB=")]
    assert parts[0]["turn"] == parts[1]["turn"]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert any(md.value == "Rank 8 [1]." for md in at.markdown) and not any("Hm." in md.value for md in at.markdown)

    ask.mock(return_value=Response(409, json={"detail": "Still answering the previous question"}))
    at.chat_input(key="chat_input").set_value("And now?").run()
    assert any("Still answering" in e.value for e in at.error)
