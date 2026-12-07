"""Test setup: isolated data dir, offline embedder, no rate-limit sleeps, and mocked HTTP APIs."""

from __future__ import annotations

import gzip
import io
import json
import tarfile

import pymupdf
import pytest
import respx
from httpx import Response

LORA_ID = "2106.09685"
PREFIX_ID = "2101.00190"
QLORA_ID = "2305.14314"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # never pick up a developer's own .env during tests
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    from research_assistant import config
    from research_assistant.clients import arxiv, github, semantic_scholar
    from research_assistant.mcp_servers import paper_reader
    from research_assistant.rag import store

    config.get_settings.cache_clear()
    store.get_embedder.cache_clear()
    paper_reader.get_store.cache_clear()
    for limiter in (arxiv._limiter, semantic_scholar._limiter_anon, semantic_scholar._limiter_keyed,
                    github._search_limiter_anon, github._search_limiter_auth):
        monkeypatch.setattr(limiter, "min_interval", 0.0)
    yield
    config.get_settings.cache_clear()
    paper_reader.get_store.cache_clear()


# ---------------------------------------------------------------------------
# Fixture content
# ---------------------------------------------------------------------------

def arxiv_entry(arxiv_id: str, title: str, abstract: str, authors: list[str], year: int, comment: str = "") -> str:
    authors_xml = "".join(f"<author><name>{a}</name></author>" for a in authors)
    return f"""
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v2</id>
    <published>{year}-06-17T17:37:18Z</published>
    <title>{title}</title>
    <summary>{abstract}</summary>
    {authors_xml}
    <arxiv:comment>{comment}</arxiv:comment>
    <link title="pdf" href="http://arxiv.org/pdf/{arxiv_id}v2" rel="related" type="application/pdf"/>
    <category term="cs.CL"/><category term="cs.LG"/>
  </entry>"""


def arxiv_feed(*entries: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
        + "".join(entries) + "</feed>"
    )


LORA_ENTRY = arxiv_entry(
    LORA_ID, "LoRA: Low-Rank Adaptation of Large Language Models",
    "We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects "
    "trainable rank decomposition matrices into each layer of the Transformer architecture.",
    ["Edward J. Hu", "Yelong Shen", "Phillip Wallis"], 2021, comment="Code: https://github.com/microsoft/LoRA.",
)
PREFIX_ENTRY = arxiv_entry(
    PREFIX_ID, "Prefix-Tuning: Optimizing Continuous Prompts for Generation",
    "We propose prefix-tuning, a lightweight alternative to fine-tuning for natural language generation tasks.",
    ["Xiang Lisa Li", "Percy Liang"], 2021,
)


def s2_item(arxiv_id: str | None, title: str, citations: int, s2_id: str, year: int) -> dict:
    return {
        "paperId": s2_id, "title": title, "year": year, "abstract": f"Abstract of {title}.",
        "venue": "ICLR" if arxiv_id == LORA_ID else "NeurIPS",
        "externalIds": {"ArXiv": arxiv_id} if arxiv_id else {},
        "citationCount": citations, "influentialCitationCount": citations // 10,
        "authors": [{"name": "Edward J. Hu"}, {"name": "Yelong Shen"}],
        "url": f"https://www.semanticscholar.org/paper/{s2_id}", "openAccessPdf": None,
    }


S2_SEARCH = {"total": 2, "data": [
    s2_item(LORA_ID, "LoRA: Low-Rank Adaptation of Large Language Models", 9000, "a" * 40, 2021),
    s2_item(QLORA_ID, "QLoRA: Efficient Finetuning of Quantized LLMs", 2500, "b" * 40, 2023),
]}


def make_pdf() -> bytes:
    pages = [
        "LoRA: Low-Rank Adaptation of Large Language Models\nEdward J. Hu, Yelong Shen\n\nAbstract\n"
        "We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights.\n\n"
        "1 Introduction\nFine-tuning large language models is expensive. Adapting GPT-3 175B requires\n"
        "storing a full copy of the model for every task.\n\n"
        "2 Method\nWe constrain the weight update with a low-rank decomposition W = W0 + BA, where B and A\n"
        "are trainable and the rank r is much smaller than the model dimension.\n",
        "3 Experiments\nWe evaluate on the GLUE benchmark with RoBERTa base and large. LoRA achieves an\n"
        "accuracy of 87.5 on MNLI with RoBERTa base, compared with 87.6 for full fine-tuning.\n"
        "On GPT-3 175B LoRA reaches 73.4 accuracy on WikiSQL.\n\n"
        "4 Conclusion\nLoRA reduces the number of trainable parameters by 10,000 times.\n"
        "Code is available at https://github.com/microsoft/LoRA.\n\n"
        "References\n[1] A. Vaswani et al. Attention is all you need. 2017.\n",
    ]
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 60), text, fontsize=9)
    data = doc.tobytes()
    doc.close()
    return data


def make_latex_bundle() -> bytes:
    tex = r"""\documentclass{article}
\begin{document}
\section{Method}
For a pre-trained weight matrix we constrain its update by representing it with a low-rank decomposition.
\begin{equation}
h = W_0 x + \Delta W x = W_0 x + B A x \label{eq:lora}
\end{equation}
% a comment that should be ignored: \begin{equation} x \end{equation}
We use a random Gaussian initialization for A and zero for B.
\input{sections/appendix}
\end{document}"""
    appendix = r"""\section{Appendix}
The scaling factor is applied as follows.
\begin{align*}
\Delta W x \cdot \frac{\alpha}{r}
\end{align*}"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in {"main.tex": tex, "sections/appendix.tex": appendix}.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(buf.getvalue())


LORA_README = (
    "# LoRA\nThis repo contains the source code of the Python package loralib and several examples "
    f"of how to integrate it with PyTorch models. Paper: https://arxiv.org/abs/{LORA_ID}\n"
    "We release pretrained checkpoints for RoBERTa and DeBERTa.\n" + "Details. " * 300
)


@pytest.fixture
def mock_apis():
    """Mock arXiv, Semantic Scholar and GitHub with realistic responses."""
    with respx.mock(assert_all_called=False) as router:
        def arxiv_query(request):
            params = request.url.params
            if params.get("id_list"):
                ids = params["id_list"].split(",")
                entries = [e for i, e in ((LORA_ID, LORA_ENTRY), (PREFIX_ID, PREFIX_ENTRY)) if i in ids]
                return Response(200, text=arxiv_feed(*entries))
            return Response(200, text=arxiv_feed(LORA_ENTRY, PREFIX_ENTRY))

        router.get("https://export.arxiv.org/api/query").mock(side_effect=arxiv_query)
        router.get(url__regex=r"https://arxiv\.org/pdf/.*").mock(return_value=Response(200, content=make_pdf()))
        router.get(url__regex=r"https://arxiv\.org/e-print/.*").mock(return_value=Response(200, content=make_latex_bundle()))

        s2 = "https://api.semanticscholar.org/graph/v1"
        router.get(f"{s2}/paper/search").mock(return_value=Response(200, json=S2_SEARCH))
        router.get(url__regex=rf"{s2}/paper/arXiv:{LORA_ID}/citations.*").mock(return_value=Response(200, json={
            "data": [{"citingPaper": S2_SEARCH["data"][1]}]}))
        router.get(url__regex=rf"{s2}/paper/arXiv:{LORA_ID}/references.*").mock(return_value=Response(200, json={"data": []}))

        def s2_paper(request):
            if "citationStyles" in request.url.params.get("fields", ""):
                return Response(200, json={"citationStyles": {"bibtex": "@inproceedings{hu2022lora,\n title={LoRA}\n}"}})
            return Response(200, json=S2_SEARCH["data"][0])

        router.get(url__regex=rf"{s2}/paper/arXiv:{LORA_ID}(\?.*)?$").mock(side_effect=s2_paper)
        router.get(url__regex=rf"{s2}/paper/arXiv:{PREFIX_ID}(\?.*)?$").mock(return_value=Response(404, json={"error": "not found"}))

        gh = "https://api.github.com"
        router.get(f"{gh}/search/repositories").mock(return_value=Response(200, json={"items": [
            {"full_name": "microsoft/LoRA", "html_url": "https://github.com/microsoft/LoRA", "description": "LoRA",
             "stargazers_count": 11000, "pushed_at": "2026-09-01T00:00:00Z"},
            {"full_name": "someone/lora-reimpl", "html_url": "https://github.com/someone/lora-reimpl",
             "description": "unofficial", "stargazers_count": 40, "pushed_at": "2022-01-01T00:00:00Z"},
        ]}))
        router.get(f"{gh}/repos/microsoft/LoRA").mock(return_value=Response(200, json={
            "full_name": "microsoft/LoRA", "html_url": "https://github.com/microsoft/LoRA",
            "stargazers_count": 11000, "forks_count": 700, "open_issues_count": 80,
            "license": {"spdx_id": "MIT"}, "pushed_at": "2026-09-01T00:00:00Z", "archived": False}))
        router.get(f"{gh}/repos/microsoft/LoRA/readme").mock(return_value=Response(200, text=LORA_README))
        router.get(f"{gh}/repos/microsoft/LoRA/contents/").mock(return_value=Response(200, json=[
            {"name": "setup.py"}, {"name": "README.md"}, {"name": "loralib"}]))
        yield router


def structured(result) -> dict:
    """Extract the JSON payload from an MCP CallToolResult."""
    assert not result.isError, result.content[0].text if result.content else result
    if result.structuredContent is not None:
        sc = result.structuredContent
        return sc["result"] if set(sc) == {"result"} else sc
    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    return json.loads(texts[-1])
