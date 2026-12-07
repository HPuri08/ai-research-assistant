"""PDF -> sections, using PyMuPDF text plus heading heuristics for typical paper layouts."""

from __future__ import annotations

import re

import pymupdf

from research_assistant.models import Section

KNOWN_SECTIONS = (
    "abstract", "introduction", "background", "related work", "related works", "preliminaries",
    "method", "methods", "methodology", "approach", "model", "our approach", "proposed method",
    "experiments", "experimental setup", "experimental results", "evaluation", "results",
    "analysis", "discussion", "ablation study", "ablation studies", "limitations",
    "conclusion", "conclusions", "future work", "conclusion and future work",
    "references", "bibliography", "acknowledgements", "acknowledgments", "appendix",
)
_NUMBERED = re.compile(r"^(?P<num>(\d{1,2}|[A-H]|[IVX]{1,4})(\.\d{1,2}){0,2})\.?\s+(?P<title>[A-Z][^\n]{2,70})$")
_STOP_SECTIONS = ("references", "bibliography", "acknowledgements", "acknowledgments")


def extract_pages(pdf_bytes: bytes) -> list[str]:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return [page.get_text("text") for page in doc]


def _heading(line: str) -> str | None:
    clean = line.strip()
    if not clean or len(clean) > 80:
        return None
    low = re.sub(r"[^a-z ]", "", clean.lower()).strip()
    if low in KNOWN_SECTIONS:
        return clean.title() if clean.isupper() else clean
    m = _NUMBERED.match(clean)
    if m:
        title = m.group("title").strip()
        # Reject sentences and table rows: headings are short and don't end with punctuation.
        if len(title.split()) <= 8 and not title.endswith((".", ",", ";", ":")) and not re.search(r"\d{3,}", title):
            return f"{m.group('num')} {title}"
    return None


def split_sections(text: str, drop_references: bool = True) -> list[Section]:
    sections: list[Section] = []
    current_title, buf = "Front matter", []
    for line in text.splitlines():
        heading = _heading(line)
        if heading:
            if buf and "".join(buf).strip():
                sections.append(Section(title=current_title, text=_join(buf)))
            current_title, buf = heading, []
            if drop_references and re.sub(r"[^a-z]", "", heading.lower()) in {"references", "bibliography"}:
                return sections
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        sections.append(Section(title=current_title, text=_join(buf)))
    return sections


def _join(lines: list[str]) -> str:
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks
    text = re.sub(r"(?<![.\n:])\n(?!\n)", " ", text)  # unwrap soft line breaks
    return re.sub(r"[ \t]+", " ", text).strip()


def parse_pdf(pdf_bytes: bytes) -> tuple[list[Section], int, str]:
    """Return (sections, page_count, raw_text)."""
    pages = extract_pages(pdf_bytes)
    raw = "\n".join(pages)
    sections = split_sections(raw)
    if len(sections) <= 1:  # heading detection failed: fall back to page-sized sections
        sections = [Section(title=f"Page {i + 1}", text=_join(p.splitlines())) for i, p in enumerate(pages) if p.strip()]
    return sections, len(pages), raw
