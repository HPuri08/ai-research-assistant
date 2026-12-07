"""Equation extraction from arXiv LaTeX sources.

PDF text extraction destroys math, so for arXiv papers the reader also fetches the LaTeX
source and pulls equations from it, which is what makes the equation output usable.
"""

from __future__ import annotations

import re

from research_assistant.models import Equation

ENVIRONMENTS = ("equation", "align", "eqnarray", "gather", "multline", "displaymath")
_ENV_RE = re.compile(
    r"\\begin\{(?P<env>(" + "|".join(ENVIRONMENTS) + r")\*?)\}(?P<body>.*?)\\end\{(?P=env)\}", re.S
)
_DISPLAY_RE = re.compile(r"\\\[(?P<body>.*?)\\\]|\$\$(?P<body2>.*?)\$\$", re.S)
_LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
_SECTION_RE = re.compile(r"\\(?:sub)*section\*?\{([^}]*)\}")
_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")


def merge_sources(files: dict[str, str]) -> str:
    """Pick the main .tex file and inline \\input/\\include one level deep (enough for most papers)."""
    if not files:
        return ""
    main_name = next((n for n, t in files.items() if "\\documentclass" in t), max(files, key=lambda n: len(files[n])))
    by_stem = {n.rsplit("/", 1)[-1].removesuffix(".tex"): t for n, t in files.items()}

    def inline(match: re.Match) -> str:
        stem = match.group(1).rsplit("/", 1)[-1].removesuffix(".tex")
        return by_stem.get(stem, "")

    text = _INPUT_RE.sub(inline, files[main_name])
    return _INPUT_RE.sub(inline, text)


def _clean(body: str) -> str:
    body = _LABEL_RE.sub("", body)
    body = re.sub(r"\\(nonumber|notag)\b", "", body)
    return re.sub(r"\s+", " ", body).strip()


def _context_before(text: str, pos: int, max_chars: int = 240) -> str:
    window = text[max(0, pos - 1500):pos]
    window = re.sub(r"\\begin\{.*?\}|\\end\{.*?\}|\\(cite|ref|eqref|label)\{[^}]*\}", "", window)
    window = re.sub(r"\s+", " ", window).strip()
    sentences = re.split(r"(?<=[.!?])\s+", window)
    return " ".join(sentences[-2:])[-max_chars:]


def extract_equations(files: dict[str, str], max_equations: int = 40, min_length: int = 8) -> list[Equation]:
    text = _COMMENT_RE.sub("", merge_sources(files))
    if not text:
        return []
    section_positions = [(m.start(), m.group(1)) for m in _SECTION_RE.finditer(text)]

    def section_at(pos: int) -> str | None:
        current = None
        for start, title in section_positions:
            if start > pos:
                break
            current = title
        return current

    found: list[tuple[int, Equation]] = []
    for m in _ENV_RE.finditer(text):
        body = m.group("body")
        latex = _clean(body)
        if len(latex) >= min_length:
            label = _LABEL_RE.search(body)
            found.append((m.start(), Equation(
                latex=latex, label=label.group(1) if label else None,
                context=_context_before(text, m.start()), section=section_at(m.start()),
            )))
    for m in _DISPLAY_RE.finditer(text):
        latex = _clean(m.group("body") or m.group("body2") or "")
        if len(latex) >= min_length:
            found.append((m.start(), Equation(
                latex=latex, context=_context_before(text, m.start()), section=section_at(m.start()),
            )))

    found.sort(key=lambda x: x[0])
    seen, out = set(), []
    for _, eq in found:
        if eq.latex not in seen:
            seen.add(eq.latex)
            out.append(eq)
    return out[:max_equations]
