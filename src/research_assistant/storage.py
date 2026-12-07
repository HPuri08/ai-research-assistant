"""File-based storage for paper metadata, parsed papers and analyses (JSON under DATA_DIR).

Plain JSON files keep the project easy to inspect and debug. A real deployment would move
this to Postgres; the functions here are the only place that would change.
"""

from __future__ import annotations

import json
from pathlib import Path

from research_assistant.config import get_settings
from research_assistant.models import Paper, PaperAnalysis, ParsedPaper, safe_filename


def _write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)  # atomic on POSIX: readers never see half-written files


# --- paper metadata (written by paper_search, read by reader/citation tools) ---

def save_paper_meta(paper: Paper) -> None:
    _write(get_settings().papers_dir / f"{safe_filename(paper.paper_id)}.meta.json", paper.model_dump_json(indent=2))


def load_paper_meta(paper_id: str) -> Paper | None:
    path = get_settings().papers_dir / f"{safe_filename(paper_id)}.meta.json"
    return Paper.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


# --- parsed papers (paper_reader) ---

def save_parsed(parsed: ParsedPaper) -> None:
    _write(get_settings().papers_dir / f"{safe_filename(parsed.paper_id)}.parsed.json", parsed.model_dump_json(indent=2))


def load_parsed(paper_id: str) -> ParsedPaper | None:
    path = get_settings().papers_dir / f"{safe_filename(paper_id)}.parsed.json"
    return ParsedPaper.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def list_parsed() -> list[ParsedPaper]:
    return [ParsedPaper.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(get_settings().papers_dir.glob("*.parsed.json"))]


# --- analyses (comparison_tool) ---

def save_analysis(analysis: PaperAnalysis) -> Path:
    path = get_settings().analyses_dir / f"{safe_filename(analysis.paper_id)}.json"
    _write(path, analysis.model_dump_json(indent=2))
    return path


def load_analysis(paper_id: str) -> PaperAnalysis | None:
    path = get_settings().analyses_dir / f"{safe_filename(paper_id)}.json"
    return PaperAnalysis.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def load_analyses(paper_ids: list[str] | None = None) -> list[PaperAnalysis]:
    if paper_ids:
        return [a for a in (load_analysis(pid) for pid in paper_ids) if a]
    return [PaperAnalysis.model_validate(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(get_settings().analyses_dir.glob("*.json"))]
