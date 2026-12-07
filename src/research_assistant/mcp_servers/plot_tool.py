"""MCP server: plot_tool — charts from extracted experimental results.

Each tool returns the PNG as MCP image content (so Claude Desktop shows it inline) plus a
JSON block with the saved file path (which the agents and the UI use).
"""

from __future__ import annotations

import hashlib
import json
import textwrap

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
from mcp.server.fastmcp import Image  # noqa: E402

from research_assistant.analysis import comparable_results, normalize_dataset, normalize_metric  # noqa: E402
from research_assistant.config import get_settings  # noqa: E402
from research_assistant.mcp_servers._common import WRITES_LOCAL, create_server, run_server  # noqa: E402
from research_assistant.storage import load_analyses, load_paper_meta  # noqa: E402

mcp = create_server(
    "plot_tool",
    instructions=(
        "Generate charts. plot_results charts one dataset+metric across papers (use the groups from "
        "get_comparable_results). plot_custom charts any label/value data. plot_publication_timeline "
        "shows papers by year and citations."
    ),
)

PALETTE = ["#2f6fdf", "#e3742f", "#2f9e6f", "#b54fc4", "#d1a32a", "#5b6b7f", "#cc4b5a", "#3fb3c4"]


def _save(fig, name_seed: str) -> tuple[bytes, str]:
    settings = get_settings()
    fname = f"plot_{hashlib.sha1(name_seed.encode()).hexdigest()[:12]}.png"
    path = settings.plots_dir / fname
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path.read_bytes(), str(path)


def _bar_chart(labels: list[str], values: list[float], title: str, ylabel: str, highlight_best: bool, higher_is_better: bool):
    fig, ax = plt.subplots(figsize=(max(5.5, 1.1 * len(labels) + 2), 4.2))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
    bars = ax.bar(range(len(labels)), values, color=colors, edgecolor="none", width=0.65)
    ax.set_xticks(range(len(labels)), [textwrap.fill(label, 16) for label in labels], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(textwrap.fill(title, 70), fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, values, strict=True):
        ax.annotate(f"{v:g}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    if highlight_best and values:
        best = values.index(max(values) if higher_is_better else min(values))
        bars[best].set_edgecolor("black")
        bars[best].set_linewidth(1.5)
    return fig


def _label(entry: dict) -> str:
    meta = load_paper_meta(entry["paper_id"])
    return f"{entry['method']} ({meta.year})" if meta and meta.year else entry["method"]


@mcp.tool(annotations=WRITES_LOCAL)
def plot_results(dataset: str, metric: str, paper_ids: list[str] | None = None) -> list:
    """Bar chart comparing papers' proposed methods on one dataset + metric (best bar outlined).

    Args:
        dataset: Dataset name as it appears in get_comparable_results.
        metric: Metric name as it appears in get_comparable_results.
        paper_ids: Restrict to these papers (default: all analysed papers).
    """
    groups = comparable_results(load_analyses(paper_ids), min_papers=1)
    group = next(
        (g for g in groups if normalize_dataset(g["dataset"]) == normalize_dataset(dataset)
         and g["metric"] == normalize_metric(metric)),
        None,
    )
    if not group:
        raise ValueError(f"No results found for dataset={dataset!r}, metric={metric!r}")
    labels = [_label(e) for e in group["entries"]]
    values = [e["value"] for e in group["entries"]]
    arrow = "↑ higher is better" if group["higher_is_better"] else "↓ lower is better"
    fig = _bar_chart(labels, values, f"{group['dataset']} — {group['metric']}", f"{group['metric']} ({arrow})",
                     True, group["higher_is_better"])
    png, path = _save(fig, f"{group['dataset']}|{group['metric']}|{labels}|{values}")
    info = {"path": path, "dataset": group["dataset"], "metric": group["metric"], "n_papers": len(values),
            "caption": f"{group['metric']} on {group['dataset']} as reported by each paper ({arrow})."}
    return [Image(data=png, format="png"), json.dumps(info)]


@mcp.tool(annotations=WRITES_LOCAL)
def plot_custom(labels: list[str], values: list[float], title: str, ylabel: str = "value") -> list:
    """Bar chart from arbitrary labels and values (e.g. numbers you extracted yourself)."""
    if len(labels) != len(values) or not labels:
        raise ValueError("labels and values must be non-empty and the same length")
    fig = _bar_chart(labels, values, title, ylabel, False, True)
    png, path = _save(fig, f"custom|{title}|{labels}|{values}")
    return [Image(data=png, format="png"), json.dumps({"path": path, "caption": title})]


@mcp.tool(annotations=WRITES_LOCAL)
def plot_publication_timeline(paper_ids: list[str]) -> list:
    """Scatter of papers by publication year vs. citation count (log scale)."""
    papers = [p for p in (load_paper_meta(pid) for pid in paper_ids) if p and p.year]
    if not papers:
        raise ValueError("No papers with a known year")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, p in enumerate(papers):
        unknown = p.citation_count is None
        cites = max(p.citation_count or 0, 1)  # log scale: 0 citations drawn at 1
        color = PALETTE[i % len(PALETTE)]
        ax.scatter(p.year, cites, s=60, zorder=3, color="white" if unknown else color, edgecolors=color, linewidths=1.5)
        label = textwrap.shorten(p.title, 32, placeholder="…") + (" (citations unknown)" if unknown else "")
        ax.annotate(label, (p.year, cites), fontsize=7, xytext=(5, 4), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Citations (log)")
    ax.set_title("Selected papers: year vs. citations", fontsize=11)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.get_major_locator().set_params(integer=True)
    png, path = _save(fig, f"timeline|{sorted(paper_ids)}")
    return [Image(data=png, format="png"), json.dumps({"path": path, "caption": "Publication year vs. citation count."})]


def main() -> None:
    run_server(mcp, "plot_tool")


if __name__ == "__main__":
    main()
