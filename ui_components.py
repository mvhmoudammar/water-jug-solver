"""Reusable rendering functions. They draw data and contain no search logic."""
from __future__ import annotations

from html import escape
from typing import List, Optional

import streamlit as st

from solver_engine import Problem, SearchResult, State

CSS = """
<style>
.block-container {max-width: 880px; padding-top: 3rem; padding-bottom: 4rem;}
.wj-jugs {display:flex; justify-content:center; align-items:flex-end; gap:72px; margin:24px 0 12px;}
.wj-jug {display:flex; flex-direction:column; align-items:center; gap:8px;}
.wj-vessel {position:relative; width:120px; border:2px solid #94a3b8; border-top:none;
  border-radius:4px 4px 22px 22px; background:#f8fafc; overflow:hidden;}
.wj-vessel.hit {border-color:#059669; box-shadow:0 0 0 4px #d1fae5;}
.wj-water {position:absolute; left:0; right:0; bottom:0; background:linear-gradient(#7dd3fc,#0284c7);}
.wj-target {position:absolute; left:0; right:0; border-top:2px dashed #059669;}
.wj-name {font-weight:600; color:#0f172a;}
.wj-volume {font-size:1.35rem; font-weight:600; color:#0f172a;}
.wj-muted {font-size:.85rem; color:#64748b;}
.wj-badge {font-size:.8rem; font-weight:600; color:#047857; min-height:1.2rem;}
.wj-card {border:1px solid #e2e8f0; border-radius:14px; padding:20px 22px; min-height:190px;
  margin-bottom:12px; background:#ffffff;}
.wj-title {font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:#64748b; margin-bottom:14px;}
.wj-stats {display:flex; justify-content:space-between; gap:12px;}
.wj-big {font-size:1.7rem; font-weight:600; color:#0f172a; line-height:1.2;}
.wj-table {width:100%; border-collapse:collapse; font-size:.92rem; color:#0f172a;}
.wj-table th, .wj-table td {text-align:left; padding:10px 8px; border:none; border-bottom:1px solid #e2e8f0;}
.wj-table th {color:#64748b; font-weight:500;}
.wj-table tr.selected td {background:#f0f9ff;}
</style>
"""


def inject_styles() -> None:
    """Add the page-wide CSS. Call once per script run."""
    st.markdown(CSS, unsafe_allow_html=True)


def _html(markup: str) -> None:
    """Render HTML. Markup is built without indentation so Markdown keeps it as HTML."""
    st.markdown(markup, unsafe_allow_html=True)


def _jug_html(name: str, volume: int, capacity: int, target: int, largest: int) -> str:
    """Build one jug. Its height scales with capacity relative to the larger jug."""
    height = 110 + int(130 * capacity / largest)
    fill = 100 * volume / capacity
    hit = volume == target
    line = ""
    if 0 < target <= capacity:
        # Keep the line visible when the target equals the capacity.
        line = f'<div class="wj-target" style="bottom:min({100 * target / capacity:.2f}%, calc(100% - 2px))"></div>'
    return (
        '<div class="wj-jug">'
        f'<div class="wj-badge">{"✓ Target reached" if hit else ""}</div>'
        f'<div class="wj-vessel{" hit" if hit else ""}" style="height:{height}px" '
        f'role="img" aria-label="{name}: {volume} of {capacity} litres">'
        f'<div class="wj-water" style="height:{fill:.2f}%"></div>{line}</div>'
        f'<div class="wj-name">{name}</div>'
        f'<div class="wj-volume">{volume} L / {capacity} L</div>'
        f'<div class="wj-muted">{fill:.0f}% full</div>'
        '</div>'
    )


def render_jugs(problem: Problem, state: State) -> None:
    """Draw both jugs for the given state, with the target marked as a dashed line."""
    largest = max(problem.cap1, problem.cap2)
    jugs = _jug_html("Jug 1", state[0], problem.cap1, problem.target, largest)
    jugs += _jug_html("Jug 2", state[1], problem.cap2, problem.target, largest)
    _html(f'<div class="wj-jugs">{jugs}</div>')
    _html(f'<div class="wj-muted" style="text-align:center">Dashed line: target of {problem.target} L</div>')


def _stat(label: str, value: str) -> str:
    """Build a single labelled number."""
    return f'<div><div class="wj-big">{value}</div><div class="wj-muted">{label}</div></div>'


def render_results_cards(
    result: SearchResult,
    step: int,
    predicted: float,
    true_shortest: Optional[int],
    holdout_mae: float,
    in_range: bool,
) -> None:
    """Show the Performance Summary and ML card side by side."""
    left, right = st.columns(2)
    if result.weight is None:
        note = f"Algorithm: {escape(result.algorithm)}"
    else:
        note = f"Best weight w = {result.weight:g} · weight tuning {result.tuning_ms:.2f} ms"
    with left:
        _html(
            '<div class="wj-card"><div class="wj-title">Performance Summary</div>'
            '<div class="wj-stats">'
            + _stat("Steps", str(result.steps))
            + _stat("Nodes Explored", str(result.nodes_explored))
            + _stat("Time (ms)", f"{result.time_ms:.3f}")
            + f'</div><div class="wj-muted" style="margin-top:18px">{note}</div></div>'
        )
    shortest = "n/a" if true_shortest is None else str(true_shortest)
    footer = f"Typical error on unseen jug pairs: ±{holdout_mae:.1f} steps"
    if not in_range:
        footer = "⚠️ Capacities exceed the training range, so treat this estimate as unreliable."
    with right:
        _html(
            f'<div class="wj-card"><div class="wj-title">ML Remaining Steps · from step {step}</div>'
            '<div class="wj-stats">'
            + _stat("Predicted", f"{predicted:.1f}")
            + _stat("True shortest", shortest)
            + _stat("Left on this path", str(result.steps - step))
            + f'</div><div class="wj-muted" style="margin-top:18px">{footer}</div></div>'
        )


def render_comparison_table(results: List[SearchResult], selected: str) -> None:
    """Render the algorithm comparison, highlighting the selected algorithm."""
    shortest = min((r.steps for r in results if r.solved), default=None)
    rows = ""
    for r in results:
        if not r.solved:
            status = "✗ Unsolved"
        elif r.steps == shortest:
            status = "✓ Solved · shortest"
        else:
            status = f"✓ Solved · +{r.steps - shortest} steps"
        css = ' class="selected"' if r.algorithm == selected else ""
        rows += (
            f"<tr{css}><td>{escape(r.algorithm)}</td><td>{r.steps}</td>"
            f"<td>{r.nodes_explored}</td><td>{r.time_ms:.3f}</td><td>{status}</td></tr>"
        )
    _html(
        '<table class="wj-table"><thead><tr><th>Algorithm</th><th>Steps</th>'
        '<th>Nodes Explored</th><th>Time (ms)</th><th>Status</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )
