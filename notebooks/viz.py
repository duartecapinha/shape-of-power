"""
Shared Plotly visualization theme for the modeling notebooks.

Why this exists:
    Across the modeling notebooks we want one consistent visual identity:
    same period colours everywhere, same dimension colours everywhere, same
    title / subtitle / legend / hover treatment on every chart. This module
    centralises that styling so individual cells stay focused on the data.

Usage:
    from viz import (
        PERIOD_STYLE, FEATURE_STYLE, FEATURE_ORDER,
        apply_theme, title_block, period_color, feature_color,
    )
"""

from __future__ import annotations

from typing import Iterable

import plotly.graph_objects as go

# Print sizes are shared with the Results EDA figures (one source of truth).
from plots.country_style import FIGURE_TITLE_PT, PRINT_TEXTWIDTH_PT, TEXT_PT


# --- Period identity --------------------------------------------------------
# Matches PERIOD_COLORS from pipeline.py — duplicated here so plotting code
# only needs to import from viz.

PERIOD_STYLE = {
    "WWII":          {"color": "#d62728", "cmap": "Reds"},    # red
    "Cold War":      {"color": "#1f77b4", "cmap": "Blues"},   # blue
    "Post-Cold War": {"color": "#2ca02c", "cmap": "Greens"},  # green
    "Modern":        {"color": "#9467bd", "cmap": "Purples"}, # purple (2015-2025)
}
PERIOD_ORDER = ["WWII", "Cold War", "Post-Cold War", "Modern"]


# --- Feature identity -------------------------------------------------------
# Tableau-10 palette, one hue per dimension. Dash patterns are reserved
# for the demographic pair (Population / Urban pop.) so the reader can group
# them visually — same trick as the leader-share chart.

FEATURE_STYLE = {
    "Nuclear":        {"color": "#1f77b4", "dash": "solid"},   # blue
    "Mil. expend.":   {"color": "#d62728", "dash": "solid"},   # red
    "Energy":         {"color": "#ff7f0e", "dash": "solid"},   # orange
    "Steel":          {"color": "#9467bd", "dash": "solid"},   # purple
    "Mil. personnel": {"color": "#17becf", "dash": "solid"},   # cyan
    "Exports":        {"color": "#2ca02c", "dash": "solid"},   # green
    "Imports":        {"color": "#8c564b", "dash": "solid"},   # brown
    "GDP p.c.":       {"color": "#e377c2", "dash": "solid"},   # pink
    "Population":     {"color": "#7f7f7f", "dash": "dot"},     # grey, dotted
    "Urban pop.":     {"color": "#bcbd22", "dash": "dash"},    # olive, dashed
}
FEATURE_ORDER = list(FEATURE_STYLE.keys())


# --- Country identity (used by trajectory & top-tier plots) -----------------

# Tableau 10 (author, 2026-11-29). Must match MAJOR_COLORS in plots/country_style.py.
COUNTRY_STYLE = {
    "United States":      "#4e79a7",
    "Russian Federation": "#e15759",
    "China":              "#f28e2b",
    "India":              "#59a14f",
    "United Kingdom":     "#b07aa1",
    "France":             "#76b7b2",
    "Germany":            "#9c755f",
    "Japan":              "#ff9da7",
}


# --- Helpers ----------------------------------------------------------------

def period_color(period: str) -> str:
    return PERIOD_STYLE[period]["color"]


def feature_color(feature_short: str) -> str:
    return FEATURE_STYLE[feature_short]["color"]


def title_block(title: str, subtitle: str | None = None, subtitle_size: float = 13) -> str:
    """Build a title string with an optional grey subtitle line.

    Matches the reference chart: bold title + smaller grey interpretive line.
    """
    if subtitle:
        return f"<b>{title}</b><br><span style='font-size:{subtitle_size}px;color:#555'>{subtitle}</span>"
    return f"<b>{title}</b>"


def apply_theme(
    fig: go.Figure,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    height: int = 520,
    width: int | None = 1040,
    legend: bool = True,
    margin_t: int = 110,
    subtitle_size: float = 13,
) -> go.Figure:
    """Apply the shared layout to a plotly figure.

    - simple_white template
    - bold title with optional grey subtitle
    - horizontal legend on top, click-to-isolate enabled
    - light grey y-grid, no x-grid
    - generous top margin so the title block has room to breathe
    """
    layout_updates: dict = dict(
        template="simple_white",
        height=height,
        margin=dict(t=margin_t, l=60, r=30, b=50),
        hovermode="closest",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#e8e8e8"),
    )
    if width is not None:
        layout_updates["width"] = width
    if title is not None:
        layout_updates["title"] = dict(
            text=title_block(title, subtitle, subtitle_size),
            x=0.0, xanchor="left", pad=dict(t=10, b=20),
        )
    if legend:
        layout_updates["legend"] = dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0,
            title=None,
            itemclick="toggle", itemdoubleclick="toggleothers",
        )
    else:
        layout_updates["showlegend"] = False
    fig.update_layout(**layout_updates)
    return fig


def period_shaded_regions(periods: dict, opacity: float = 0.10) -> list[dict]:
    """Return shape dicts for `add_shape` / layout.shapes to shade era backgrounds.

    Use with `fig.update_layout(shapes=...)` for a continuous-time chart.
    """
    return [
        dict(
            type="rect",
            xref="x", yref="paper",
            x0=y0 - 0.5, x1=y1 + 0.5,
            y0=0, y1=1,
            fillcolor=period_color(name),
            opacity=opacity,
            line=dict(width=0),
            layer="below",
        )
        for name, (y0, y1) in periods.items()
    ]


def period_legend_traces(periods: Iterable[str]) -> list[go.Scatter]:
    """Invisible scatter traces that produce era swatches in the legend.

    Plotly shapes don't appear in the legend; this is the standard workaround.
    """
    return [
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=12, color=period_color(p), symbol="square"),
            name=p, showlegend=True, hoverinfo="skip",
        )
        for p in periods
    ]


# --- Print sizing -----------------------------------------------------------
# The thesis figures print text at ~7.7 pt and titles at ~9.3 pt, as the
# Results §5.1 figures do. Plotly sizes are in layout px, and the layout width
# is what LaTeX scales to `include` x \textwidth, so px = pt * width / (include * 440).

def print_px(width: float, pt: float, include: float = 1.0) -> float:
    return round(pt * width / (include * PRINT_TEXTWIDTH_PT), 1)


def print_sizes(width: float, include: float = 1.0) -> tuple[float, float]:
    """(text px, title px) for a figure `width` px wide, included at `include` x \\textwidth."""
    return print_px(width, TEXT_PT, include), print_px(width, FIGURE_TITLE_PT, include)


def apply_print_fonts(fig: go.Figure, text_px: float, title_px: float) -> None:
    """Every text element at print size: ticks, axis titles, legend, annotations, title."""
    # The title block is pinned to the top of the image: left to itself, plotly
    # centres it in the top margin, which at these sizes left a gap above it and
    # pushed the subtitle into the legend. Each figure's margin_t is then sized
    # to hold the title, subtitle and legend.
    fig.update_layout(font=dict(size=text_px), legend=dict(font=dict(size=text_px)),
                      # plotly anchors a multi-line title by its first line, so the
                      # padding must clear that line's height or the top is clipped.
                      title=dict(font=dict(size=title_px), yref="container", y=1, yanchor="top",
                                 pad=dict(t=round(title_px * 1.3))))
    fig.update_xaxes(tickfont=dict(size=text_px), title_font=dict(size=text_px))
    fig.update_yaxes(tickfont=dict(size=text_px), title_font=dict(size=text_px))
    for a in fig.layout.annotations:
        a.font.size = text_px
