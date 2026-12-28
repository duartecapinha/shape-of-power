"""
Total Population Annual Distribution - Top Countries by Period
Shows annual (non-cumulative) total population series for top countries
in WW2, Cold War, and Post-Cold War.
"""

import pandas as pd
from bokeh.models import NumeralTickFormatter
from bokeh.plotting import figure

from plots.country_style import (
    PANEL_HEIGHT, apply_print_fonts, assemble_figure, line_style, panel_width, remove_outline,
    shared_line_range,
)


METRIC_COL = 'total population (thousands)'
# Plotted in millions so the ticks are plain numbers.
METRIC_SCALE = 1e3
METRIC_LABEL = 'Total population\n(millions)'

FIGURE_TITLE = 'Population: China Leads Throughout, India Closes In (1939-2014)'
# Right margin per panel for the names at the line ends ('Indonesia' is the
# longest, from the Cold War on), and the plot-area width with y tick labels on
# the left panel only, measured so the figure stays at FIGURE_WIDTH.
LABEL_WIDTHS = [110, 118, 118]
SHARED_Y_FRAME_WIDTH = 268


def prepare_line_data(data, top_n=10, min_data_threshold=0.7):
    """Prepare annual line data for the top countries."""
    avg_metric = data.groupby('country')[METRIC_COL].mean().nlargest(top_n * 2)
    top_candidates = avg_metric.index.tolist()

    pivot_data = data[data['country'].isin(top_candidates)].pivot_table(
        values=METRIC_COL,
        index='year',
        columns='country',
        aggfunc='mean',
    )

    if pivot_data.empty:
        return pd.DataFrame({'year': []}), []

    total_years = len(pivot_data)
    valid_countries = []
    for country in pivot_data.columns:
        non_null_count = pivot_data[country].notna().sum()
        data_coverage = non_null_count / total_years
        if data_coverage >= min_data_threshold:
            valid_countries.append(country)

    if not valid_countries:
        return pd.DataFrame({'year': []}), []

    pivot_data = pivot_data[valid_countries]
    pivot_data = pivot_data[pivot_data.mean().nlargest(top_n).index]

    country_order = pivot_data.mean().sort_values(ascending=False).index.tolist()
    pivot_data = pivot_data[country_order]

    out = pivot_data.reset_index()
    countries = out.columns.drop('year').tolist()
    return out, countries


def create_period_plot(data, title, top_n=10):
    """Create one period annual line plot. Returns the plot and its line renderers by country."""
    df, countries = prepare_line_data(data, top_n=top_n)
    df[countries] = df[countries] / METRIC_SCALE

    p = figure(
        width=panel_width(),
        height=PANEL_HEIGHT,
        title=title,
        x_axis_label='Year',
        y_axis_label=METRIC_LABEL,
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset',
    )

    p.xgrid.visible = False
    p.ygrid.visible = False
    p.yaxis.formatter = NumeralTickFormatter(format='0,0')
    remove_outline(p)
    apply_print_fonts(p)

    renderers = {}
    for country in countries:
        renderers[country] = [p.line(x='year', y=country, source=df, **line_style(country))]

    return p, renderers


def create_total_population_distribution_plots(merged_df, top_n=10):
    """Create annual total population distribution plots for three historical periods."""
    if top_n < 1 or top_n > 10:
        raise ValueError('top_n should be between 1 and 10 for this visualization.')

    world_war = merged_df[merged_df['year'].between(1939, 1945)].copy()
    cold_war = merged_df[merged_df['year'].between(1947, 1991)].copy()
    post_cold_war = merged_df[merged_df['year'].between(1992, 2014)].copy()

    panels = [
        create_period_plot(world_war, 'World War II (1939-1945)', top_n=top_n),
        create_period_plot(cold_war, 'Cold War (1947-1991)', top_n=top_n),
        create_period_plot(post_cold_war, 'Post-Cold War (1992-2014)', top_n=top_n),
    ]
    # One scale for all periods (author, 2026-11-29), so the panels compare directly.
    return assemble_figure(
        FIGURE_TITLE, panels,
        shared_y=shared_line_range(panels), shared_y_frame_width=SHARED_Y_FRAME_WIDTH,
        label_ends=True, label_widths=LABEL_WIDTHS,
    )

