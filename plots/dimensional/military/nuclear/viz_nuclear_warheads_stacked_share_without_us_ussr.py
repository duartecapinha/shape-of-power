"""Stacked share of global nuclear arsenal excluding United States and Russian Federation."""

import re

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, NumeralTickFormatter
from bokeh.palettes import Category10
from bokeh.plotting import figure

METRIC_COL = 'number of nuclear warheads'
UNITED_STATES = 'UNITED STATES'
RUSSIAN_FEDERATION = 'RUSSIAN FEDERATION'


def prepare_yearly_country(merged_df: pd.DataFrame) -> pd.DataFrame:
    data = merged_df[['year', 'country', METRIC_COL]].dropna(subset=['year', 'country', METRIC_COL]).copy()
    data['year'] = data['year'].astype(int)
    yearly = data.groupby(['year', 'country'], as_index=False)[METRIC_COL].mean()
    return yearly.sort_values(by=['year', 'country'])


def normalize_country(country_name: str) -> str:
    out = re.sub(r'[^A-Z0-9]+', ' ', str(country_name).upper()).strip()
    return re.sub(r'\s+', ' ', out)


def build_color_map(countries):
    countries = sorted(countries)
    palette = Category10[10]
    return {country: palette[idx % len(palette)] for idx, country in enumerate(countries)}


def create_nuclear_warheads_stacked_share_without_us_ussr_plot(merged_df):
    """Stacked area chart of global nuclear-arsenal shares excluding United States and Russian Federation."""
    yearly = prepare_yearly_country(merged_df)
    positive = yearly[yearly[METRIC_COL] > 0].copy()
    if positive.empty:
        return Div(text='<b>No positive nuclear-warhead data found.</b>')

    # Keep global totals before exclusion so displayed shares are of the full world arsenal.
    pivot_all = positive.pivot_table(values=METRIC_COL, index='year', columns='country', aggfunc='mean').fillna(0)
    global_totals = pivot_all.sum(axis=1)

    positive['country_norm'] = positive['country'].map(normalize_country)
    excluded = {UNITED_STATES, RUSSIAN_FEDERATION}
    filtered = positive[~positive['country_norm'].isin(excluded)].copy()
    if filtered.empty:
        return Div(text='<b>No nuclear states remain after excluding United States and Russian Federation.</b>')

    pivot = filtered.pivot_table(values=METRIC_COL, index='year', columns='country', aggfunc='mean').fillna(0)
    shares = pivot.div(global_totals.where(global_totals != 0), axis=0).fillna(0)
    countries = shares.columns.tolist()
    if not countries:
        return Div(text='<b>No nuclear states found after exclusion.</b>')

    source = ColumnDataSource(shares.reset_index())
    color_map = build_color_map(countries)

    p = figure(
        width=1200,
        height=460,
        title='Global Nuclear Arsenal Shares by Country (Excluding United States and Russian Federation)',
        x_axis_label='Year',
        y_axis_label='Share of global arsenal (excluding United States and Russian Federation)',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p.varea_stack(
        stackers=countries,
        x='year',
        source=source,
        color=[color_map[c] for c in countries],
        legend_label=[c.replace('_', ' ') for c in countries],
        alpha=0.9,
    )

    p.yaxis.formatter = NumeralTickFormatter(format='0%')
    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.18
    p.legend.location = 'top_left'
    p.legend.click_policy = 'hide'
    p.legend.label_text_font_size = '9pt'

    title = Div(text='<h2 style="margin: 0 0 12px 0;">Stacked Share of Global Nuclear Arsenal (Excluding United States and Russian Federation)</h2>')
    return column(title, p)
