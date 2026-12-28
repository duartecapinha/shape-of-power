"""Warhead concentration visualization."""

import re

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool, NumeralTickFormatter, Range1d
from bokeh.plotting import figure

from plots.country_style import (
    FIGURE_WIDTH, apply_print_fonts, country_color, country_label, end_label, figure_title,
    label_line_ends, remove_outline,
)

FIGURE_TITLE = 'Two States Have Held Nearly All Nuclear Warheads Since 1945'

# Right margin for the names at the line ends ('USSR / Russia' is the longest),
# and the plot area that keeps the figure at FIGURE_WIDTH and its old height.
LABEL_WIDTH = 174
FRAME_WIDTH, FRAME_HEIGHT = 1043, 412

# Neutral dark for the combined line, so it belongs to neither country.
COMBINED_COLOR = '#333333'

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


def create_warhead_concentration_plot(merged_df):
    """Line chart: United States, USSR/Russia and combined shares of total warheads by year."""
    yearly = prepare_yearly_country(merged_df)
    if yearly.empty:
        return Div(text='<b>No nuclear-warhead data available.</b>')

    tmp = yearly.copy()
    tmp['country_norm'] = tmp['country'].map(normalize_country)

    total = tmp.groupby('year')[METRIC_COL].sum().reset_index(name='total_warheads')
    usa = (
        tmp[tmp['country_norm'] == UNITED_STATES]
        .groupby('year')[METRIC_COL]
        .sum()
        .reset_index(name='usa_warheads')
    )
    rf = (
        tmp[tmp['country_norm'] == RUSSIAN_FEDERATION]
        .groupby('year')[METRIC_COL]
        .sum()
        .reset_index(name='rf_warheads')
    )
    usa_rf = (
        tmp[tmp['country_norm'].isin({UNITED_STATES, RUSSIAN_FEDERATION})]
        .groupby('year')[METRIC_COL]
        .sum()
        .reset_index(name='usa_rf_warheads')
    )

    out = (
        total.merge(usa, on='year', how='left')
        .merge(rf, on='year', how='left')
        .merge(usa_rf, on='year', how='left')
        .fillna(0)
    )
    out = out[out['total_warheads'] > 0].copy()
    if out.empty:
        return Div(text='<b>No positive total warhead counts found.</b>')

    out['usa_share'] = out['usa_warheads'] / out['total_warheads']
    out['rf_share'] = out['rf_warheads'] / out['total_warheads']
    out['usa_rf_share'] = out['usa_rf_warheads'] / out['total_warheads']

    us_label = country_label('United States')
    rf_label = country_label('Russian Federation')
    usa_color = country_color('United States')
    rf_color = country_color('Russian Federation')

    source = ColumnDataSource(out)
    p = figure(
        width=FIGURE_WIDTH,
        height=480,
        # No panel title: the bold figure title above already names the chart and the line ends name the series.
        title=None,
        x_axis_label='Year',
        y_axis_label='Share of global warheads',
        y_range=Range1d(0, 1),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    usa_line = p.line(x='year', y='usa_share', source=source, line_width=3.0, color=usa_color)
    usa_pts = p.scatter(x='year', y='usa_share', source=source, size=4, color=usa_color)

    # Without this line the reader cannot see the years in which USSR/Russia held more warheads than the US.
    rf_line = p.line(x='year', y='rf_share', source=source, line_width=3.0, color=rf_color)
    rf_pts = p.scatter(x='year', y='rf_share', source=source, size=4, color=rf_color)

    usa_rf_line = p.line(x='year', y='usa_rf_share', source=source, line_width=2.6, color=COMBINED_COLOR)
    usa_rf_pts = p.scatter(x='year', y='usa_rf_share', source=source, size=4, color=COMBINED_COLOR)

    p.add_tools(HoverTool(
        renderers=[usa_pts],
        tooltips=[
            ('Year', '@year'),
            (f'{us_label} share', '@usa_share{0.0%}'),
            (f'{us_label} warheads', '@usa_warheads{0,0}'),
            ('Global warheads', '@total_warheads{0,0}'),
        ],
    ))
    p.add_tools(HoverTool(
        renderers=[rf_pts],
        tooltips=[
            ('Year', '@year'),
            (f'{rf_label} share', '@rf_share{0.0%}'),
            (f'{rf_label} warheads', '@rf_warheads{0,0}'),
            ('Global warheads', '@total_warheads{0,0}'),
        ],
    ))
    p.add_tools(HoverTool(
        renderers=[usa_rf_pts],
        tooltips=[
            ('Year', '@year'),
            (f'{us_label} + {rf_label} share', '@usa_rf_share{0.0%}'),
            (f'{us_label} + {rf_label} warheads', '@usa_rf_warheads{0,0}'),
            ('Global warheads', '@total_warheads{0,0}'),
        ],
    ))

    p.yaxis.formatter = NumeralTickFormatter(format='0%')
    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.18
    remove_outline(p)
    apply_print_fonts(p)
    # Full-width panel: room for a tick every decade.
    p.xaxis.ticker.desired_num_ticks = 8

    p.frame_width, p.frame_height = FRAME_WIDTH, FRAME_HEIGHT
    p.min_border_right = LABEL_WIDTH
    label_line_ends(
        p,
        [
            (usa_line, end_label('United States', 2014), usa_color),
            # The one panel runs from the USSR to Russia, so this line keeps both names.
            (rf_line, rf_label, rf_color),
            (usa_rf_line, 'Both combined', COMBINED_COLOR),
        ],
        Range1d(out['year'].min(), out['year'].max()), Range1d(0, 1),
    )

    title = figure_title(FIGURE_TITLE)
    return column(title, p)
