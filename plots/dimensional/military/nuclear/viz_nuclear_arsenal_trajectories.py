"""Nuclear arsenal trajectories visualization."""

import pandas as pd
from bokeh.layouts import column
from bokeh.palettes import Category10
from bokeh.models import ColumnDataSource, Div
from bokeh.plotting import figure

METRIC_COL = 'number of nuclear warheads'


def prepare_yearly_country(merged_df: pd.DataFrame) -> pd.DataFrame:
    data = merged_df[['year', 'country', METRIC_COL]].dropna(subset=['year', 'country', METRIC_COL]).copy()
    data['year'] = data['year'].astype(int)
    yearly = data.groupby(['year', 'country'], as_index=False)[METRIC_COL].mean()
    return yearly.sort_values(by=['year', 'country'])


def build_color_map(countries):
    countries = sorted(countries)
    palette = Category10[10]
    return {country: palette[idx % len(palette)] for idx, country in enumerate(countries)}


def create_nuclear_arsenal_trajectories_plot(merged_df):
    """Line plot of warheads for each nuclear state over time."""
    yearly = prepare_yearly_country(merged_df)
    positive = yearly[yearly[METRIC_COL] > 0].copy()
    if positive.empty:
        return Div(text='<b>No positive nuclear-warhead data found.</b>')

    pivot = positive.pivot_table(values=METRIC_COL, index='year', columns='country', aggfunc='mean').fillna(0)
    countries = pivot.columns.tolist()
    if not countries:
        return Div(text='<b>No nuclear states found.</b>')

    source = ColumnDataSource(pivot.reset_index())
    color_map = build_color_map(countries)

    p = figure(
        width=1200,
        height=460,
        title='Nuclear Arsenal Trajectories by State',
        x_axis_label='Year',
        y_axis_label='Number of warheads',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    for country in countries:
        p.line(
            x='year',
            y=country,
            source=source,
            line_width=2.2,
            alpha=0.9,
            color=color_map[country],
            legend_label=country.replace('_', ' '),
        )

    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.18
    p.legend.location = 'top_right'
    p.legend.click_policy = 'hide'
    p.legend.label_text_font_size = '9pt'

    title = Div(text='<h2 style="margin: 0 0 12px 0;">Nuclear Arsenal Trajectories by Country</h2>')
    return column(title, p)
