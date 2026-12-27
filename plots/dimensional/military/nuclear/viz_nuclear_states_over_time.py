"""Nuclear states over time visualization."""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool
from bokeh.plotting import figure

METRIC_COL = 'number of nuclear warheads'


def prepare_yearly_country(merged_df: pd.DataFrame) -> pd.DataFrame:
    data = merged_df[['year', 'country', METRIC_COL]].dropna(subset=['year', 'country', METRIC_COL]).copy()
    data['year'] = data['year'].astype(int)
    yearly = data.groupby(['year', 'country'], as_index=False)[METRIC_COL].mean()
    return yearly.sort_values(by=['year', 'country'])


def create_nuclear_states_over_time_plot(merged_df):
    """Line chart: count of nuclear weapon states by year."""
    yearly = prepare_yearly_country(merged_df)
    states = (
        yearly[yearly[METRIC_COL] > 0]
        .groupby('year')['country']
        .nunique()
        .reset_index(name='nuclear_states')
    )

    if states.empty:
        return Div(text='<b>No positive nuclear-warhead data found.</b>')

    source = ColumnDataSource(states)
    p = figure(
        width=1200,
        height=420,
        title='Nuclear States Over Time',
        x_axis_label='Year',
        y_axis_label='Count of nuclear-weapon states',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )
    p.line(x='year', y='nuclear_states', source=source, line_width=3.2, color='#1f77b4')
    points = p.scatter(x='year', y='nuclear_states', source=source, size=5, color='#1f77b4')
    p.add_tools(HoverTool(renderers=[points], tooltips=[('Year', '@year'), ('Nuclear states', '@nuclear_states')]))
    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.18

    title = Div(text='<h2 style="margin: 0 0 12px 0;">Nuclear States Over Time</h2>')
    return column(title, p)
