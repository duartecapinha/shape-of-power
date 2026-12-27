"""
Scatter Plots - Key Correlations
GDP vs Military Personnel and Population vs Military Personnel for three time periods.
"""

from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, HoverTool
from bokeh.plotting import figure


METRIC_COL = 'military personnel'
METRIC_LABEL = 'Military Personnel'


def create_scatter_plot(data, x_var, y_var, title, x_label, y_label):
    """Create a scatter plot with hover tooltips."""
    plot_data = data[[x_var, y_var, 'country', 'year']].dropna().copy()

    usa_labels = {'USA', 'US', 'UNITED STATES', 'UNITED STATES OF AMERICA'}
    plot_data['point_color'] = plot_data['country'].astype(str).str.upper().map(
        lambda c: '#d62728' if c in usa_labels else 'navy'
    )

    source = ColumnDataSource(plot_data)

    p = figure(
        width=450,
        height=400,
        title=title,
        x_axis_label=x_label,
        y_axis_label=y_label,
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset',
    )

    p.scatter(
        x=x_var,
        y=y_var,
        source=source,
        size=5,
        alpha=0.6,
        color='point_color',
        marker='circle',
    )

    hover = HoverTool(tooltips=[
        ('Country', '@country'),
        ('Year', '@year{0}'),
        (x_label, f'@{{{x_var}}}{{0,0.00}}'),
        (y_label, f'@{{{y_var}}}{{0,0.00}}'),
    ])
    p.add_tools(hover)

    p.xgrid.visible = False
    p.ygrid.visible = False

    return p


def create_military_personnel_scatter_plots(merged_df):
    """Create GDP/population vs military personnel scatter plots across historical periods."""
    periods = {
        'WW2 (1939-1945)': merged_df[merged_df['year'].between(1939, 1945)].copy(),
        'Cold War (1947-1991)': merged_df[merged_df['year'].between(1947, 1991)].copy(),
        'Post-Cold War (1992-2014)': merged_df[merged_df['year'] > 1991].copy(),
    }

    gdp_mil_ww2 = create_scatter_plot(
        periods['WW2 (1939-1945)'],
        'gdppc',
        METRIC_COL,
        'WW2: GDP vs Military Personnel',
        'GDP per capita',
        METRIC_LABEL,
    )
    gdp_mil_cold = create_scatter_plot(
        periods['Cold War (1947-1991)'],
        'gdppc',
        METRIC_COL,
        'Cold War: GDP vs Military Personnel',
        'GDP per capita',
        METRIC_LABEL,
    )
    gdp_mil_post = create_scatter_plot(
        periods['Post-Cold War (1992-2014)'],
        'gdppc',
        METRIC_COL,
        'Post-Cold War: GDP vs Military Personnel',
        'GDP per capita',
        METRIC_LABEL,
    )

    pop_mil_ww2 = create_scatter_plot(
        periods['WW2 (1939-1945)'],
        'pop',
        METRIC_COL,
        'WW2: Population vs Military Personnel',
        'Population',
        METRIC_LABEL,
    )
    pop_mil_cold = create_scatter_plot(
        periods['Cold War (1947-1991)'],
        'pop',
        METRIC_COL,
        'Cold War: Population vs Military Personnel',
        'Population',
        METRIC_LABEL,
    )
    pop_mil_post = create_scatter_plot(
        periods['Post-Cold War (1992-2014)'],
        'pop',
        METRIC_COL,
        'Post-Cold War: Population vs Military Personnel',
        'Population',
        METRIC_LABEL,
    )

    overall_title = Div(
        text='<h2 style="margin: 0 0 12px 0;">Military Personnel Scatter Plots by Historical Period</h2>'
    )

    return column(
        overall_title,
        row(gdp_mil_ww2, gdp_mil_cold, gdp_mil_post),
        row(pop_mil_ww2, pop_mil_cold, pop_mil_post),
    )
