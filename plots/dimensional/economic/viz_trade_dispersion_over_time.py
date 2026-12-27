"""
Trade Dispersion Over Time (Exports and Imports)
Plots annual dispersion metrics to assess convergence/divergence dynamics.
"""

import pandas as pd
from bokeh.layouts import column, row
from bokeh.models import BoxAnnotation, ColumnDataSource, Div, HoverTool, Label, Range1d
from bokeh.plotting import figure
from bokeh.palettes import Blues256


def _prepare_dispersion_series(merged_df, metric_col):
    """Compute annual standard deviation and coefficient of variation for a metric."""
    data = merged_df[['year', 'country', metric_col]].dropna(subset=['year', 'country', metric_col]).copy()

    yearly_country = (
        data.groupby(['year', 'country'], as_index=False)[metric_col]
        .mean()
    )

    annual = yearly_country.groupby('year')[metric_col].agg(['mean', 'std']).reset_index()
    annual = annual.rename(columns={'mean': 'metric_mean', 'std': 'metric_std'})
    annual['cv'] = annual['metric_std'] / annual['metric_mean'].replace(0, pd.NA)
    annual = annual.dropna(subset=['metric_std', 'cv']).sort_values('year')

    return annual


def _add_period_backgrounds_and_markers(plot_obj, y_top):
    """Add historical period shading and key structural labels."""
    period_regions = [
        (1939, 1945.99, '#eaf2fb'),
        (1947, 1991.99, '#f4f8fd'),
        (1992, 2014.99, '#eaf2fb'),
    ]
    for left, right, color in period_regions:
        plot_obj.add_layout(BoxAnnotation(left=left, right=right, fill_color=color, fill_alpha=0.35, level='underlay'))

    label_y = y_top * 0.95 if y_top > 0 else y_top
    plot_obj.add_layout(Label(x=1947, y=label_y, text='1947: Cold War begins', text_font_size='9pt', text_color='#374151'))
    plot_obj.add_layout(Label(x=1991, y=label_y, text='1991: Cold War ends', text_font_size='9pt', text_color='#374151'))


def _create_metric_dispersion_over_time_plot(merged_df, metric_col, metric_label):
    """Create two-panel dispersion plot for a metric."""
    annual = _prepare_dispersion_series(merged_df, metric_col=metric_col)
    if annual.empty:
        return Div(text=f'<b>No sufficient data to compute {metric_label} dispersion series.</b>')

    source = ColumnDataSource(annual)

    std_min, std_max = annual['metric_std'].min(), annual['metric_std'].max()
    cv_min, cv_max = annual['cv'].min(), annual['cv'].max()
    std_pad = (std_max - std_min) * 0.08 if std_max > std_min else max(std_max * 0.1, 1)
    cv_pad = (cv_max - cv_min) * 0.08 if cv_max > cv_min else max(cv_max * 0.1, 0.01)
    x_min, x_max = int(annual['year'].min()), int(annual['year'].max())

    p_std = figure(
        width=590,
        height=420,
        title=f'Absolute Dispersion: {metric_label} Standard Deviation',
        x_axis_label='Year',
        y_axis_label='Standard deviation',
        x_range=Range1d(x_min, x_max),
        y_range=Range1d(std_min - std_pad, std_max + std_pad),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p_std.line(
        x='year', y='metric_std', source=source,
        line_width=3.2, color=Blues256[225], alpha=0.98,
    )
    std_points = p_std.scatter(
        x='year', y='metric_std', source=source,
        marker='circle', size=5, color=Blues256[225], alpha=0.95,
    )
    p_std.add_tools(HoverTool(
        renderers=[std_points],
        tooltips=[('Year', '@year'), (f'{metric_label} std dev', '@metric_std{0,0.00}')],
    ))

    p_cv = figure(
        width=590,
        height=420,
        title='Relative Dispersion: Coefficient of Variation',
        x_axis_label='Year',
        y_axis_label='Coefficient of variation',
        x_range=p_std.x_range,
        y_range=Range1d(cv_min - cv_pad, cv_max + cv_pad),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p_cv.line(
        x='year', y='cv', source=source,
        line_width=1.8, color=Blues256[130], alpha=0.35,
    )
    cv_points = p_cv.scatter(
        x='year', y='cv', source=source,
        marker='circle', size=3.5, color=Blues256[130], alpha=0.3,
    )

    p_cv.add_tools(HoverTool(
        renderers=[cv_points],
        tooltips=[('Year', '@year'), ('CV', '@cv{0.000}')],
    ))

    _add_period_backgrounds_and_markers(p_std, std_max + std_pad)
    _add_period_backgrounds_and_markers(p_cv, cv_max + cv_pad)

    for panel in (p_std, p_cv):
        panel.xgrid.visible = False
        panel.ygrid.grid_line_alpha = 0.18

    overall_title = Div(
        text=f'<h2 style="margin: 0 0 12px 0;">{metric_label} Dispersion Dynamics</h2>'
    )

    return column(overall_title, row(p_std, p_cv))


def create_exports_dispersion_over_time_plot(merged_df):
    """Create exports dispersion-over-time visualization."""
    return _create_metric_dispersion_over_time_plot(
        merged_df,
        metric_col='exports',
        metric_label='Exports',
    )


def create_imports_dispersion_over_time_plot(merged_df):
    """Create imports dispersion-over-time visualization."""
    return _create_metric_dispersion_over_time_plot(
        merged_df,
        metric_col='imports',
        metric_label='Imports',
    )
