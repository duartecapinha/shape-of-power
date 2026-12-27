"""
Trade Gap Evolution (Exports and Imports)
Tracks annual hierarchy metrics for trade leadership.
"""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool, LinearAxis, Range1d
from bokeh.plotting import figure
from bokeh.palettes import Blues256


def _compute_gap_series(merged_df, metric_col):
    """Compute annual gap #1-#2, gap #1-#3, and top/median ratio for a metric."""
    data = merged_df[['year', 'country', metric_col]].dropna(subset=['year', 'country', metric_col]).copy()
    yearly_country = data.groupby(['year', 'country'], as_index=False)[metric_col].mean()

    rows = []
    for year, grp in yearly_country.groupby('year'):
        ordered = grp.sort_values(metric_col, ascending=False).reset_index(drop=True)
        if len(ordered) < 3:
            continue

        top1 = float(ordered.loc[0, metric_col])
        top2 = float(ordered.loc[1, metric_col])
        top3 = float(ordered.loc[2, metric_col])
        median = float(ordered[metric_col].median())
        if median == 0:
            continue

        rows.append({
            'year': int(year),
            'top1_country': str(ordered.loc[0, 'country']),
            'top2_country': str(ordered.loc[1, 'country']),
            'top3_country': str(ordered.loc[2, 'country']),
            'gap_1_2': top1 - top2,
            'gap_1_3': top1 - top3,
            'ratio_top_median': top1 / median,
        })

    return pd.DataFrame(rows).sort_values('year')


def _create_metric_gap_evolution_plot(merged_df, metric_col, metric_label):
    """Create annual hierarchy gap evolution plot for a metric."""
    yearly = _compute_gap_series(merged_df, metric_col=metric_col)
    if yearly.empty:
        return Div(text=f'<b>No sufficient data to compute annual {metric_label} hierarchy gaps.</b>')

    source = ColumnDataSource(yearly)

    gap_min = min(yearly['gap_1_2'].min(), yearly['gap_1_3'].min())
    gap_max = max(yearly['gap_1_2'].max(), yearly['gap_1_3'].max())
    ratio_min, ratio_max = yearly['ratio_top_median'].min(), yearly['ratio_top_median'].max()
    gap_pad = (gap_max - gap_min) * 0.08 if gap_max > gap_min else max(gap_max * 0.1, 1)
    ratio_pad = (ratio_max - ratio_min) * 0.08 if ratio_max > ratio_min else max(ratio_max * 0.1, 0.1)

    p = figure(
        width=1200,
        height=430,
        title=f'{metric_label} Hierarchy Gap Evolution',
        x_axis_label='Year',
        y_axis_label=f'{metric_label} Gap',
        y_range=Range1d(gap_min - gap_pad, gap_max + gap_pad),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p.extra_y_ranges = {'ratio_axis': Range1d(ratio_min - ratio_pad, ratio_max + ratio_pad)}
    p.add_layout(LinearAxis(y_range_name='ratio_axis', axis_label=f'Top / Median {metric_label}'), 'right')

    gap12_points = p.scatter(
        x='year', y='gap_1_2', source=source,
        marker='circle', size=5, color=Blues256[235], alpha=1.0,
    )
    p.line(
        x='year', y='gap_1_2', source=source,
        line_width=3.4, color=Blues256[235], alpha=1.0,
        legend_label='Gap #1 - #2',
    )

    gap13_points = p.scatter(
        x='year', y='gap_1_3', source=source,
        marker='circle', size=4, color=Blues256[155], alpha=0.82,
    )
    p.line(
        x='year', y='gap_1_3', source=source,
        line_width=2.4, color=Blues256[155], alpha=0.85,
        legend_label='Gap #1 - #3',
    )

    ratio_points = p.scatter(
        x='year', y='ratio_top_median', source=source, y_range_name='ratio_axis',
        marker='diamond', size=5, color='#0f766e', alpha=0.9,
    )
    p.line(
        x='year', y='ratio_top_median', source=source, y_range_name='ratio_axis',
        line_width=2.6, color='#0f766e', line_dash='dashed', alpha=0.9,
        legend_label='Top / median ratio',
    )

    p.add_tools(HoverTool(
        renderers=[gap12_points],
        tooltips=[('Year', '@year'), ('#1 vs #2', '@top1_country vs @top2_country'), ('Gap #1-#2', '@gap_1_2{0,0.00}')],
    ))
    p.add_tools(HoverTool(
        renderers=[gap13_points],
        tooltips=[('Year', '@year'), ('#1 vs #3', '@top1_country vs @top3_country'), ('Gap #1-#3', '@gap_1_3{0,0.00}')],
    ))
    p.add_tools(HoverTool(
        renderers=[ratio_points],
        tooltips=[('Year', '@year'), ('Top / median ratio', '@ratio_top_median{0.00}')],
    ))

    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.18
    p.legend.location = 'top_left'
    p.legend.click_policy = 'hide'
    p.legend.label_text_font_size = '10pt'
    p.legend.title_text_font_size = '11pt'

    overall_title = Div(
        text=f'<h2 style="margin: 0 0 12px 0;">{metric_label} Development Hierarchy Over Time</h2>'
    )

    return column(overall_title, p)


def create_exports_gap_evolution_plot(merged_df):
    """Create exports hierarchy gap evolution visualization."""
    return _create_metric_gap_evolution_plot(
        merged_df,
        metric_col='exports',
        metric_label='Exports',
    )


def create_imports_gap_evolution_plot(merged_df):
    """Create imports hierarchy gap evolution visualization."""
    return _create_metric_gap_evolution_plot(
        merged_df,
        metric_col='imports',
        metric_label='Imports',
    )
