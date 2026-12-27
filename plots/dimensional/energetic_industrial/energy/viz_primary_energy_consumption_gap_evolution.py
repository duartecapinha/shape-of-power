"""
Primary Energy Consumption Gap Evolution
Tracks annual hierarchy metrics for primary energy consumption leadership.
"""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool, LinearAxis, Range1d
from bokeh.palettes import Blues256
from bokeh.plotting import figure


METRIC_COL = 'primary energy consumption (thousands of coal-ton equivalents)'
METRIC_LABEL = 'Primary energy consumption'


def _compute_gap_series(merged_df):
    """Compute annual gap #1-#2, gap #1-#3, and top/median ratio for primary energy consumption."""
    data = merged_df[['year', 'country', METRIC_COL]].dropna(subset=['year', 'country', METRIC_COL]).copy()
    yearly_country = data.groupby(['year', 'country'], as_index=False)[METRIC_COL].mean()

    rows = []
    for year, grp in yearly_country.groupby('year'):
        ordered = grp.sort_values(METRIC_COL, ascending=False).reset_index(drop=True)
        if len(ordered) < 3:
            continue

        top1 = float(ordered.loc[0, METRIC_COL])
        top2 = float(ordered.loc[1, METRIC_COL])
        top3 = float(ordered.loc[2, METRIC_COL])
        median = float(ordered[METRIC_COL].median())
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


def create_primary_energy_consumption_gap_evolution_plot(merged_df):
    """Create annual primary energy consumption hierarchy gap evolution plot."""
    yearly = _compute_gap_series(merged_df)
    if yearly.empty:
        return Div(text='<b>No sufficient data to compute annual primary energy consumption hierarchy gaps.</b>')

    source = ColumnDataSource(yearly)

    gap_min = min(yearly['gap_1_2'].min(), yearly['gap_1_3'].min())
    gap_max = max(yearly['gap_1_2'].max(), yearly['gap_1_3'].max())
    ratio_min, ratio_max = yearly['ratio_top_median'].min(), yearly['ratio_top_median'].max()
    gap_pad = (gap_max - gap_min) * 0.08 if gap_max > gap_min else max(gap_max * 0.1, 1)
    ratio_pad = (ratio_max - ratio_min) * 0.08 if ratio_max > ratio_min else max(ratio_max * 0.1, 0.1)

    p = figure(
        width=1200,
        height=430,
        title='Primary Energy Consumption Hierarchy Gap Evolution',
        x_axis_label='Year',
        y_axis_label=METRIC_LABEL,
        y_range=Range1d(gap_min - gap_pad, gap_max + gap_pad),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p.extra_y_ranges = {
        'ratio_axis': Range1d(ratio_min - ratio_pad, ratio_max + ratio_pad)
    }
    p.add_layout(LinearAxis(y_range_name='ratio_axis', axis_label='Top / Median Ratio'), 'right')

    p.line(
        x='year', y='gap_1_2', source=source,
        line_width=3.4, color=Blues256[235], alpha=1.0,
        legend_label='Gap #1 - #2',
    )
    gap12_points = p.scatter(
        x='year', y='gap_1_2', source=source,
        marker='circle', size=5, color=Blues256[235], alpha=1.0,
    )

    p.line(
        x='year', y='gap_1_3', source=source,
        line_width=2.4, color=Blues256[155], alpha=0.85,
        legend_label='Gap #1 - #3',
    )
    gap13_points = p.scatter(
        x='year', y='gap_1_3', source=source,
        marker='circle', size=4, color=Blues256[155], alpha=0.82,
    )

    p.line(
        x='year', y='ratio_top_median', source=source, y_range_name='ratio_axis',
        line_width=2.6, color='#0f766e', line_dash='dashed', alpha=0.9,
        legend_label='Top / median ratio',
    )
    ratio_points = p.scatter(
        x='year', y='ratio_top_median', source=source, y_range_name='ratio_axis',
        marker='diamond', size=5, color='#0f766e', alpha=0.9,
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
        text='<h2 style="margin: 0 0 12px 0;">Primary Energy Consumption Hierarchy Over Time</h2>'
    )

    return column(overall_title, p)
