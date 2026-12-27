"""
CINC Leadership Gap Boxplot by Historical Period
Compares distributions of annual top-1 vs top-2 and top-1 vs top-3 CINC gaps across periods.
"""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool
from bokeh.plotting import figure
from bokeh.transform import dodge
from bokeh.palettes import Blues256


PERIOD_ORDER = [
    'World War II (1939-1945)',
    'Cold War (1947-1991)',
    'Post-Cold War (1992-2014)',
]
PERIOD_TICK_LABELS = {
    'World War II (1939-1945)': 'WWII\n1939-1945',
    'Cold War (1947-1991)': 'Cold War\n1947-1991',
    'Post-Cold War (1992-2014)': 'Post-Cold War\n1992-2014',
}


def _assign_period(year):
    """Assign each year to one historical period."""
    if 1939 <= year <= 1945:
        return PERIOD_ORDER[0]
    if 1947 <= year <= 1991:
        return PERIOD_ORDER[1]
    if 1992 <= year <= 2014:
        return PERIOD_ORDER[2]
    return None


def _compute_annual_gaps(merged_df):
    """Compute annual CINC gaps between top-1 vs top-2 and top-1 vs top-3 countries."""
    required_cols = {'year', 'country', 'cinc_numeric'}
    missing = required_cols - set(merged_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    yearly_country = (
        merged_df[['year', 'country', 'cinc_numeric']]
        .dropna(subset=['year', 'country', 'cinc_numeric'])
        .groupby(['year', 'country'], as_index=False)['cinc_numeric']
        .mean()
    )

    rows = []
    for year, grp in yearly_country.groupby('year'):
        top3 = grp.nlargest(3, 'cinc_numeric')
        if len(top3) < 3:
            continue

        scores = top3['cinc_numeric'].tolist()
        period = _assign_period(int(year))
        if period is None:
            continue

        rows.append(
            {
                'year': int(year),
                'period': period,
                'gap_1_2': float(scores[0] - scores[1]),
                'gap_1_3': float(scores[0] - scores[2]),
            }
        )

    return pd.DataFrame(rows)


def _build_box_stats(annual_gaps, gap_col, gap_label):
    """Build Tukey boxplot statistics per period for one gap metric."""
    stats_rows = []
    grouped = annual_gaps.groupby('period')[gap_col]

    for period in PERIOD_ORDER:
        if period not in grouped.groups:
            continue

        values = grouped.get_group(period).sort_values()
        q1 = values.quantile(0.25)
        q2 = values.quantile(0.50)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        whisker_low = values[values >= lower_bound].min()
        whisker_high = values[values <= upper_bound].max()

        stats_rows.append(
            {
                'period': period,
                'period_display': PERIOD_TICK_LABELS[period],
                'gap_label': gap_label,
                'q1': float(q1),
                'q2': float(q2),
                'q3': float(q3),
                'iqr': float(iqr),
                'whisker_low': float(whisker_low),
                'whisker_high': float(whisker_high),
                'n_years': int(values.shape[0]),
            }
        )

    return pd.DataFrame(stats_rows)


def create_cinc_gap_boxplot_by_period(merged_df):
    """
    Create side-by-side boxplots of annual CINC gaps by historical period.

    Steps:
    1) Compute yearly top-1 minus top-2 and top-1 minus top-3 CINC gaps.
    2) Group annual gaps by period.
    3) Render two boxes per period on the same figure.
    """
    annual_gaps = _compute_annual_gaps(merged_df)
    if annual_gaps.empty:
        return Div(text='<b>No sufficient data to compute annual CINC gaps.</b>')

    stats_12 = _build_box_stats(annual_gaps, gap_col='gap_1_2', gap_label='Gap #1 - #2')
    stats_13 = _build_box_stats(annual_gaps, gap_col='gap_1_3', gap_label='Gap #1 - #3')
    if stats_12.empty and stats_13.empty:
        return Div(text='<b>No sufficient data to build period boxplots.</b>')

    source_12 = ColumnDataSource(stats_12)
    source_13 = ColumnDataSource(stats_13)
    x_labels = [PERIOD_TICK_LABELS[p] for p in PERIOD_ORDER]

    y_min = min(
        stats_12['whisker_low'].min() if not stats_12.empty else float('inf'),
        stats_13['whisker_low'].min() if not stats_13.empty else float('inf'),
    )
    y_max = max(
        stats_12['whisker_high'].max() if not stats_12.empty else float('-inf'),
        stats_13['whisker_high'].max() if not stats_13.empty else float('-inf'),
    )
    y_span = max(y_max - y_min, 1e-6)
    y_pad = 0.08 * y_span

    box_offset = 0.17
    box_half_cap = 0.09
    box_width = 0.22

    p = figure(
        x_range=x_labels,
        width=1050,
        height=460,
        title='Distribution of Annual CINC Leadership Gaps by Historical Period',
        x_axis_label='Period',
        y_axis_label='CINC Gap',
        y_range=(y_min - y_pad, y_max + y_pad),
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    # Whiskers for gap #1-#2 (left box in each period)
    p.segment(
        x0=dodge('period_display', -box_offset, range=p.x_range),
        y0='whisker_high',
        x1=dodge('period_display', -box_offset, range=p.x_range),
        y1='q3',
        source=source_12,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', -box_offset, range=p.x_range),
        y0='whisker_low',
        x1=dodge('period_display', -box_offset, range=p.x_range),
        y1='q1',
        source=source_12,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', -(box_offset + box_half_cap), range=p.x_range),
        y0='whisker_high',
        x1=dodge('period_display', -(box_offset - box_half_cap), range=p.x_range),
        y1='whisker_high',
        source=source_12,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', -(box_offset + box_half_cap), range=p.x_range),
        y0='whisker_low',
        x1=dodge('period_display', -(box_offset - box_half_cap), range=p.x_range),
        y1='whisker_low',
        source=source_12,
        line_color='#1f2937',
        line_width=2,
    )

    # Whiskers for gap #1-#3 (right box in each period)
    p.segment(
        x0=dodge('period_display', box_offset, range=p.x_range),
        y0='whisker_high',
        x1=dodge('period_display', box_offset, range=p.x_range),
        y1='q3',
        source=source_13,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', box_offset, range=p.x_range),
        y0='whisker_low',
        x1=dodge('period_display', box_offset, range=p.x_range),
        y1='q1',
        source=source_13,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', box_offset - box_half_cap, range=p.x_range),
        y0='whisker_high',
        x1=dodge('period_display', box_offset + box_half_cap, range=p.x_range),
        y1='whisker_high',
        source=source_13,
        line_color='#1f2937',
        line_width=2,
    )
    p.segment(
        x0=dodge('period_display', box_offset - box_half_cap, range=p.x_range),
        y0='whisker_low',
        x1=dodge('period_display', box_offset + box_half_cap, range=p.x_range),
        y1='whisker_low',
        source=source_13,
        line_color='#1f2937',
        line_width=2,
    )

    # Boxes and median lines for #1-#2
    box_12 = p.vbar(
        x=dodge('period_display', -box_offset, range=p.x_range),
        width=box_width,
        bottom='q1',
        top='q3',
        source=source_12,
        fill_color=Blues256[170],
        fill_alpha=0.85,
        line_color='#1f2937',
        line_width=1.5,
        legend_label='Gap #1 - #2',
    )
    p.segment(
        x0=dodge('period_display', -(box_offset + box_width / 2), range=p.x_range),
        y0='q2',
        x1=dodge('period_display', -(box_offset - box_width / 2), range=p.x_range),
        y1='q2',
        source=source_12,
        line_color='#111827',
        line_width=4,
    )

    # Boxes and median lines for #1-#3
    box_13 = p.vbar(
        x=dodge('period_display', box_offset, range=p.x_range),
        width=box_width,
        bottom='q1',
        top='q3',
        source=source_13,
        fill_color=Blues256[110],
        fill_alpha=0.85,
        line_color='#1f2937',
        line_width=1.5,
        legend_label='Gap #1 - #3',
    )
    p.segment(
        x0=dodge('period_display', box_offset - box_width / 2, range=p.x_range),
        y0='q2',
        x1=dodge('period_display', box_offset + box_width / 2, range=p.x_range),
        y1='q2',
        source=source_13,
        line_color='#111827',
        line_width=4,
    )

    p.add_tools(
        HoverTool(
            renderers=[box_12],
            tooltips=[
                ('Period', '@period'),
                ('Metric', '@gap_label'),
                ('Years used', '@n_years'),
                ('Median', '@q2{0.0000}'),
                ('Q1', '@q1{0.0000}'),
                ('Q3', '@q3{0.0000}'),
                ('Whisker low', '@whisker_low{0.0000}'),
                ('Whisker high', '@whisker_high{0.0000}'),
            ]
        )
    )
    p.add_tools(
        HoverTool(
            renderers=[box_13],
            tooltips=[
                ('Period', '@period'),
                ('Metric', '@gap_label'),
                ('Years used', '@n_years'),
                ('Median', '@q2{0.0000}'),
                ('Q1', '@q1{0.0000}'),
                ('Q3', '@q3{0.0000}'),
                ('Whisker low', '@whisker_low{0.0000}'),
                ('Whisker high', '@whisker_high{0.0000}'),
            ]
        )
    )

    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.15
    p.xaxis.major_label_text_font_size = '11pt'
    p.yaxis.major_label_text_font_size = '11pt'
    p.xaxis.axis_label_text_font_size = '12pt'
    p.yaxis.axis_label_text_font_size = '12pt'


    overall_title = Div(
        text='<h2 style="margin: 0 0 12px 0;">CINC Leadership Concentration by Period (Boxplot)</h2>'
    )

    return column(overall_title, p)
