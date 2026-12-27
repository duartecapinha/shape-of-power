"""
CINC Leadership Gaps by Period
Shows the average yearly gap between the top 1 country and top 2 / top 3.
"""

import pandas as pd
from bokeh.models import ColumnDataSource, HoverTool, Div
from bokeh.plotting import figure
from bokeh.layouts import column
from bokeh.palettes import Blues256


PERIOD_ORDER = ['World War II (1939-1945)', 'Cold War (1947-1991)', 'Post-Cold War (1992-2014)']


def _assign_period(year):
    """Map year to period label used in the gap analysis."""
    if 1939 <= year <= 1945:
        return PERIOD_ORDER[0]
    if 1947 <= year <= 1991:
        return PERIOD_ORDER[1]
    if 1992 <= year <= 2014:
        return PERIOD_ORDER[2]
    return None


def _compute_yearly_top_gaps(merged_df):
    """
    Compute yearly CINC gaps:
    - gap_1_2: top 1 minus top 2
    - gap_1_3: top 1 minus top 3
    """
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
        countries = top3['country'].tolist()
        rows.append(
            {
                'year': int(year),
                'period': _assign_period(int(year)),
                'gap_1_2': float(scores[0] - scores[1]),
                'gap_1_3': float(scores[0] - scores[2]),
                'top1_country': str(countries[0]),
                'top2_country': str(countries[1]),
                'top3_country': str(countries[2]),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    return out[out['period'].notna()].copy()


def _summarize_gaps_by_period(yearly_gaps, agg='mean'):
    """Aggregate yearly gaps by period."""
    if yearly_gaps.empty:
        return pd.DataFrame(columns=['period', 'gap_1_2', 'gap_1_3', 'n_years'])

    grouped = yearly_gaps.groupby('period', as_index=False)
    if agg == 'median':
        summary = grouped[['gap_1_2', 'gap_1_3']].median()
    else:
        summary = grouped[['gap_1_2', 'gap_1_3']].mean()

    counts = grouped['year'].count().rename(columns={'year': 'n_years'})
    summary = summary.merge(counts, on='period', how='left')

    summary['period'] = pd.Categorical(summary['period'], categories=PERIOD_ORDER, ordered=True)
    summary = summary.sort_values('period').copy()
    summary['period'] = summary['period'].astype(str)
    return summary


def create_cinc_gap_by_period_plot(merged_df, agg='mean'):
    """
    Create a line chart comparing yearly CINC leadership gaps.

    Parameters:
    - merged_df: DataFrame with 'year', 'country', 'cinc_numeric'
    - agg: kept for backward compatibility (not used in yearly view)
    """
    yearly_gaps = _compute_yearly_top_gaps(merged_df)

    if yearly_gaps.empty:
        return Div(text='<b>No sufficient data to compute top-3 CINC gaps by period.</b>')

    source = ColumnDataSource(yearly_gaps.sort_values('year'))

    p = figure(
        width=1100,
        height=450,
        title='Annual CINC Leadership Gap (Top 1 vs Top 2 and Top 3)',
        x_axis_label='Year',
        y_axis_label='CINC Gap',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    r_gap_12_line = p.line(
        x='year',
        y='gap_1_2',
        source=source,
        line_width=4,
        color=Blues256[235],
        alpha=1.0,
        legend_label='Gap #1 - #2',
    )
    r_gap_12_points = p.scatter(
        x='year',
        y='gap_1_2',
        source=source,
        marker='circle',
        size=6,
        color=Blues256[235],
        alpha=1.0,
    )

    r_gap_13_line = p.line(
        x='year',
        y='gap_1_3',
        source=source,
        line_width=2.2,
        color=Blues256[120],
        alpha=0.5,
        legend_label='Gap #1 - #3',
    )
    r_gap_13_points = p.scatter(
        x='year',
        y='gap_1_3',
        source=source,
        marker='circle',
        size=5,
        color=Blues256[120],
        alpha=0.5,
    )

    p.add_tools(
        HoverTool(
            renderers=[r_gap_12_points],
            tooltips=[
                ('Year', '@year'),
                ('Period', '@period'),
                ('Countries (#1 vs #2)', '@top1_country vs @top2_country'),
                ('Gap #1-#2', '@gap_1_2{0.0000}'),
            ],
        )
    )
    p.add_tools(
        HoverTool(
            renderers=[r_gap_13_points],
            tooltips=[
                ('Year', '@year'),
                ('Period', '@period'),
                ('Countries (#1 vs #3)', '@top1_country vs @top3_country'),
                ('Gap #1-#3', '@gap_1_3{0.0000}'),
            ],
        )
    )

    p.xgrid.grid_line_alpha = 0.1
    p.ygrid.grid_line_alpha = 0.2

    overall_title = Div(
        text='<h2 style="margin: 0 0 12px 0;">CINC Leadership Gap Over Time</h2>'
    )

    return column(overall_title, p)
