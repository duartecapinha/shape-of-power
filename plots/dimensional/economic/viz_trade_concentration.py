"""
Trade Concentration Over Time
Top-1/Top-2 shares for exports and imports by year.
"""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, HoverTool, Div, Range1d
from bokeh.plotting import figure

from plots.country_style import (
    FIGURE_TITLE_PT, PANEL_TITLE_PT, TEXT_PT, label_line_ends, print_px, remove_outline,
)

FIGURE_TITLE = 'Global Trade: A Wartime US Peak, Then Lasting Diffusion (1939-2014)'

# Panel width in px; font sizes are derived from it so the text prints at ~8 pt.
FIGURE_WIDTH = 950

# Both panels show the same two quantities, so they share one encoding: one
# neutral colour family, Top 1 dark and Top 1 + 2 lighter. Not blue or any
# country colour: the leading state changes (US in 1944, China in 2014), and
# blue means the US in this chapter.
TOP1_COLOR = '#333333'
TOP2_COLOR = '#8a96a3'

# Right margin for the names at the line ends, and the plot areas that keep the
# figure at FIGURE_WIDTH and each panel at its old height.
LABEL_WIDTH = 66
FRAME_WIDTH = 818
EXPORTS_FRAME_HEIGHT, IMPORTS_FRAME_HEIGHT = 253, 213


def create_trade_concentration(merged_df):
    """
    Create two time-series plots:
    1) Top-1 and Top-2 shares of global exports
    2) Top-1 and Top-2 shares of global imports
    """
    def _prepare_top_shares(df, value_col):
        data = df[['year', 'country', value_col]].copy()
        data[value_col] = pd.to_numeric(data[value_col], errors='coerce')
        data = data.dropna(subset=['year', value_col])
        data = data[data[value_col] > 0].copy()
        yearly_totals = (
            data.groupby('year', as_index=False)[value_col]
            .sum()
            .rename(columns={value_col: 'world_total'})
        )
        data = data.merge(yearly_totals, on='year', how='left')
        data['share'] = data[value_col] / data['world_total']
        return data

    def _year_metrics(g):
        ranked = g.sort_values('share', ascending=False).reset_index(drop=True)
        top1_country = ranked.loc[0, 'country'] if len(ranked) >= 1 else 'N/A'
        top1_share = ranked.loc[0, 'share'] if len(ranked) >= 1 else 0.0
        top2_country = ranked.loc[1, 'country'] if len(ranked) >= 2 else 'N/A'
        top2_only_share = ranked.loc[1, 'share'] if len(ranked) >= 2 else 0.0
        return pd.Series(
            {
                'top1_country': top1_country,
                'top1_share': top1_share,
                'top2_country': top2_country,
                'top2_only_share': top2_only_share,
                'top2_share': top1_share + top2_only_share,
            }
        )

    export_data = _prepare_top_shares(merged_df, 'exports')
    import_data = _prepare_top_shares(merged_df, 'imports')
    export_shares = export_data.groupby('year').apply(_year_metrics).reset_index().sort_values('year')
    import_shares = import_data.groupby('year').apply(_year_metrics).reset_index().sort_values('year')

    export_source = ColumnDataSource(export_shares)
    import_source = ColumnDataSource(import_shares)

    p1 = figure(
        width=FIGURE_WIDTH,
        height=340,
        title='Share of Global Exports: Top 1 and Top 2',
        x_axis_label='Year',
        y_axis_label='Share of Global Exports',
        tools='pan,wheel_zoom,box_zoom,reset',
    )
    p1_top1 = p1.line('year', 'top1_share', source=export_source, line_width=2.5, color=TOP1_COLOR)
    p1_top2 = p1.line('year', 'top2_share', source=export_source, line_width=2.5, color=TOP2_COLOR)
    p1.add_tools(HoverTool(
        renderers=[p1_top1],
        tooltips=[
            ('Year', '@year{0}'),
            ('Top 1 country', '@top1_country'),
            ('Top 1 share', '@top1_share{0.000}'),
        ],
        mode='mouse',
    ))
    p1.add_tools(HoverTool(
        renderers=[p1_top2],
        tooltips=[
            ('Year', '@year{0}'),
            ('Top 2 country', '@top2_country'),
            ('Top 2 only share', '@top2_only_share{0.000}'),
            ('Top 1 + 2 share', '@top2_share{0.000}'),
        ],
        mode='mouse',
    ))
    p1.xgrid.visible = False
    p1.ygrid.visible = False

    p2 = figure(
        width=FIGURE_WIDTH,
        height=300,
        title='Share of Global Imports: Top 1 and Top 2',
        x_axis_label='Year',
        y_axis_label='Share of Global Imports',
        tools='pan,wheel_zoom,box_zoom,reset',
    )
    p2_top1 = p2.line('year', 'top1_share', source=import_source, line_width=2.5, color=TOP1_COLOR)
    p2_top2 = p2.line('year', 'top2_share', source=import_source, line_width=2.5, color=TOP2_COLOR)
    p2.add_tools(HoverTool(
        renderers=[p2_top1],
        tooltips=[
            ('Year', '@year{0}'),
            ('Top 1 country', '@top1_country'),
            ('Top 1 share', '@top1_share{0.000}'),
        ],
        mode='mouse',
    ))
    p2.add_tools(HoverTool(
        renderers=[p2_top2],
        tooltips=[
            ('Year', '@year{0}'),
            ('Top 2 country', '@top2_country'),
            ('Top 2 only share', '@top2_only_share{0.000}'),
            ('Top 1 + 2 share', '@top2_share{0.000}'),
        ],
        mode='mouse',
    ))
    p2.xgrid.visible = False
    p2.ygrid.visible = False

    # Print legibility only: same layout, text sized for ~8 pt at \textwidth.
    for p in (p1, p2):
        remove_outline(p)
        p.title.text_font_size = print_px(FIGURE_WIDTH, PANEL_TITLE_PT)
        p.axis.major_label_text_font_size = print_px(FIGURE_WIDTH, TEXT_PT)
        p.axis.axis_label_text_font_size = print_px(FIGURE_WIDTH, TEXT_PT)

    # Names at the line ends of both panels, not a legend. The axes keep the
    # ranges Bokeh gives them: 5% beyond the years on each side, and shares from
    # 0 to 5% above the peak.
    years = export_shares['year']
    margin = 0.05 * (years.max() - years.min())
    x_range = Range1d(years.min() - margin, years.max() + margin)
    for p, height, top1, top2, shares in (
        (p1, EXPORTS_FRAME_HEIGHT, p1_top1, p1_top2, export_shares),
        (p2, IMPORTS_FRAME_HEIGHT, p2_top1, p2_top2, import_shares),
    ):
        p.frame_width, p.frame_height = FRAME_WIDTH, height
        p.min_border_right = LABEL_WIDTH
        label_line_ends(
            p, [(top1, 'Top 1', TOP1_COLOR), (top2, 'Top 1 + 2', TOP2_COLOR)],
            x_range, Range1d(0, 1.05 * shares['top2_share'].max()), font=print_px(FIGURE_WIDTH, TEXT_PT),
        )

    overall_title = Div(
        text=(
            # Same print size as the other §5.1 titles: 20px in this 950px figure.
            f'<h2 style="margin: 0 0 12px 0; font-size: {print_px(FIGURE_WIDTH, FIGURE_TITLE_PT)};">{FIGURE_TITLE}</h2>'
        )
    )

    return column(overall_title, p1, p2)
