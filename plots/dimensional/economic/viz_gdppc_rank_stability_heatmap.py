"""
GDP per Capita Rank Stability Heatmap
Tracks rank positions of top countries over time.
"""

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColorBar, ColumnDataSource, Div, HoverTool, LinearColorMapper, BasicTicker
from bokeh.plotting import figure
from bokeh.palettes import Blues9
from bokeh.transform import transform


def _build_rank_grid(merged_df, top_n=10):
    """Build heatmap grid for rank stability of top countries over time."""
    data = merged_df[['year', 'country', 'gdppc']].dropna(subset=['year', 'country', 'gdppc']).copy()
    yearly_country = data.groupby(['year', 'country'], as_index=False)['gdppc'].mean()

    overall_top = (
        yearly_country.groupby('country')['gdppc']
        .mean()
        .nlargest(top_n)
        .index
        .tolist()
    )

    if not overall_top:
        return pd.DataFrame(), []

    rows = []
    for year, grp in yearly_country.groupby('year'):
        ranked = grp.sort_values('gdppc', ascending=False).reset_index(drop=True)
        rank_map = {country: rank + 1 for rank, country in enumerate(ranked['country'])}
        value_map = dict(zip(ranked['country'], ranked['gdppc']))

        for country in overall_top:
            rows.append({
                'year': int(year),
                'country': country,
                'rank': rank_map.get(country),
                'gdppc': value_map.get(country),
            })

    grid = pd.DataFrame(rows).dropna(subset=['rank'])
    country_order = (
        grid.groupby('country')['rank'].mean()
        .sort_values()
        .index
        .tolist()
    )

    return grid, country_order


def create_gdppc_rank_stability_heatmap(merged_df, top_n=10):
    """Create rank stability heatmap for GDPpc top countries over time."""
    if top_n < 5 or top_n > 15:
        raise ValueError('top_n should be between 5 and 15 for this visualization.')

    grid, country_order = _build_rank_grid(merged_df, top_n=top_n)
    if grid.empty:
        return Div(text='<b>No sufficient data to compute GDPpc rank stability heatmap.</b>')

    grid = grid.copy()
    grid['year_str'] = grid['year'].astype(str)
    years = sorted(grid['year'].unique().tolist())
    source = ColumnDataSource(grid)

    mapper = LinearColorMapper(
        palette=list(reversed(Blues9)),
        low=1,
        high=max(int(grid['rank'].max()), top_n),
    )

    p = figure(
        width=1250,
        height=470,
        title=f'GDPpc Rank Stability Heatmap (Top {top_n} Countries)',
        x_range=[str(y) for y in years],
        y_range=list(reversed(country_order)),
        x_axis_label='Year',
        y_axis_label='Country',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset,save',
    )

    p.rect(
        x='year_str',
        y='country',
        width=1,
        height=1,
        source=source,
        fill_color=transform('rank', mapper),
        line_color=None,
        fill_alpha=0.9,
    )

    color_bar = ColorBar(
        color_mapper=mapper,
        ticker=BasicTicker(desired_num_ticks=min(top_n, 10)),
        label_standoff=10,
        border_line_color=None,
        location=(0, 0),
        title='Rank (1 = highest GDPpc)',
    )
    p.add_layout(color_bar, 'right')

    p.add_tools(HoverTool(
        tooltips=[
            ('Year', '@year_str'),
            ('Country', '@country'),
            ('Rank', '@rank{0}'),
            ('GDPpc', '@gdppc{0,0.00}'),
        ]
    ))

    p.xaxis.major_label_orientation = 1.0
    p.grid.grid_line_color = None

    overall_title = Div(
        text='<h2 style="margin: 0 0 12px 0;">GDP per Capita Leadership Stability (Rank Heatmap)</h2>'
    )

    return column(overall_title, p)
