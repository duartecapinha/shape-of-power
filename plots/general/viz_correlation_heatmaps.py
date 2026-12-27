"""
Correlation Heatmaps - Three Time Periods
Shows correlations between key variables for WW2, Cold War, and Post-Cold War
"""

import math

import pandas as pd
from bokeh.plotting import figure
from bokeh.layouts import row, column
from bokeh.models import LinearColorMapper, ColorBar, BasicTicker, FactorRange, Div
from bokeh.palettes import RdBu11
from bokeh.transform import transform

from plots.country_style import FIGURE_TITLE_FONT, PANEL_TITLE_PT, print_px, remove_outline

FIGURE_TITLE = 'The Capabilities That Move Together Change with Each Era'

# Print sizing. Target width of the whole figure in px (re-measure the export
# if the layout changes); fonts are derived from it. Labels print at ~7 pt,
# smaller than the ~8 pt of the other figures, because three heatmaps share
# the text width (author, 2026-11-22).
FIGURE_WIDTH = 1400
LABEL_PT = 7
TEXT_FONT = print_px(FIGURE_WIDTH, LABEL_PT)
# Square plot area per heatmap. Row labels appear only on the left panel, and
# that freed width goes to the cells: 10 cells of 31 px leave room for the
# 45° x labels to sit side by side without touching.
FRAME_SIZE = 310
PANEL_GAP = 20
# Panels without row labels still need room on the left for the first 45°
# x labels ('GDP pc', 'Population'), which reach past the plot area.
LEFT_MARGIN_NO_ROW_LABELS = 95


# Variables for correlation analysis
VARIABLES = [
    'gdppc',
    'pop',
    'military expenditure (constant us$)',
    'number of nuclear warheads',
    'imports',
    'exports',
    'military personnel',
    'iron and steel production (thousands of tons)',
    'primary energy consumption (thousands of coal-ton equivalents)',
    'cinc_numeric'
]

# Short labels for visualization
LABELS = [
    'GDP pc',
    'Population',
    'Military Exp',
    'Nuclear',
    'Imports',
    'Exports',
    'Personnel',
    'Iron/Steel',
    'Energy',
    'CINC'
]


def create_heatmap(data, title, show_colorbar=False, show_row_labels=True):
    """Create correlation heatmap for one time period"""
    
    # Calculate correlation matrix
    corr_matrix = data[VARIABLES].corr()
    
    # Prepare triangular data for heatmap (lower triangle + diagonal only)
    corr_data = corr_matrix.stack().rename("value").reset_index()
    corr_data.columns = ['var1', 'var2', 'value']
    var_order = {var: i for i, var in enumerate(VARIABLES)}
    corr_data = corr_data[
        corr_data.apply(lambda row: var_order[row['var1']] >= var_order[row['var2']], axis=1)
    ].copy()
    
    # Map variable names to short labels
    var_to_label = dict(zip(VARIABLES, LABELS))
    corr_data['var1'] = corr_data['var1'].map(var_to_label)
    corr_data['var2'] = corr_data['var2'].map(var_to_label)
    
    # Create figure
    # Fixed frame size so the three heatmaps stay the same size even though
    # only the last one carries the (shared) colour bar.
    p = figure(
        frame_width=FRAME_SIZE,
        frame_height=FRAME_SIZE,
        title=title,
        x_range=FactorRange(*LABELS),
        y_range=FactorRange(*reversed(LABELS)),
        toolbar_location=None,
        tools="hover",
        tooltips=[("Variables", "@var1 x @var2"), ("Correlation", "@value{0.00}")],
        x_axis_location="below"
    )
    
    # Color mapper
    mapper = LinearColorMapper(
        palette=list(reversed(RdBu11)),
        low=-1,
        high=1
    )
    
    # Add rectangles
    p.rect(
        x='var1',
        y='var2',
        width=1,
        height=1,
        source=corr_data,
        fill_color=transform('value', mapper),
        line_color=None
    )
    
    # One colour bar for the whole figure: every panel uses the same -1..1 scale
    if show_colorbar:
        color_bar = ColorBar(
            color_mapper=mapper,
            ticker=BasicTicker(desired_num_ticks=11),
            label_standoff=12,
            border_line_color=None,
            location=(0, 0),
            major_label_text_font_size=TEXT_FONT,
        )
        p.add_layout(color_bar, 'right')

    # Styling
    p.title.text_font_size = print_px(FIGURE_WIDTH, PANEL_TITLE_PT)
    p.axis.axis_line_color = None
    p.axis.major_tick_line_color = None
    p.axis.major_label_text_font_size = TEXT_FONT
    p.axis.major_label_standoff = 0
    # 45°: steep enough to fit, shallow enough that neighbours do not collide.
    p.xaxis.major_label_orientation = math.pi / 4
    p.grid.grid_line_color = None
    remove_outline(p)
    # The row labels are the same in every panel, so only the left one shows them.
    if not show_row_labels:
        p.yaxis.visible = False
        p.min_border_left = LEFT_MARGIN_NO_ROW_LABELS

    return p


def create_correlation_heatmaps(merged_df):
    """
    Create correlation heatmaps for three time periods
    
    Parameters:
    - merged_df: DataFrame with variables and 'year' column
    
    Returns:
    - Bokeh layout with three heatmaps
    """
    # Define time periods
    periods = {
        'WW2 (1939-1945)': merged_df[merged_df['year'].isin([1939, 1940, 1941, 1942, 1943, 1944, 1945])].copy(),
        'Cold War (1947-1991)': merged_df[(merged_df['year'] >= 1947) & (merged_df['year'] <= 1991)].copy(),
        'Post-Cold War (1992-2014)': merged_df[merged_df['year'] > 1991].copy()
    }
    
    # Create heatmaps
    plot_ww2 = create_heatmap(periods['WW2 (1939-1945)'], 'World War II (1939-1945)')
    plot_cold = create_heatmap(periods['Cold War (1947-1991)'], 'Cold War (1947-1991)', show_row_labels=False)
    plot_post = create_heatmap(
        periods['Post-Cold War (1992-2014)'], 'Post-Cold War (1992-2014)',
        show_colorbar=True, show_row_labels=False,
    )

    overall_title = Div(
        text=(
            # The same title size as the other Results §5.1 figures (author, 2026-11-29).
            f'<h2 style="margin: 0 0 12px 0; font-size: {FIGURE_TITLE_FONT};">{FIGURE_TITLE}</h2>'
        )
    )
    
    # Panel titles go in text above each heatmap: a Bokeh title only gets the
    # frame width, and at print size 'World War II (1939-1945)' was cut off.
    titled = []
    for plot in (plot_ww2, plot_cold, plot_post):
        text = plot.title.text
        plot.title.text = ''
        titled.append(column(Div(
            text=text,
            styles={'font-size': print_px(FIGURE_WIDTH, PANEL_TITLE_PT), 'font-weight': 'bold', 'color': '#444444'},
        ), plot))

    # Return layout
    return column(overall_title, row(*titled, spacing=PANEL_GAP))
