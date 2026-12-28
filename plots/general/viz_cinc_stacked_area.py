"""
CINC Stacked Area Charts - Top Powers by Period
Shows top countries by CINC score for WW2, Cold War, and Post-Cold War
"""

import pandas as pd
import numpy as np
from bokeh.models import Range1d
from bokeh.plotting import figure

from plots.country_style import (
    PANEL_HEIGHT, apply_print_fonts, assemble_figure, fill_style, panel_width, remove_outline,
)

# Plain hyphens, as in the panel titles (author, 2026-11-29).
FIGURE_TITLE = (
    "Changing Global Material Capabilities: "
    "From US-Soviet Dominance to China's Rise (1939-2014)"
)
# Plot-area width with y tick labels on the left panel only and the country
# names beside the areas, measured so the figure stays at FIGURE_WIDTH.
SHARED_Y_FRAME_WIDTH = 292


def prepare_stacked_data(data, top_n=10, min_data_threshold=0.7):
    """
    Prepare data for stacked area chart
    
    Parameters:
    - top_n: number of top countries to show
    - min_data_threshold: minimum proportion of non-zero values required (0-1)
    """
    # Get top countries by average CINC score (get more initially for filtering)
    avg_cinc = data.groupby('country')['cinc_numeric'].mean().nlargest(top_n * 2)
    top_countries = avg_cinc.index.tolist()
    
    # Create pivot table
    pivot_data = data[data['country'].isin(top_countries)].pivot_table(
        values='cinc_numeric', 
        index='year', 
        columns='country', 
        aggfunc='mean'
    ).fillna(0)
    
    # Filter out countries with too many zeros
    total_years = len(pivot_data)
    valid_countries = []
    
    for country in pivot_data.columns:
        non_zero_count = (pivot_data[country] > 0).sum()
        data_coverage = non_zero_count / total_years
        
        if data_coverage >= min_data_threshold:
            valid_countries.append(country)
    
    # Keep only valid countries
    pivot_data = pivot_data[valid_countries]
    
    # Re-rank by average and keep top N
    country_avg = pivot_data.mean().nlargest(top_n)
    pivot_data = pivot_data[country_avg.index]
    
    # Sort columns by average CINC (ascending - lowest first/bottom)
    column_order = pivot_data.mean().sort_values().index.tolist()
    pivot_data = pivot_data[column_order]
    
    # Prepare for Bokeh stacking
    years = pivot_data.index.values
    countries = pivot_data.columns.tolist()
    
    stacked_data = {'year': years}
    
    cumsum = np.zeros(len(years))
    for country in countries:
        values = pivot_data[country].values
        stacked_data[f'{country}_bottom'] = cumsum.copy()
        cumsum += values
        stacked_data[f'{country}_top'] = cumsum.copy()
        stacked_data[country] = values
    
    return pd.DataFrame(stacked_data), countries


def create_period_plot(data, title, top_n=10):
    """Create single period stacked area plot. Returns the plot and its area renderers by country."""
    df, countries = prepare_stacked_data(data, top_n)

    p = figure(
        width=panel_width(),
        height=PANEL_HEIGHT,
        title=title,
        x_axis_label='Year',
        y_axis_label='Share of world CINC',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset'
    )

    p.xgrid.visible = False
    p.ygrid.visible = False
    remove_outline(p)
    apply_print_fonts(p)

    # Stacking order stays by rank; the colour follows the country.
    renderers = {}
    for country in countries:
        renderers[country] = [p.varea(
            x='year',
            y1=f'{country}_bottom',
            y2=f'{country}_top',
            source=df,
            **fill_style(country)
        )]

    return p, renderers


def create_cinc_plots(merged_df, top_n=10):
    """
    Create all three CINC stacked area plots

    Parameters:
    - merged_df: DataFrame with 'year', 'country', 'cinc_numeric' columns
    - top_n: number of countries per period (the thesis uses 5)

    Returns:
    - Bokeh layout with three plots
    """
    # Define time periods
    world_war = merged_df[merged_df['year'].isin([1939, 1940, 1941, 1942, 1943, 1944, 1945])].copy()
    cold_war = merged_df[(merged_df['year'] >= 1947) & (merged_df['year'] <= 1991)].copy()
    post_cold_war = merged_df[merged_df['year'] > 1991].copy()

    panels = [
        create_period_plot(world_war, 'World War II (1939-1945)', top_n=top_n),
        create_period_plot(cold_war, 'Cold War (1947-1991)', top_n=top_n),
        create_period_plot(post_cold_war, 'Post-Cold War (1992-2014)', top_n=top_n),
    ]
    # One y-scale for all periods: these are shares, and the point is how the
    # top group's joint share shrinks from WWII to the Post-Cold War period.
    # 0.8 clears the highest stack (top 5 in WWII, 0.79).
    return assemble_figure(
        FIGURE_TITLE, panels, kind='area',
        shared_y=Range1d(0, 0.8), shared_y_frame_width=SHARED_Y_FRAME_WIDTH,
        label_ends=True,
    )
