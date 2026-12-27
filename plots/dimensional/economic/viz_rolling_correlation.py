"""
Rolling Correlation Analysis - Evolution Over Time
Shows how correlations between key variables change over time
"""

import pandas as pd
from bokeh.plotting import figure
from bokeh.layouts import column, row
from bokeh.models import HoverTool, Range1d


# Correlation pairs to analyze
CORR_PAIRS = [
    ('imports', 'exports', 'Imports vs Exports'),
    ('gdppc', 'exports', 'GDP pc vs Exports'),
]


def calculate_rolling_correlation(data, var1, var2, window=10):
    """Calculate rolling correlation between two variables"""
    
    # Group by year and calculate mean
    yearly_data = data.groupby('year')[[var1, var2]].mean()
    
    # Calculate rolling correlation
    rolling_corr = yearly_data[var1].rolling(window=window).corr(yearly_data[var2])
    
    return yearly_data.index, rolling_corr.values


def create_rolling_corr_plot(data, var1, var2, title, window=10):
    """Create rolling correlation plot"""
    
    years, correlations = calculate_rolling_correlation(data, var1, var2, window)
    
    # Create figure
    p = figure(
        width=700,
        height=400,
        title=f'{title}',
        x_axis_label='Year',
        y_axis_label='Correlation',
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset',
        y_range=Range1d(-1, 1)
    )
    
    # Add line
    p.line(years, correlations, line_width=2, color='navy', alpha=0.8)
    
    # Add reference line at 0
    p.line([years.min(), years.max()], [0, 0], 
           line_dash='dashed', line_color='red', alpha=0.5)
    
    # Add hover
    hover = HoverTool(tooltips=[
        ('Year', '$x{0}'),
        ('Correlation', '$y{0.00}')
    ])
    p.add_tools(hover)
    
    # Styling
    p.xgrid.visible = False
    p.ygrid.grid_line_alpha = 0.3
    
    return p


def create_rolling_correlations(merged_df):
    """
    Create rolling correlation plots for key variable pairs
    
    Parameters:
    - merged_df: DataFrame with all variables
    
    Returns:
    - Bokeh layout with plots
    """
    # Create plots for each correlation pair
    plots = []
    for var1, var2, title in CORR_PAIRS:
        plot = create_rolling_corr_plot(merged_df, var1, var2, title)
        plots.append(plot)
    
    # Create layout with 2 plots side by side
    return row(*plots)
