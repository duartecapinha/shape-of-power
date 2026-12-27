"""Total population visualizations."""

from .viz_total_population_distribution import create_total_population_distribution_plots
from .viz_total_population_dispersion_over_time import create_total_population_dispersion_over_time_plot
from .viz_total_population_gap_evolution import create_total_population_gap_evolution_plot

__all__ = [
    'create_total_population_distribution_plots',
    'create_total_population_dispersion_over_time_plot',
    'create_total_population_gap_evolution_plot',
]
