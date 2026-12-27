"""Phase 2 military visualizations."""

from .expenditure import (
    create_military_expenditure_scatter_plots,
    create_military_expenditure_distribution_plots,
    create_military_expenditure_dispersion_over_time_plot,
    create_military_expenditure_gap_evolution_plot,
)
from .personnel import (
    create_military_personnel_scatter_plots,
    create_military_personnel_distribution_plots,
    create_military_personnel_dispersion_over_time_plot,
    create_military_personnel_gap_evolution_plot,
)
from .nuclear import (
    create_nuclear_states_over_time_plot,
    create_warhead_concentration_plot,
    create_nuclear_arsenal_trajectories_plot,
    create_nuclear_warheads_stacked_share_without_us_ussr_plot,
)

__all__ = [
    'create_military_expenditure_scatter_plots',
    'create_military_expenditure_distribution_plots',
    'create_military_expenditure_dispersion_over_time_plot',
    'create_military_expenditure_gap_evolution_plot',
    'create_military_personnel_scatter_plots',
    'create_military_personnel_distribution_plots',
    'create_military_personnel_dispersion_over_time_plot',
    'create_military_personnel_gap_evolution_plot',
    'create_nuclear_states_over_time_plot',
    'create_warhead_concentration_plot',
    'create_nuclear_arsenal_trajectories_plot',
    'create_nuclear_warheads_stacked_share_without_us_ussr_plot',
]
