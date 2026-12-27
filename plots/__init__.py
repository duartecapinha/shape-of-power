"""
Visualization package for EDA.
Contains modular Bokeh plot functions organized by analysis phase and dimension.
"""

from .general.viz_cinc_stacked_area import create_cinc_plots
from .general.viz_cinc_gap_by_period import create_cinc_gap_by_period_plot
from .general.viz_cinc_gap_boxplot import create_cinc_gap_boxplot_by_period
from .general.viz_correlation_heatmaps import create_correlation_heatmaps

from .dimensional.economic.viz_gdppc_distribution import create_gdppc_distribution_plots
from .dimensional.economic.viz_gdppc_dispersion_over_time import create_gdppc_dispersion_over_time_plot
from .dimensional.economic.viz_gdppc_gap_evolution import create_gdppc_gap_evolution_plot
from .dimensional.economic.viz_gdppc_rank_stability_heatmap import create_gdppc_rank_stability_heatmap
from .dimensional.economic.viz_exports_distribution import create_exports_distribution_plots
from .dimensional.economic.viz_imports_distribution import create_imports_distribution_plots
from .dimensional.economic.viz_trade_dispersion_over_time import create_exports_dispersion_over_time_plot, create_imports_dispersion_over_time_plot
from .dimensional.economic.viz_trade_gap_evolution import create_exports_gap_evolution_plot, create_imports_gap_evolution_plot
from .dimensional.economic.viz_trade_concentration import create_trade_concentration
from .dimensional.economic.viz_rolling_correlation import create_rolling_correlations

from .dimensional.military.expenditure import (
    create_military_expenditure_scatter_plots,
    create_military_expenditure_distribution_plots,
    create_military_expenditure_dispersion_over_time_plot,
    create_military_expenditure_gap_evolution_plot,
)
from .dimensional.military.personnel import (
    create_military_personnel_scatter_plots,
    create_military_personnel_distribution_plots,
    create_military_personnel_dispersion_over_time_plot,
    create_military_personnel_gap_evolution_plot,
)
from .dimensional.military.nuclear import (
    create_nuclear_states_over_time_plot,
    create_warhead_concentration_plot,
    create_nuclear_arsenal_trajectories_plot,
    create_nuclear_warheads_stacked_share_without_us_ussr_plot,
)

from .dimensional.energetic_industrial.energy.viz_primary_energy_consumption_distribution import create_primary_energy_consumption_distribution_plots
from .dimensional.energetic_industrial.energy.viz_primary_energy_consumption_dispersion_over_time import create_primary_energy_consumption_dispersion_over_time_plot
from .dimensional.energetic_industrial.energy.viz_primary_energy_consumption_gap_evolution import create_primary_energy_consumption_gap_evolution_plot
from .dimensional.energetic_industrial.iron_steel.viz_iron_and_steel_production_distribution import create_iron_and_steel_production_distribution_plots
from .dimensional.energetic_industrial.iron_steel.viz_iron_and_steel_production_dispersion_over_time import create_iron_and_steel_production_dispersion_over_time_plot
from .dimensional.energetic_industrial.iron_steel.viz_iron_and_steel_production_gap_evolution import create_iron_and_steel_production_gap_evolution_plot

from .dimensional.demographic.total_population.viz_total_population_distribution import create_total_population_distribution_plots
from .dimensional.demographic.total_population.viz_total_population_dispersion_over_time import create_total_population_dispersion_over_time_plot
from .dimensional.demographic.total_population.viz_total_population_gap_evolution import create_total_population_gap_evolution_plot
from .dimensional.demographic.urban_population.viz_urban_population_distribution import create_urban_population_distribution_plots
from .dimensional.demographic.urban_population.viz_urban_population_dispersion_over_time import create_urban_population_dispersion_over_time_plot
from .dimensional.demographic.urban_population.viz_urban_population_gap_evolution import create_urban_population_gap_evolution_plot

__all__ = [
    'create_cinc_plots',
    'create_cinc_gap_by_period_plot',
    'create_cinc_gap_boxplot_by_period',
    'create_correlation_heatmaps',
    'create_gdppc_distribution_plots',
    'create_gdppc_dispersion_over_time_plot',
    'create_gdppc_gap_evolution_plot',
    'create_gdppc_rank_stability_heatmap',
    'create_exports_distribution_plots',
    'create_imports_distribution_plots',
    'create_exports_dispersion_over_time_plot',
    'create_imports_dispersion_over_time_plot',
    'create_exports_gap_evolution_plot',
    'create_imports_gap_evolution_plot',
    'create_trade_concentration',
    'create_rolling_correlations',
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
    'create_primary_energy_consumption_distribution_plots',
    'create_primary_energy_consumption_dispersion_over_time_plot',
    'create_primary_energy_consumption_gap_evolution_plot',
    'create_iron_and_steel_production_distribution_plots',
    'create_iron_and_steel_production_dispersion_over_time_plot',
    'create_iron_and_steel_production_gap_evolution_plot',
    'create_total_population_distribution_plots',
    'create_total_population_dispersion_over_time_plot',
    'create_total_population_gap_evolution_plot',
    'create_urban_population_distribution_plots',
    'create_urban_population_dispersion_over_time_plot',
    'create_urban_population_gap_evolution_plot',
]
