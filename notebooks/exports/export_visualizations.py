"""
Export all EDA visualizations as PNG images.

Usage (from the project root; relative paths resolve against the root from anywhere):
    python notebooks/exports/export_visualizations.py          # PNG to notebooks/exports/eda/ (requires Chrome/Firefox)
    python notebooks/exports/export_visualizations.py --html   # Export as standalone HTML files
    python notebooks/exports/export_visualizations.py --no-toolbar --only 01,04 --outdir figures/eda
                                             # Print-ready export of selected figures
    python notebooks/exports/export_visualizations.py --print --stack --panel-size 720x300 --only 01 --outdir figures/eda
                                             # Thesis style: no toolbar/title, bigger fonts,
                                             # side-by-side panels restacked vertically

Prerequisites for PNG export:
    brew install --cask google-chrome
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

import pandas as pd
import numpy as np
from bokeh.io import export_png, save
from bokeh.resources import CDN

from plots import (
    create_cinc_plots,
    create_cinc_gap_by_period_plot,
    create_cinc_gap_boxplot_by_period,
    create_correlation_heatmaps,
    create_gdppc_distribution_plots,
    create_gdppc_dispersion_over_time_plot,
    create_gdppc_gap_evolution_plot,
    create_gdppc_rank_stability_heatmap,
    create_imports_distribution_plots,
    create_exports_distribution_plots,
    create_exports_gap_evolution_plot,
    create_imports_gap_evolution_plot,
    create_exports_dispersion_over_time_plot,
    create_imports_dispersion_over_time_plot,
    create_trade_concentration,
    create_rolling_correlations,
    create_military_expenditure_distribution_plots,
    create_military_expenditure_dispersion_over_time_plot,
    create_military_expenditure_gap_evolution_plot,
    create_military_expenditure_scatter_plots,
    create_military_personnel_scatter_plots,
    create_military_personnel_distribution_plots,
    create_military_personnel_dispersion_over_time_plot,
    create_military_personnel_gap_evolution_plot,
    create_nuclear_states_over_time_plot,
    create_warhead_concentration_plot,
    create_nuclear_arsenal_trajectories_plot,
    create_nuclear_warheads_stacked_share_without_us_ussr_plot,
    create_iron_and_steel_production_distribution_plots,
    create_iron_and_steel_production_dispersion_over_time_plot,
    create_iron_and_steel_production_gap_evolution_plot,
    create_primary_energy_consumption_distribution_plots,
    create_primary_energy_consumption_dispersion_over_time_plot,
    create_primary_energy_consumption_gap_evolution_plot,
    create_total_population_distribution_plots,
    create_total_population_dispersion_over_time_plot,
    create_total_population_gap_evolution_plot,
    create_urban_population_distribution_plots,
    create_urban_population_dispersion_over_time_plot,
    create_urban_population_gap_evolution_plot,
)


def hide_toolbars(obj):
    """Recursively remove Bokeh toolbars (and the logo) so exported PNGs are print-ready."""
    if hasattr(obj, "toolbar_location"):
        obj.toolbar_location = None
    for child in getattr(obj, "children", []):
        # grid layouts store children as (component, row, col) tuples
        if isinstance(child, tuple):
            child = child[0]
        hide_toolbars(child)


def collect_figures(obj, acc=None):
    """Collect every Plot in a (possibly nested) layout."""
    from bokeh.models import Plot
    if acc is None:
        acc = []
    if isinstance(obj, Plot):
        acc.append(obj)
    for child in getattr(obj, "children", []):
        if isinstance(child, tuple):
            child = child[0]
        collect_figures(child, acc)
    return acc


def strip_divs(obj):
    """Drop Div elements (overall titles): in print the LaTeX caption carries the title."""
    from bokeh.models import Div
    children = getattr(obj, "children", None)
    if children is None:
        return
    kept = []
    for child in children:
        comp = child[0] if isinstance(child, tuple) else child
        if isinstance(comp, Div):
            continue
        strip_divs(comp)
        kept.append(child)
    obj.children = kept


def restack(obj, per_row):
    """Rebuild side-by-side rows as vertical stacks (per_row=1) or narrow grids,
    so each panel can use the full text width of the thesis page."""
    from bokeh.layouts import column, row as bokeh_row
    from bokeh.models import Row
    children = getattr(obj, "children", None)
    if children is None or any(isinstance(c, tuple) for c in children):
        return obj
    new = [restack(c, per_row) for c in children]
    if isinstance(obj, Row) and len(new) > 1:
        if per_row == 1:
            return column(*new)
        rows = [bokeh_row(*new[i:i + per_row]) for i in range(0, len(new), per_row)]
        return column(*rows)
    obj.children = new
    return obj


def resize_panels(layout, panel_size):
    for fig in collect_figures(layout):
        fig.width, fig.height = panel_size


def clean_legends(layout):
    """Drop interactivity hints like '(click to show/hide)' from legend titles."""
    from bokeh.models import Legend
    for fig in collect_figures(layout):
        for lg in fig.select(Legend):
            if lg.title and "click" in lg.title.lower():
                lg.title = lg.title.split("(")[0].strip()


def apply_print_style(layout):
    """Bigger fonts and no embedded title, tuned for inclusion at \\textwidth."""
    from bokeh.models import Axis, Legend, ColorBar
    strip_divs(layout)
    for fig in collect_figures(layout):
        if fig.title:
            fig.title.text_font_size = "15px"
        for ax in fig.select(Axis):
            ax.axis_label_text_font_size = "14px"
            ax.major_label_text_font_size = "12px"
        for lg in fig.select(Legend):
            lg.label_text_font_size = "12px"
            lg.title_text_font_size = "13px"
        for cb in fig.select(ColorBar):
            cb.major_label_text_font_size = "12px"


def use_matching_chromedriver():
    """Point Bokeh at a chromedriver that matches the installed Chrome.

    WHY: Homebrew disabled the chromedriver cask (2026-09-01), so the copy on
    PATH goes stale as soon as Chrome auto-updates, and Bokeh only looks on PATH
    (or BOKEH_CHROMEDRIVER_PATH); it never asks Selenium Manager itself.
    """
    if os.environ.get("BOKEH_CHROMEDRIVER_PATH"):
        return
    try:
        from selenium.webdriver.common.selenium_manager import SeleniumManager
        # --skip-driver-in-path: otherwise Selenium Manager returns the stale PATH copy.
        paths = SeleniumManager().binary_paths(["--browser", "chrome", "--skip-driver-in-path"])
        os.environ["BOKEH_CHROMEDRIVER_PATH"] = paths["driver_path"]
    except Exception as exc:
        print(f"Warning: Selenium Manager could not find a chromedriver ({exc}); "
              "falling back to chromedriver on PATH.", file=sys.stderr)


def main():
    use_html = "--html" in sys.argv
    if not use_html:
        use_matching_chromedriver()
    print_style = "--print" in sys.argv
    no_toolbar = print_style or "--no-toolbar" in sys.argv
    stack = 1 if "--stack" in sys.argv else (2 if "--grid2" in sys.argv else None)
    panel_size = None
    only = None
    outdir = "notebooks/exports/eda"
    for i, arg in enumerate(sys.argv):
        if arg == "--only" and i + 1 < len(sys.argv):
            only = sys.argv[i + 1].split(",")
        if arg == "--outdir" and i + 1 < len(sys.argv):
            outdir = sys.argv[i + 1]
        if arg == "--panel-size" and i + 1 < len(sys.argv):
            panel_size = tuple(int(v) for v in sys.argv[i + 1].split("x"))

    # Load data (replicate notebook preprocessing)
    merged_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "merged_data.csv")
    merged_df['cinc_numeric'] = pd.to_numeric(merged_df['cinc score'], errors='coerce')

    # Define all visualizations: (filename, function_call)
    # The Results figures 01/17/29/35 show the top 5 per period (author,
    # 2026-11-22); the *_top10 filenames are kept so results.tex is unchanged.
    visualizations = [
        # Phase 1
        ("01_cinc_stacked_area", lambda: create_cinc_plots(merged_df, top_n=5)),
        ("02_cinc_gap_by_period", lambda: create_cinc_gap_by_period_plot(merged_df)),
        ("03_cinc_gap_boxplot_by_period", lambda: create_cinc_gap_boxplot_by_period(merged_df)),
        ("04_correlation_heatmaps", lambda: create_correlation_heatmaps(merged_df)),
        # Phase 2 - Economic
        ("05_gdppc_distribution_top10", lambda: create_gdppc_distribution_plots(merged_df, top_n=10)),
        ("06_gdppc_dispersion_over_time", lambda: create_gdppc_dispersion_over_time_plot(merged_df)),
        ("07_gdppc_gap_evolution", lambda: create_gdppc_gap_evolution_plot(merged_df)),
        ("08_gdppc_rank_stability_heatmap", lambda: create_gdppc_rank_stability_heatmap(merged_df, top_n=10)),
        ("09_exports_distribution_top10", lambda: create_exports_distribution_plots(merged_df, top_n=10)),
        ("10_imports_distribution_top10", lambda: create_imports_distribution_plots(merged_df, top_n=10)),
        ("11_exports_dispersion_over_time", lambda: create_exports_dispersion_over_time_plot(merged_df)),
        ("12_imports_dispersion_over_time", lambda: create_imports_dispersion_over_time_plot(merged_df)),
        ("13_exports_gap_evolution", lambda: create_exports_gap_evolution_plot(merged_df)),
        ("14_imports_gap_evolution", lambda: create_imports_gap_evolution_plot(merged_df)),
        ("15_trade_concentration", lambda: create_trade_concentration(merged_df)),
        ("16_rolling_correlations", lambda: create_rolling_correlations(merged_df)),
        # Phase 2 - Military
        ("17_military_expenditure_distribution_top10", lambda: create_military_expenditure_distribution_plots(merged_df, top_n=5)),
        ("18_military_expenditure_dispersion_over_time", lambda: create_military_expenditure_dispersion_over_time_plot(merged_df)),
        ("19_military_expenditure_gap_evolution", lambda: create_military_expenditure_gap_evolution_plot(merged_df)),
        ("20_military_expenditure_scatter", lambda: create_military_expenditure_scatter_plots(merged_df)),
        ("21_military_personnel_distribution_top10", lambda: create_military_personnel_distribution_plots(merged_df, top_n=10)),
        ("22_military_personnel_dispersion_over_time", lambda: create_military_personnel_dispersion_over_time_plot(merged_df)),
        ("23_military_personnel_gap_evolution", lambda: create_military_personnel_gap_evolution_plot(merged_df)),
        ("24_military_personnel_scatter", lambda: create_military_personnel_scatter_plots(merged_df)),
        ("25_nuclear_states_over_time", lambda: create_nuclear_states_over_time_plot(merged_df)),
        ("26_warhead_concentration", lambda: create_warhead_concentration_plot(merged_df)),
        ("27_nuclear_arsenal_trajectories", lambda: create_nuclear_arsenal_trajectories_plot(merged_df)),
        ("28_nuclear_warheads_share_excl_us_ussr", lambda: create_nuclear_warheads_stacked_share_without_us_ussr_plot(merged_df)),
        # Phase 2 - Energetic-Industrial
        ("29_iron_steel_distribution_top10", lambda: create_iron_and_steel_production_distribution_plots(merged_df, top_n=5)),
        ("30_iron_steel_dispersion_over_time", lambda: create_iron_and_steel_production_dispersion_over_time_plot(merged_df)),
        ("31_iron_steel_gap_evolution", lambda: create_iron_and_steel_production_gap_evolution_plot(merged_df)),
        ("32_energy_consumption_distribution_top10", lambda: create_primary_energy_consumption_distribution_plots(merged_df, top_n=10)),
        ("33_energy_consumption_dispersion_over_time", lambda: create_primary_energy_consumption_dispersion_over_time_plot(merged_df)),
        ("34_energy_consumption_gap_evolution", lambda: create_primary_energy_consumption_gap_evolution_plot(merged_df)),
        # Phase 2 - Demographic
        ("35_total_population_distribution_top10", lambda: create_total_population_distribution_plots(merged_df, top_n=5)),
        ("36_total_population_dispersion_over_time", lambda: create_total_population_dispersion_over_time_plot(merged_df)),
        ("37_total_population_gap_evolution", lambda: create_total_population_gap_evolution_plot(merged_df)),
        ("38_urban_population_distribution_top10", lambda: create_urban_population_distribution_plots(merged_df, top_n=10)),
        ("39_urban_population_dispersion_over_time", lambda: create_urban_population_dispersion_over_time_plot(merged_df)),
        ("40_urban_population_gap_evolution", lambda: create_urban_population_gap_evolution_plot(merged_df)),
    ]

    if only:
        visualizations = [
            (name, fn) for name, fn in visualizations
            if any(name.startswith(prefix) for prefix in only)
        ]

    ext = "html" if use_html else "png"
    # Relative --outdir values keep meaning "from the project root", wherever this runs from.
    output_dir = PROJECT_ROOT / outdir
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(visualizations)
    for i, (name, create_fn) in enumerate(visualizations, 1):
        filepath = output_dir / f"{name}.{ext}"
        print(f"[{i}/{total}] Exporting {filepath.name}...", end=" ", flush=True)
        try:
            layout = create_fn()
            if no_toolbar:
                hide_toolbars(layout)
                clean_legends(layout)
            if stack:
                layout = restack(layout, per_row=stack)
            if panel_size:
                resize_panels(layout, panel_size)
            if print_style:
                apply_print_style(layout)
            if use_html:
                save(layout, filename=str(filepath), title=name, resources=CDN)
            else:
                export_png(layout, filename=str(filepath))
            print("OK")
        except Exception as e:
            print(f"FAILED - {e}")

    print(f"\nDone! {total} visualizations exported to {output_dir}/")


if __name__ == "__main__":
    main()
