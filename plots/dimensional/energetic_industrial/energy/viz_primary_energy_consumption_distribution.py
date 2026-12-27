"""
Primary Energy Consumption Annual Distribution - Top Countries by Period
Shows annual (non-cumulative) primary energy consumption series for top countries
in WW2, Cold War, and Post-Cold War.
"""

import pandas as pd
from bokeh.layouts import column, row
from bokeh.models import Div, Legend
from bokeh.palettes import Category10, Turbo256
from bokeh.plotting import figure


METRIC_COL = 'primary energy consumption (thousands of coal-ton equivalents)'
METRIC_LABEL = 'Primary Energy Consumption (thousands of coal-ton equivalents)'


def build_smooth_color_map(countries):
    """Build a high-contrast categorical color map for countries."""
    countries = sorted(countries)
    if not countries:
        return {}
    if len(countries) <= 10:
        palette = Category10[10][:len(countries)]
    else:
        max_idx = len(Turbo256) - 1
        palette = [Turbo256[round(i * max_idx / (len(countries) - 1))] for i in range(len(countries))]
    return {country: palette[idx] for idx, country in enumerate(countries)}


def prepare_line_data(data, top_n=10, min_data_threshold=0.7):
    """Prepare annual line data for the top countries."""
    avg_metric = data.groupby('country')[METRIC_COL].mean().nlargest(top_n * 2)
    top_candidates = avg_metric.index.tolist()

    pivot_data = data[data['country'].isin(top_candidates)].pivot_table(
        values=METRIC_COL,
        index='year',
        columns='country',
        aggfunc='mean',
    )

    if pivot_data.empty:
        return pd.DataFrame({'year': []}), []

    total_years = len(pivot_data)
    valid_countries = []
    for country in pivot_data.columns:
        non_null_count = pivot_data[country].notna().sum()
        data_coverage = non_null_count / total_years
        if data_coverage >= min_data_threshold:
            valid_countries.append(country)

    if not valid_countries:
        return pd.DataFrame({'year': []}), []

    pivot_data = pivot_data[valid_countries]
    pivot_data = pivot_data[pivot_data.mean().nlargest(top_n).index]

    country_order = pivot_data.mean().sort_values(ascending=False).index.tolist()
    pivot_data = pivot_data[country_order]

    out = pivot_data.reset_index()
    countries = out.columns.drop('year').tolist()
    return out, countries


def create_period_plot(data, title, top_n=10, color_map=None):
    """Create one period annual line plot."""
    df, countries = prepare_line_data(data, top_n=top_n)

    p = figure(
        width=550,
        height=400,
        title=title,
        x_axis_label='Year',
        y_axis_label=METRIC_LABEL,
        toolbar_location='above',
        tools='pan,wheel_zoom,box_zoom,reset',
    )

    p.xgrid.visible = False
    p.ygrid.visible = False

    if color_map is None:
        color_map = build_smooth_color_map(countries)

    legend_items = []
    top3 = set(countries[:3])
    for country in countries:
        label = country.replace('_', ' ')
        is_top3 = country in top3
        line = p.line(
            x='year',
            y=country,
            source=df,
            line_width=3.4 if is_top3 else 1.8,
            alpha=0.98 if is_top3 else 0.6,
            color=color_map[country],
        )
        legend_items.append((label, [line]))

    legend = Legend(items=legend_items, location='center', title='Country (click to show/hide)')
    legend.click_policy = 'hide'
    legend.label_text_font_size = '10pt'
    legend.title_text_font_size = '11pt'
    p.add_layout(legend, 'right')

    return p


def create_primary_energy_consumption_distribution_plots(merged_df, top_n=10):
    """Create annual primary energy consumption distribution plots for three historical periods."""
    if top_n < 1 or top_n > 10:
        raise ValueError('top_n should be between 1 and 10 for this visualization.')

    world_war = merged_df[merged_df['year'].between(1939, 1945)].copy()
    cold_war = merged_df[merged_df['year'].between(1947, 1991)].copy()
    post_cold_war = merged_df[merged_df['year'].between(1992, 2014)].copy()

    ww2_countries = prepare_line_data(world_war, top_n=top_n)[1]
    cold_countries = prepare_line_data(cold_war, top_n=top_n)[1]
    post_countries = prepare_line_data(post_cold_war, top_n=top_n)[1]
    all_countries = sorted(set(ww2_countries) | set(cold_countries) | set(post_countries))

    country_colors = build_smooth_color_map(all_countries)

    plot_ww2 = create_period_plot(world_war, 'World War II (1939-1945)', top_n=top_n, color_map=country_colors)
    plot_cold = create_period_plot(cold_war, 'Cold War (1947-1991)', top_n=top_n, color_map=country_colors)
    plot_post = create_period_plot(post_cold_war, 'Post-Cold War (1992-2014)', top_n=top_n, color_map=country_colors)

    overall_title = Div(
        text=f'<h2 style="margin: 0 0 12px 0;">Top {top_n} Primary Energy Consumption (Annual Distribution) by Historical Period</h2>'
    )

    return column(overall_title, row(plot_ww2, plot_cold, plot_post))
