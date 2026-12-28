"""
Fixed country colours, shared legend and print sizes for the Results EDA figures.

One colour per country everywhere, so a state keeps its colour across panels
and figures (colour used to follow rank, which gave Germany's WWII slot to
Russia in the Cold War panel).

The eight major-power colours MUST stay identical to COUNTRY_STYLE in
notebooks/viz.py, so the EDA figures match the modelling figures.
"""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Div, FixedTicker, Legend, LegendItem, Range1d, VArea
from bokeh.plotting import figure
from sklearn.isotonic import isotonic_regression


# Majors, in legend order. Must match notebooks/viz.py COUNTRY_STYLE.
# Tableau 10 : the same hues as
# the earlier matplotlib tab10 set, but more sober.
MAJOR_COLORS = {
    'United States': '#4e79a7',
    'Russian Federation': '#e15759',
    'China': '#f28e2b',
    'India': '#59a14f',
    'United Kingdom': '#b07aa1',
    'France': '#76b7b2',
    'Germany': '#9c755f',
    'Japan': '#ff9da7',
}

# Every other state that enters a top 10 in figures 01/17/29/35. No greys (the
# author rejected greyed-out minors). Picked from tab20/ColorBrewer swatches to
# stay apart, in OKLab, from the majors and from the countries they share a
# figure with; the thinner lines carry the rest of the separation. Italy
# appears in all four top-10 figures, so it gets the colour farthest from
# every major. Brazil and Indonesia sit next to India in the top-5 population
# figure, so neither is green.
# Re-picked for the Tableau majors (2026-11-29): every minor sits at least as
# far from each major (OKLab distance >= 0.10) as the closest pair of majors
# do from each other. Brazil and Indonesia (the only minors in a thesis figure
# besides South Korea) are drawn as thin lines next to USSR/Russia, so they
# take dark, saturated hues no major in that figure uses: violet and teal.
OTHER_COLORS = {
    'Australia': '#7b4173',
    'Bangladesh': '#393b79',
    'Brazil': '#8a63c4',
    'Canada': '#b1ab66',
    'Czechoslovakia': '#67aeef',
    'Former Yugoslavia': '#6a3d9a',
    'Indonesia': '#167a6e',
    'Italy': '#bcbd22',
    'Nigeria': '#e87ebf',
    'Pakistan': '#9e4766',
    'Poland': '#637939',
    'Saudi Arabia': '#b18d2a',
    'South Korea': '#5254a3',
    'Spain': '#e7298a',
    'Sweden': '#c89d87',
    'Ukraine': '#7fc97f',
}

COUNTRY_COLORS = {**MAJOR_COLORS, **OTHER_COLORS}

# Display names only; the data keeps 'Russian Federation'.
DISPLAY_NAMES = {'Russian Federation': 'USSR / Russia'}

# Majors are drawn heavier so the others stay readable without competing.
MAJOR_LINE_WIDTH, OTHER_LINE_WIDTH = 3.4, 1.8
MAJOR_ALPHA, OTHER_ALPHA = 0.98, 0.8
# Stacked areas have no line weight to separate majors from others, and a
# lighter fill washes neighbouring colours together, so all fills match.
FILL_ALPHA = 0.85

# Print sizes. The figures go in at \textwidth (~15.5 cm ~ 440 pt); at
# FIGURE_WIDTH px that is ~3 px per pt, so 22px text prints at ~7.7 pt.
FIGURE_WIDTH = 1320
TICK_FONT = '22px'
AXIS_LABEL_FONT = '22px'
LEGEND_FONT = '22px'
PANEL_TITLE_FONT = '24px'
# One title size across the Results §5.1 figures (author, 2026-11-29): 28px,
# ~9.3 pt at print in a FIGURE_WIDTH figure. It was 30px, but figure 01's
# title did not fit on one line at that size.
FIGURE_TITLE_FONT = '28px'

# The same print sizes for figures of another pixel width (04 heatmaps,
# 15 trade): text and panel titles at 7.7 / 8.4 pt, and FIGURE_TITLE_PT is
# FIGURE_TITLE_FONT's print size (~9.3 pt). 15 (950px) uses it, so its title
# prints like the others at 20px (author, 2026-11-29); 04 (~1400px) keeps
# 28px, which prints at ~8.9 pt.
PRINT_TEXTWIDTH_PT = 440
TEXT_PT, PANEL_TITLE_PT = 7.7, 8.4
FIGURE_TITLE_PT = int(FIGURE_TITLE_FONT.rstrip('px')) * PRINT_TEXTWIDTH_PT / FIGURE_WIDTH


def print_px(figure_width, pt):
    """Pixel font size that prints at `pt` once a `figure_width`-px figure is scaled to \\textwidth."""
    return f'{round(figure_width * pt / PRINT_TEXTWIDTH_PT)}px'

# Where the shared legend goes (author's final choice, 2026-11-22: 'bottom'):
#   'bottom' - below the panels: row 1 the majors present, the others from row 2
#   'right'  - one column right of the panels: majors, a gap, then the others
LEGEND_POSITION = 'bottom'
LEGEND_WIDTH = 250          # px taken from the panels when the legend is on the right
LEGEND_ROW_HEIGHT = 27      # px per legend entry at LEGEND_FONT (measured on the export)
# Extra px on each side of the majors/others split in a one-row legend, on top
# of the legends' own padding (author, 2026-11-22: "a slightly wider gap").
LEGEND_GROUP_MARGIN = 12
PANEL_HEIGHT = 420
# Plot-area size per panel when the axis titles are shared (bottom legend),
# chosen so three panels plus their axes fill ~FIGURE_WIDTH.
PANEL_FRAME_WIDTH = 340
PANEL_GAP = 24              # px between panels, so tick labels don't touch the neighbour
PANEL_FRAME_HEIGHT = 310

# Names at the line ends instead of a legend. All in px.
END_LABEL_SPACING = 24      # between label centres, so LEGEND_FONT text never touches
END_LABEL_OFFSET = 18       # from the last point to the name; the connector uses this space
END_LABEL_MAX_SHIFT = 4     # a label moved further than this gets a connector to its line
END_LABEL_LOWEST = 8        # lowest label centre, clear of the year labels under the axis
END_LABEL_WIDTH = 110       # right margin per panel: offset plus "Germany", measured
END_LABEL_GAP = 12          # between panels; the label margin already separates them


def country_color(country):
    if country not in COUNTRY_COLORS:
        raise KeyError(
            f"No fixed colour for '{country}'. Add it to OTHER_COLORS in plots/country_style.py."
        )
    return COUNTRY_COLORS[country]


def country_label(country):
    return DISPLAY_NAMES.get(country, country.replace('_', ' '))


def end_label(country, last_year):
    """Name at a line end: short, as in the modelling figures (US, UK, USSR or Russia).

    Full names would take almost half of each panel's width at LEGEND_FONT.
    """
    if country == 'Russian Federation':
        return 'USSR' if last_year <= 1991 else 'Russia'
    return {'United States': 'US', 'United Kingdom': 'UK'}.get(country, country_label(country))


def is_major(country):
    return country in MAJOR_COLORS


def legend_order(countries):
    """Majors in fixed order, then the others alphabetically. Never by rank."""
    countries = set(countries)
    majors = [c for c in MAJOR_COLORS if c in countries]
    others = sorted((c for c in countries if c not in MAJOR_COLORS), key=country_label)
    return majors + others


def line_style(country):
    if is_major(country):
        return dict(color=country_color(country), line_width=MAJOR_LINE_WIDTH, alpha=MAJOR_ALPHA)
    return dict(color=country_color(country), line_width=OTHER_LINE_WIDTH, alpha=OTHER_ALPHA)


def fill_style(country):
    return dict(fill_color=country_color(country), fill_alpha=FILL_ALPHA)


def apply_print_fonts(p):
    """Font sizes that stay legible (~8 pt) once the figure is scaled to \\textwidth."""
    if p.title is not None:
        p.title.text_font_size = PANEL_TITLE_FONT
    p.axis.major_label_text_font_size = TICK_FONT
    p.axis.axis_label_text_font_size = AXIS_LABEL_FONT
    # At this font size one tick per year collides in the 7-year WWII panel,
    # and x padding adds an empty 2015 tick that collides with 2010.
    p.xaxis.ticker.desired_num_ticks = 4
    p.x_range.range_padding = 0


def figure_title(text):
    return Div(text=f'<h2 style="margin: 0 0 12px 0; font-size: {FIGURE_TITLE_FONT};">{text}</h2>')


def remove_outline(p):
    """No box around the plot area; the axes stay."""
    p.outline_line_color = None


def panel_width(n_panels=3):
    if LEGEND_POSITION == 'right':
        return (FIGURE_WIDTH - LEGEND_WIDTH) // n_panels
    return FIGURE_WIDTH // n_panels


def _legend_strip(width, height):
    # Swatch renderers need one data point or Bokeh skips their legend glyph;
    # the point sits outside the fixed ranges so nothing shows in the strip.
    p = figure(
        width=width,
        height=height,
        x_range=(0, 1),
        y_range=(0, 1),
        toolbar_location=None,
        tools='',
        min_border=0,
        outline_line_color=None,
    )
    p.axis.visible = False
    p.grid.visible = False
    return p


def _legend_item(p, country, renderers, kind):
    # Swatches of the thin, faded minor lines are drawn heavier so they can be read.
    if kind == 'area':
        swatch = p.varea(x=[-2, -1], y1=[-2, -2], y2=[-1, -1], **fill_style(country))
    else:
        style = line_style(country)
        style.update(line_width=max(style['line_width'], 3), alpha=1)
        swatch = p.line(x=[-2, -1], y=[-2, -1], **style)
    return LegendItem(label=country_label(country), renderers=[swatch] + renderers)


def _spacer_item(p):
    """An empty legend slot: the gap between majors and others in the right-hand legend column."""
    blank = p.line(x=[-2, -1], y=[-2, -1], alpha=0)
    return LegendItem(label=' ', renderers=[blank])


def _one_row_width(majors, others):
    """Rough px width of a one-row legend (glyph + label + spacing per entry)."""
    char_px = 0.55 * int(LEGEND_FONT.rstrip('px'))
    entries = [country_label(c) for c in majors + others]
    width = sum(34 + 5 + len(label) * char_px + 10 for label in entries)
    if majors and others:
        width += 34 + 5 + 10   # the blank slot between the groups
    return width


def shared_legend(countries, renderers_by_country, kind='line', height=PANEL_HEIGHT):
    """One legend for a whole figure, drawn as its own strip next to or below the panels.

    Each item draws a swatch from a data-less renderer in the strip, and also
    lists the matching renderers in every panel, so click-to-hide in the
    notebook toggles that country in all panels at once.
    """
    ordered = legend_order(countries)
    majors = [c for c in ordered if is_major(c)]
    others = [c for c in ordered if not is_major(c)]

    if LEGEND_POSITION == 'right':
        p = _legend_strip(LEGEND_WIDTH, height)
        items = [_legend_item(p, c, renderers_by_country.get(c, []), kind) for c in majors]
        items.append(_spacer_item(p))
        items += [_legend_item(p, c, renderers_by_country.get(c, []), kind) for c in others]
        legend_kwargs = dict(orientation='vertical', location='center_left')
    elif majors and others and _one_row_width(majors, others) <= FIGURE_WIDTH - 40:
        # One row as two legends meeting at a split point: majors right-aligned in
        # the left strip, others left-aligned in the right one. A blank legend
        # entry as the gap took a full entry's width and read as a missing country.
        strip_height = LEGEND_ROW_HEIGHT + 8 + 20
        majors_width = _one_row_width(majors, [])
        total_width = majors_width + _one_row_width([], others)
        # The estimate only sets where the row is centred; the gap itself is exact.
        split = round((FIGURE_WIDTH - total_width) / 2 + majors_width)
        groups = [
            (_legend_strip(split, strip_height), majors, 'center_right'),
            (_legend_strip(FIGURE_WIDTH - split, strip_height), others, 'center_left'),
        ]
        for strip, group, location in groups:
            items = [_legend_item(strip, c, renderers_by_country.get(c, []), kind) for c in group]
            strip.add_layout(Legend(
                items=items,
                click_policy='hide',
                label_text_font_size=LEGEND_FONT,
                glyph_width=34,
                spacing=10,
                border_line_color=None,
                orientation='horizontal',
                location=location,
                margin=LEGEND_GROUP_MARGIN,
            ), 'center')
        return row(*(strip for strip, _, _ in groups), spacing=0)
    elif _one_row_width(majors, others) <= FIGURE_WIDTH - 40:
        # Only one group present: a plain centred row.
        p = _legend_strip(FIGURE_WIDTH, LEGEND_ROW_HEIGHT + 8 + 20)
        items = [_legend_item(p, c, renderers_by_country.get(c, []), kind) for c in ordered]
        legend_kwargs = dict(orientation='horizontal', location='center')
    else:
        # Fallback when one row would not fit: one column per major present, so
        # row 1 is exactly the majors and the others start on row 2 under the
        # same columns.
        ncols = len(majors) or len(others)
        nrows = 1 + -(-len(others) // ncols) if majors else -(-len(others) // ncols)
        p = _legend_strip(FIGURE_WIDTH, nrows * (LEGEND_ROW_HEIGHT + 8) + 20)
        items = [_legend_item(p, c, renderers_by_country.get(c, []), kind) for c in majors]
        items += [_legend_item(p, c, renderers_by_country.get(c, []), kind) for c in others]
        legend_kwargs = dict(orientation='horizontal', ncols=ncols, location='center')

    legend = Legend(
        items=items,
        click_policy='hide',
        label_text_font_size=LEGEND_FONT,
        glyph_width=34,
        spacing=2 if LEGEND_POSITION == 'right' else 10,
        border_line_color=None,
        **legend_kwargs,
    )
    p.add_layout(legend, 'center')
    return p


def _year_ticks(plot, max_labels=4):
    """Round-year ticks, at most `max_labels` of them, from the years the panel plots.

    Bokeh's own ticker put 1980 and 1990 on top of each other in the narrow
    Cold War panels at print font size.
    """
    years = [y for r in plot.renderers for y in r.data_source.data.get('year', [])]
    first, last = int(min(years)), int(max(years))
    for step in (1, 2, 5, 10, 20, 25, 50):
        ticks = list(range(-(-first // step) * step, last + 1, step))
        if len(ticks) <= max_labels:
            break
    if step >= 20:
        # Anchor long steps on the first decade (1950, 1970, 1990) rather than
        # on multiples of the step (1960, 1980), which would leave one label fewer.
        ticks = list(range(-(-first // 10) * 10, last + 1, step))
    plot.xaxis.ticker = FixedTicker(ticks=ticks)


def _share_axis_titles(plots):
    """Axis titles once per figure: the y title on the left panel, 'Year' under the middle one.

    All panels share the unit and the time axis, so repeating the titles only
    took width from the plots (the y-axes stay independent, each with its own
    ticks). Fixed frame sizes keep the three plot areas identical even though
    only some panels carry a title.
    """
    middle = len(plots) // 2
    for i, plot in enumerate(plots):
        if i > 0:
            plot.yaxis.axis_label = None
        if i != middle:
            plot.xaxis.axis_label = None
        plot.frame_width = PANEL_FRAME_WIDTH
        plot.frame_height = PANEL_FRAME_HEIGHT


def _share_y_axis(plots, y_range, frame_width):
    """One y scale for all panels, read once: tick labels on the left panel only.

    The y title is already left-only (_share_axis_titles). The other panels
    keep their axis line and ticks, and their label width goes to the plot
    areas: `frame_width` is measured per figure so the whole stays at
    FIGURE_WIDTH, because the left axis width depends on its labels.
    """
    for i, plot in enumerate(plots):
        plot.y_range = y_range
        if i > 0:
            plot.yaxis.major_label_text_font_size = '0px'
        plot.frame_width = frame_width


def shared_line_range(panels, pad=0.04):
    """A 0-based y range that fits the highest line in any panel."""
    # `v == v` drops NaN (gaps in a series), which would break max().
    top = max(
        v
        for _, renderers in panels for rs in renderers.values() for r in rs
        for v in r.data_source.data[r.glyph.y] if v == v
    )
    return Range1d(0, top * (1 + pad))


def _label_heights(ends, low, high):
    """Label heights in px for line ends sorted from lowest to highest.

    Each label stays as close to its line end as possible, in the same order
    and at least END_LABEL_SPACING apart. Subtracting the spacing already used
    up turns "at least this far apart" into "never decreasing", which isotonic
    regression solves with the least total squared movement.
    """
    steps = np.arange(len(ends)) * END_LABEL_SPACING
    return isotonic_regression(np.array(ends) - steps, y_min=low, y_max=high - steps[-1]) + steps


def _last_point(renderer):
    """Last year and value of a line; for a stacked area, the middle of its band that year."""
    data, glyph = renderer.data_source.data, renderer.glyph
    if isinstance(glyph, VArea):
        values = [(low + high) / 2 for low, high in zip(data[glyph.y1], data[glyph.y2])]
    else:
        values = data[glyph.y]
    return [(x, v) for x, v in zip(data['year'], values) if v == v][-1]


def label_line_ends(plot, lines, x_range, y_range, font=LEGEND_FONT):
    """Write a name at the end of each line or stacked area, in its colour.

    `lines` is a list of (renderer, name, colour). The ranges and the frame
    size must be fixed: label distances are in px, and with automatic ranges
    the labels themselves would stretch the axes.
    """
    plot.x_range, plot.y_range = x_range, y_range
    x_per_px = (x_range.end - x_range.start) / plot.frame_width
    y_per_px = (y_range.end - y_range.start) / plot.frame_height

    ends = []
    for renderer, name, color in lines:
        year, value = _last_point(renderer)
        ends.append((value, year, name, color))
    ends.sort()
    last_year = max(year for _, year, _, _ in ends)

    ends_px = [(value - y_range.start) / y_per_px for value, *_ in ends]
    heights = _label_heights(ends_px, low=END_LABEL_LOWEST, high=plot.frame_height)
    for (value, year, name, color), end_px, height in zip(ends, ends_px, heights):
        y = y_range.start + height * y_per_px
        # level='annotation' is the one Bokeh draws outside the plot area too.
        plot.text(
            x=[last_year + END_LABEL_OFFSET * x_per_px], y=[y], text=[name],
            text_color=color, text_font_size=font, text_baseline='middle', level='annotation',
        )
        if abs(height - end_px) > END_LABEL_MAX_SHIFT:
            plot.segment(
                x0=[year + 3 * x_per_px], y0=[value],
                x1=[last_year + (END_LABEL_OFFSET - 3) * x_per_px], y1=[y],
                line_color=color, line_width=1.5, level='annotation',
            )


def _label_country_ends(plot, renderers, y_range):
    """label_line_ends for a period panel: short country names, axis from first to last year."""
    years = [y for rs in renderers.values() for r in rs for y in r.data_source.data['year']]
    first, last = min(years), max(years)
    lines = [(rs[0], end_label(c, last), country_color(c)) for c, rs in renderers.items()]
    label_line_ends(plot, lines, Range1d(first, last), y_range)


def padded_line_range(renderers, pad=0.05):
    """The y range Bokeh picks on its own (5% beyond the data on each side), as a fixed range."""
    values = [v for rs in renderers.values() for r in rs for v in r.data_source.data[r.glyph.y] if v == v]
    margin = pad * (max(values) - min(values))
    return Range1d(min(values) - margin, max(values) + margin)


def assemble_figure(title_text, panels, kind='line', shared_y=None, shared_y_frame_width=None,
                    label_ends=False, label_widths=None, frame_width=None, max_year_labels=4):
    """Figure title, the period panels, and one shared legend in LEGEND_POSITION.

    `panels` is a list of (plot, {country: [renderers]}) pairs. Pass a range
    as `shared_y` (with the measured `shared_y_frame_width`) to put all panels
    on one y scale. With `label_ends` the names go at the line ends and there
    is no legend: `label_widths` is the right margin of each panel, for names
    longer than END_LABEL_WIDTH allows, and `frame_width` the plot width when
    the panels keep their own y scales.
    """
    renderers = {}
    for _, panel_renderers in panels:
        for country, rs in panel_renderers.items():
            renderers.setdefault(country, []).extend(rs)
    plots = [plot for plot, _ in panels]
    for plot in plots:
        _year_ticks(plot, max_year_labels)

    if LEGEND_POSITION == 'bottom':
        _share_axis_titles(plots)
    if frame_width is not None:
        for plot in plots:
            plot.frame_width = frame_width
    if shared_y is not None:
        _share_y_axis(plots, shared_y, shared_y_frame_width)

    if label_ends:
        widths = label_widths or [END_LABEL_WIDTH] * len(panels)
        for (plot, panel_renderers), width in zip(panels, widths):
            y_range = shared_y if shared_y is not None else padded_line_range(panel_renderers)
            _label_country_ends(plot, panel_renderers, y_range)
            plot.min_border_right = width
        return column(figure_title(title_text), row(*plots, spacing=END_LABEL_GAP))

    if LEGEND_POSITION == 'right':
        # Grow the panels only if the legend column (entries + one gap row)
        # would not fit beside them at full font size.
        n_rows = len(renderers) + 1
        needed = n_rows * LEGEND_ROW_HEIGHT + 40
        for plot in plots:
            plot.height = max(plot.height, needed)

        # Panel titles move into text above each panel: a Bokeh title only gets
        # the frame width, which is too narrow for 'Post-Cold War (1992-2014)'
        # once the legend column takes its share of the figure.
        titled = []
        for plot in plots:
            text = plot.title.text
            plot.title.text = ''
            titled.append(column(Div(
                text=text,
                styles={'font-size': PANEL_TITLE_FONT, 'font-weight': 'bold', 'color': '#444444'},
            ), plot))
        # The legend sits in its own column so Bokeh does not shrink it to the
        # panels' inner frame height (rows align plot frames).
        legend = shared_legend(renderers.keys(), renderers, kind=kind, height=plots[0].height)
        return column(figure_title(title_text), row(*titled, column(legend)))

    legend = shared_legend(renderers.keys(), renderers, kind=kind)
    return column(figure_title(title_text), row(*plots, spacing=PANEL_GAP), legend)
