"""
Headless export of the year-similarity figures for the results chapter.

Replicates the analysis path of modeling_year_similarity.ipynb (cells 2, 5, 7,
12, 14, 24, 26, 31) and rebuilds the results figures from cells 28 (KMeans
timeline), 17 (PCA horseshoe), 24 (silhouette) and 26 (KMeans on the PCA arch),
swapping fig.show() for fig.write_image(). The Ward dendrogram of cell 31 is
replaced here by a method-comparison timeline that lays the KMeans and Ward
partitions along the same calendar so their boundary agreement is legible. The
viz.py theme is used as-is.

Run:  cd notebooks/exports && python export_year_similarity_figs.py
      [--outdir DIR] [--prefix P] [--boundary-labels off|on|both]

--outdir/--prefix write review copies elsewhere (relative paths from the
project root). --boundary-labels prints the regime boundary years beside the
strips of 01 and 03 (default 'on'); 'both' writes the plain figure and a
*_labels variant.
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import load_data, FEATURES, PERIODS, RANDOM_STATE, N_INIT, SHORT_LABELS
from viz import (
    PERIOD_ORDER, apply_theme, period_color,
    period_shaded_regions, period_legend_traces,
    apply_print_fonts, print_px, print_sizes,
)

np.random.seed(RANDOM_STATE)

# kaleido v1 derives a default export filename from the full title text even
# when to_image() only returns bytes (the path is then discarded). Long title
# blocks overflow the 255-char filename limit, so neutralise that unused helper.
import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


OUTDIR = PROJECT_ROOT / _arg("--outdir", "figures/year_similarity")
OUTDIR.mkdir(parents=True, exist_ok=True)
PREFIX = _arg("--prefix", "")
# The author chose the labelled strips for 01 and 03 (2026-11-29).
BOUNDARY_LABELS = _arg("--boundary-labels", "on")
SCALE = 3


def save(fig, name):
    (OUTDIR / f"{PREFIX}{name}").write_bytes(fig.to_image(format="png", scale=SCALE))


# ---------------------------------------------------------------- data + matrix
df = load_data()
df = df[df["year"] != 1946].copy()


def compute_shares(values):
    v = values[np.isfinite(values)]
    v = v[v >= 0]
    total = v.sum()
    if total <= 0 or len(v) == 0:
        return np.array([])
    return v / total


def hhi(shares):
    return float(np.sum(shares ** 2)) if len(shares) else np.nan


def top_n_share(shares, n):
    if len(shares) == 0:
        return np.nan
    return float(np.sort(shares)[::-1][:n].sum())


def build_year_matrix(df, features):
    rows = []
    for year, grp in df.groupby("year"):
        row = {"year": int(year)}
        for f in features:
            shares = compute_shares(grp[f].values)
            row[f"{f}__top1"] = top_n_share(shares, 1)
            row[f"{f}__top2"] = top_n_share(shares, 2)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


year_df = build_year_matrix(df, FEATURES)
METRIC_COLS = [f"{f}__{m}" for f in FEATURES for m in ("top1", "top2")]
X_years = year_df[METRIC_COLS].copy()
years = year_df["year"].values
# 1939-44: no warheads anywhere, so nuclear concentration is 0 (not the column median).
nuclear_cols = [c for c in METRIC_COLS if c.startswith("number of nuclear warheads")]
X_years[nuclear_cols] = X_years[nuclear_cols].fillna(0.0)

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_years.values)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# ---------------------------------------------------------------- PCA
pca = PCA(random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
ev = pca.explained_variance_ratio_
cum_var = np.cumsum(ev)
ev1, ev2 = ev[0], ev[1]
k_for_90 = int((cum_var < 0.9).sum() + 1)
X_cluster = X_pca[:, :k_for_90]

# ---------------------------------------------------------------- k selection
ks = list(range(2, 9))
inertias, sils = [], []
for k in ks:
    km_k = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels_k = km_k.fit_predict(X_cluster)
    inertias.append(km_k.inertia_)
    sils.append(silhouette_score(X_cluster, labels_k))
# k = 6 is chosen on the flat silhouette plateau (k = 6 to 8 within 0.01), as in the notebook.
best_k = 6
best_sil = sils[ks.index(best_k)]

# ---------------------------------------------------------------- KMeans fit
km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=N_INIT)
raw_labels = km.fit_predict(X_cluster)
cluster_mean_year = np.array([years[raw_labels == c].mean() for c in range(best_k)])
order = np.argsort(cluster_mean_year)
rank_map = {old: new for new, old in enumerate(order)}
km_labels = np.array([rank_map[c] for c in raw_labels])

REGIME_COLORS = ["#a01e1e", "#2e5fa0", "#5a8ac4", "#a8c1e0", "#2e7d32", "#7cb342"]
shades = REGIME_COLORS[:best_k]
# Text versions for labels: the Late Cold War blue and Post-Cold War II green
# are too pale to read on white (contrast 1.9 and 2.5), so their labels use a
# darker shade of the same hue (5.9 and 4.5). Markers keep REGIME_COLORS.
REGIME_TEXT_COLORS = ["#a01e1e", "#2e5fa0", "#5a8ac4", "#38669e", "#2e7d32", "#5a8230"]


def cluster_year_range(cluster_id, labels=km_labels):
    ys = years[labels == cluster_id]
    return f"{ys.min()}-{ys.max()}" if len(ys) else ""


# Neutral names by chronological rank (clusters are ranked by mean year). The
# year view is blind to identity, so no name claims who led (author, 2026-11-29).
REGIME_NAMES = ["Second World War", "Early Cold War", "Mid Cold War",
                "Late Cold War", "Post-Cold War I", "Post-Cold War II"]


def era_label(cluster_id, labels=km_labels):
    return REGIME_NAMES[cluster_id]


def display_name(cluster_id, labels=km_labels):
    return f"{era_label(cluster_id, labels)} ({cluster_year_range(cluster_id, labels)})"


def boundaries(labels):
    """First year of every regime but the first."""
    return sorted(int(years[labels == c].min()) for c in range(best_k))[1:]


# Boundary-year labels print smaller than the tick text (author, 2026-11-29).
BOUNDARY_LABEL_PT = 6.5
BOUNDARY_TICK_PX = 10


def label_boundaries(fig, labels, y, above, width, marker_px):
    """Print each boundary year beside the strip, so a reader need not count squares.

    A short vertical tick runs from the label to the strip edge, at the left
    edge of the first square of the new regime (x = year - 0.5), so it is
    unambiguous which year a label marks. Call after apply_print_fonts, which
    would otherwise reset these labels to the tick-text size.
    """
    sign = 1 if above else -1
    label_px = print_px(width, BOUNDARY_LABEL_PT)
    for b in boundaries(labels):
        fig.add_annotation(
            x=b - 0.5, y=y, yshift=sign * marker_px / 2,   # tip on the strip edge
            # ay places the label's centre, and plotly draws the tick only up to
            # the label's box, so add half the label height to keep the tick visible.
            ax=0, ay=-sign * (BOUNDARY_TICK_PX + 0.7 * label_px),
            text=str(b), showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor="#333",
            standoff=0, startstandoff=0,
            font=dict(size=label_px, color="#333"),
        )


# ---------------------------------------------------------------- Ward
Z = linkage(X_cluster, method="ward")
n = len(years)
leaf_cluster = fcluster(Z, t=best_k, criterion="maxclust")
cluster_mean_year_h = {c: years[leaf_cluster == c].mean() for c in np.unique(leaf_cluster)}
ranked_h = sorted(cluster_mean_year_h, key=cluster_mean_year_h.get)
rank_map_h = {old: new for new, old in enumerate(ranked_h)}
hier_labels = np.array([rank_map_h[c] for c in leaf_cluster])


def label_variants():
    """(with boundary labels?, filename suffix) pairs to export for 01 and 03."""
    return {"off": [(False, "")], "on": [(True, "")],
            "both": [(False, ""), (True, "_labels")]}[BOUNDARY_LABELS]


# ================================================================ FIG 1: timeline (cell 28)
TIMELINE_WIDTH, TIMELINE_MARKER = 1100, 18
# Taller than before (was 260 / 130): the title block and legend are larger at print size.
TIMELINE_HEIGHT, TIMELINE_MARGIN_T = 290, 140


def timeline_figure(with_labels):
    text_px, title_px = print_sizes(TIMELINE_WIDTH)
    fig = go.Figure()
    shapes = period_shaded_regions(PERIODS, opacity=0.18)
    fig.update_layout(shapes=shapes)
    # Legend covers only the periods present in this 1939-2014 view; the four-period
    # palette in viz.py also carries "Modern" (2015-2025), which has no data here.
    for trace in period_legend_traces(PERIOD_ORDER[:3]):
        fig.add_trace(trace)
    for c in range(best_k):
        mask = km_labels == c
        if not mask.any():
            continue
        fig.add_trace(go.Scatter(
            x=years[mask], y=np.zeros(mask.sum()), mode="markers",
            marker=dict(symbol="square", size=TIMELINE_MARKER, color=shades[c], line=dict(color="white", width=0.6)),
            name=display_name(c),
            customdata=np.array([[era_label(c)]] * int(mask.sum())),
            hovertemplate="<b>%{x}</b><br>%{customdata[0]}<extra></extra>",
            showlegend=False,
        ))
    apply_theme(
        fig,
        title="Six Regimes Tile the Century in Calendar Order (1939-2014)",
        subtitle=(f"Each square = one year, coloured by its regime (k = {best_k}).<br>"
                  "Within each era, shades distinguish sub-phases."),
        height=TIMELINE_HEIGHT, width=TIMELINE_WIDTH, margin_t=TIMELINE_MARGIN_T,
        subtitle_size=text_px,
    )
    fig.update_layout(
        xaxis=dict(title="Year", showgrid=False, range=[int(years.min()) - 1, int(years.max()) + 1]),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-1, 1], ticks=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
    )
    apply_print_fonts(fig, text_px, title_px)
    if with_labels:
        label_boundaries(fig, km_labels, 0, True, TIMELINE_WIDTH, TIMELINE_MARKER)
    return fig


for with_labels, suffix in label_variants():
    save(timeline_figure(with_labels), f"01_kmeans_timeline{suffix}.png")


# ================================================================ FIG 2: PCA horseshoe (cell 17)
def year_to_period(y):
    for name, (start, end) in PERIODS.items():
        if start <= y <= end:
            return name
    return "Transitional"


period_labels = np.array([year_to_period(y) for y in years])
ANCHOR_YEARS = {1939, 1945, 1947, 1991, 2014}
# Axis titles shared by the two PCA figures (02, 05): colons, not dashes.
PC1_TITLE = f"PC1: overall concentration ({ev1:.1%} of variance)"
# Two lines: at print size one line is longer than the plot is tall.
PC2_TITLE = f"PC2: civilian/demographic vs military & wealth<br>({ev2:.1%} of variance)"
PCA_WIDTH = 1040
# Every anchor label sits a little away from its point with a thin leader
# line back to it, so it is unambiguous which point it names (author,
# 2026-11-29). Offsets are label-centre (dx, dy) in px, dy positive = down;
# the default is up-right. Exceptions point into empty space: 1991 is the
# leftmost Cold War point (up-right is the late Cold War cluster), 2006 sits
# inside the Post-Cold War II group, 1947 would run into 1945, and 2000 / 2014
# / 1948 have points above them.
DEFAULT_ANCHOR_OFFSET = (34, -30)
ANCHOR_OFFSETS = {1991: (-38, -34), 2006: (26, 46), 1947: (30, 30),
                  2000: (54, 0), 2014: (56, -8), 1948: (52, -18)}


def anchor_label(fig, i, color):
    """Label year `years[i]` next to its point in the PCA plane, with a leader line."""
    year = int(years[i])
    dx, dy = ANCHOR_OFFSETS.get(year, DEFAULT_ANCHOR_OFFSET)
    fig.add_annotation(x=X_pca[i, 0], y=X_pca[i, 1], text=f"<b>{year}</b>",
                       font=dict(size=9, color=color),
                       showarrow=True, ax=dx, ay=dy, arrowhead=0,
                       arrowwidth=0.8, arrowcolor="#888", standoff=6)


text_px, title_px = print_sizes(PCA_WIDTH)
fig = go.Figure()
for period in PERIOD_ORDER:
    mask = period_labels == period
    if not mask.any():
        continue
    fig.add_trace(go.Scatter(
        x=X_pca[mask, 0], y=X_pca[mask, 1], mode="markers",
        marker=dict(size=9, color=period_color(period), opacity=0.85, line=dict(color="white", width=0.8)),
        name=period, customdata=years[mask].reshape(-1, 1),
        hovertemplate="<b>%{customdata[0]}</b><br>PC1 = %{x:.2f}<br>PC2 = %{y:.2f}<extra></extra>",
    ))
fig.add_hline(y=0, line=dict(color="#cccccc", width=0.6))
fig.add_vline(x=0, line=dict(color="#cccccc", width=0.6))
for i, y in enumerate(years):
    if int(y) in ANCHOR_YEARS:
        anchor_label(fig, i, period_color(period_labels[i]))
# One subtitle line now (author, 2026-11-29): the axis titles explain PC1 and PC2.
apply_theme(
    fig,
    title="The Years Trace One Continuous Arch, Not Separate Clusters",
    subtitle="Each point is one year; anchor years are labelled.",
    height=585, width=PCA_WIDTH, margin_t=110, subtitle_size=text_px,
)
fig.update_layout(
    xaxis=dict(title=PC1_TITLE, showgrid=True, gridcolor="#f0f0f0", zeroline=False),
    yaxis=dict(title=PC2_TITLE, gridcolor="#f0f0f0", zeroline=False),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "02_pca_horseshoe.png")


# ================================================================ FIG 3: method-comparison timeline (replaces the cell-31 dendrogram)
# The dendrogram cannot show boundary agreement (its x-axis is leaf order, not
# calendar). Instead lay both partitions along the same timeline — KMeans on the
# upper strip, Ward on the lower — so the breaks can be read against each other.
STRIP_Y = {"K-means": 1.0, "Ward": 0.0}
COMPARISON_WIDTH, COMPARISON_MARKER = 1100, 16
# Taller than before (was 320 / 130): the title block and legend are larger at print size.
COMPARISON_HEIGHT, COMPARISON_MARGIN_T = 370, 140


def add_strip(fig, labels, y, method):
    for c in range(best_k):
        mask = labels == c
        if not mask.any():
            continue
        fig.add_trace(go.Scatter(
            x=years[mask], y=np.full(mask.sum(), y), mode="markers",
            marker=dict(symbol="square", size=COMPARISON_MARKER, color=shades[c], line=dict(color="white", width=0.6)),
            customdata=np.array([[era_label(c, labels), method]] * int(mask.sum())),
            hovertemplate="<b>%{x}</b><br>%{customdata[1]}: %{customdata[0]}<extra></extra>",
            showlegend=False,
        ))


def comparison_figure(with_labels):
    text_px, title_px = print_sizes(COMPARISON_WIDTH)
    fig = go.Figure()
    fig.update_layout(shapes=period_shaded_regions(PERIODS, opacity=0.18))
    for trace in period_legend_traces(PERIOD_ORDER[:3]):
        fig.add_trace(trace)
    add_strip(fig, km_labels, STRIP_Y["K-means"], "K-means")
    add_strip(fig, hier_labels, STRIP_Y["Ward"], "Ward")
    apply_theme(
        fig,
        title="K-means and Ward Agree on Three Boundaries to the Year",
        subtitle=(f"Each square = one year, coloured by its regime (k = {best_k}).<br>"
                  "Upper strip: K-means; lower strip: Ward hierarchical."),
        height=COMPARISON_HEIGHT, width=COMPARISON_WIDTH, margin_t=COMPARISON_MARGIN_T,
        subtitle_size=text_px,
    )
    fig.update_layout(
        xaxis=dict(title="Year", showgrid=False, range=[int(years.min()) - 1, int(years.max()) + 1]),
        yaxis=dict(showticklabels=True, tickmode="array", tickvals=[0.0, 1.0],
                   ticktext=["Ward", "K-means"], showgrid=False, zeroline=False,
                   range=[-1, 2], ticks=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
    )
    apply_print_fonts(fig, text_px, title_px)
    if with_labels:
        # K-means breaks above its (upper) strip, Ward's below its (lower) strip.
        label_boundaries(fig, km_labels, STRIP_Y["K-means"], True, COMPARISON_WIDTH, COMPARISON_MARKER)
        label_boundaries(fig, hier_labels, STRIP_Y["Ward"], False, COMPARISON_WIDTH, COMPARISON_MARKER)
    return fig


for with_labels, suffix in label_variants():
    save(comparison_figure(with_labels), f"03_method_comparison{suffix}.png")


# ================================================================ FIG 4: silhouette (cell 24)
# Silhouette only — the elbow panel was dropped: it is never read in the prose,
# and the argument the text makes is about the flatness of this curve, not fit.
DIAG_COLOR = "#4C72B0"
SIL_WIDTH = 820
# results.tex includes this one at 0.85\textwidth.
text_px, title_px = print_sizes(SIL_WIDTH, include=0.85)
fig = go.Figure()
fig.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers",
                         line=dict(color=DIAG_COLOR, width=2),
                         marker=dict(size=8, color=DIAG_COLOR, line=dict(color="white", width=0.8)),
                         showlegend=False))
fig.add_vline(x=best_k, line=dict(color="#888", width=0.9, dash="dash"))
fig.add_trace(go.Scatter(x=[best_k], y=[best_sil], mode="markers",
                         marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(color="#222", width=1.5)),
                         showlegend=False))
fig.add_annotation(x=best_k, y=best_sil, text=f"<b>chosen k = {best_k}</b><br>silhouette = {best_sil:.3f}",
                   showarrow=False, font=dict(size=10, color="#222"), xshift=0, yshift=18,
                   xanchor="center", yanchor="bottom", bgcolor="rgba(255,255,255,0.9)",
                   bordercolor="#bbb", borderwidth=0.5, borderpad=3)
apply_theme(fig, title="Silhouette Peaks at Two and Three Clusters; Six Is a Choice",
            # The title already says six is a choice (author, 2026-11-29).
            subtitle="Mean silhouette of the K-means partitions for k = 2 to 8.",
            height=440, width=SIL_WIDTH, legend=False, margin_t=80, subtitle_size=text_px)
fig.update_layout(
    xaxis=dict(title="Number of clusters k", tickmode="array", tickvals=ks, showgrid=False),
    yaxis=dict(title="Mean silhouette", gridcolor="#e8e8e8",
               range=[min(sils) - 0.008, max(sils) + 0.02]),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "04_silhouette.png")


# ================================================================ FIG 5: KMeans on the PCA arch (cell 26)
# 02 is merged into this figure (author, 2026-11-29): colour = K-means regime,
# marker shape = canonical period, so a year whose regime and period differ
# (1945: a Second World War year in the Early Cold War regime) shows both.
# 02 is still written for reference but is no longer in results.tex.
PERIOD_SYMBOLS = {"WWII": "diamond", "Cold War": "circle", "Post-Cold War": "triangle-up"}
PERIOD_NAMES = {"WWII": "Second World War (1939-1945)", "Cold War": "Cold War (1947-1991)",
                "Post-Cold War": "Post-Cold War (1992-2014)"}
# Larger than before (10) so the three shapes stay apart at print size.
MERGED_MARKER = 13
text_px, title_px = print_sizes(PCA_WIDTH)
fig = go.Figure()
for c in range(best_k):
    mask = km_labels == c
    fig.add_trace(go.Scatter(
        x=X_pca[mask, 0], y=X_pca[mask, 1], mode="markers",
        marker=dict(size=MERGED_MARKER, color=shades[c], opacity=0.95, line=dict(color="white", width=0.8),
                    symbol=[PERIOD_SYMBOLS[p] for p in period_labels[mask]]),
        name=display_name(c), customdata=np.column_stack([years[mask], period_labels[mask]]),
        hovertemplate=f"<b>%{{customdata[0]}}</b><br>{era_label(c)} (period: %{{customdata[1]}})<br>"
                      "PC1 = %{x:.2f}<br>PC2 = %{y:.2f}<extra></extra>",
        showlegend=False,
    ))
# Legend entries are data-less swatches: the data traces mix shapes, and a
# legend icon would show only the first point's. Regimes appear as squares,
# as in the 01/03 strips; periods as their shapes in neutral grey.
for c in range(best_k):
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name=display_name(c),
        marker=dict(size=MERGED_MARKER, color=shades[c], symbol="square"),
        legendgroup="regime", legendgrouptitle_text="K-means regime (colour)",
    ))
for p, sym in PERIOD_SYMBOLS.items():
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name=PERIOD_NAMES[p],
        marker=dict(size=MERGED_MARKER, color="#777", symbol=sym),
        legendgroup="period", legendgrouptitle_text="Canonical period (shape)",
    ))
fig.add_hline(y=0, line=dict(color="#cccccc", width=0.6))
fig.add_vline(x=0, line=dict(color="#cccccc", width=0.6))
KM_ANCHOR_YEARS = {1939, 1945, 1948, 1991, 2000, 2006, 2014}
for i, y in enumerate(years):
    if int(y) in KM_ANCHOR_YEARS:
        # Coloured by the point's regime, as 02 colours its labels by period.
        anchor_label(fig, i, REGIME_TEXT_COLORS[km_labels[i]])
apply_theme(
    fig,
    title="The Years Trace One Arch, and the Regimes Cut It into Consecutive Arcs",
    subtitle="Colour = K-means regime; shape = canonical period. Each point is one year.",
    height=780, width=PCA_WIDTH, margin_t=290, subtitle_size=text_px,
)
fig.update_layout(
    xaxis=dict(title=PC1_TITLE, showgrid=True, gridcolor="#f0f0f0", zeroline=False),
    yaxis=dict(title=PC2_TITLE, gridcolor="#f0f0f0", zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                groupclick="toggleitem", grouptitlefont=dict(size=text_px)),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "05_kmeans_pca.png")


# ================================================================ FIG 6: PCA loadings of the year view
# Same style as country_years/07_pca_loadings.png: RdBu on the full -1..1 range
# loadings are bounded by, values in the cells, colour bar (author, 2026-11-29).
# The largest |loading| is 0.38, so dark cell text reads on every fill (>= 8:1).
# Rows: the ten indicators in FEATURES order. Columns: each indicator's two
# concentration metrics on PC1 and PC2, looked up by column name so leader
# (top-1 share) and pair (top-1 + top-2 share) cannot be swapped.
LOAD_WIDTH, LOAD_INCLUDE = 760, 0.8    # results.tex includes it at ~0.8\textwidth
text_px, _ = print_sizes(LOAD_WIDTH, include=LOAD_INCLUDE)
# This figure only: the title is one line at ~8.5 pt, below the standard
# FIGURE_TITLE_PT (9.3 pt), because at 9.3 pt it is wider than the figure
# (author's choice over a two-line title, 2026-11-29).
LOAD_TITLE_PX = 18.4
col_index = {c: i for i, c in enumerate(METRIC_COLS)}
load_rows = [SHORT_LABELS[f] for f in FEATURES]
load_z = np.array([
    [pca.components_[pc, col_index[f"{f}__{m}"]] for pc in (0, 1) for m in ("top1", "top2")]
    for f in FEATURES
])
fig = go.Figure(go.Heatmap(
    z=load_z, x=[0, 1, 2, 3], y=load_rows,
    text=[[f"{v:.2f}" for v in row] for row in load_z], texttemplate="%{text}",
    textfont=dict(size=text_px, color="#222"),
    colorscale="RdBu", reversescale=True, zmin=-1, zmax=1, zmid=0,
    colorbar=dict(title=dict(text="Loading", font=dict(size=text_px)), thickness=14, len=0.85,
                  tickmode="array", tickvals=[-1, 0, 1], ticktext=["-1", "0", "1"],
                  tickfont=dict(size=text_px)),
    hovertemplate="<b>%{y}</b><br>loading = %{z:.3f}<extra></extra>",
    xgap=2, ygap=2,
))
# Column-group headers: each component with its share of variance, above its
# Leader / Pair columns.
for pc, ev_pc in ((0, ev1), (1, ev2)):
    fig.add_annotation(x=2 * pc + 0.5, y=1, yref="paper", yshift=34, yanchor="bottom",
                       text=f"<b>PC{pc + 1} ({ev_pc:.1%})</b>", showarrow=False)
apply_theme(
    fig,
    title="How Concentrated, and Where: Arms and Wealth or People and Imports",
    subtitle="Leader: share of the leading state. Pair: combined share of the leading two.",
    height=580, width=LOAD_WIDTH, legend=False, margin_t=130, subtitle_size=text_px,
)
fig.update_xaxes(side="top", showgrid=False, ticks="", showline=False, zeroline=False,
                 tickmode="array", tickvals=[0, 1, 2, 3], ticktext=["Leader", "Pair", "Leader", "Pair"])
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False, autorange="reversed")
apply_print_fonts(fig, text_px, LOAD_TITLE_PX)
save(fig, "06_pca_loadings.png")


# ================================================================ VERIFICATION DUMP
print("=" * 70)
print(f"rows (years): {len(years)}  |  matrix shape: {X_years.shape}")
print(f"PCA: PC1={ev1:.4f} PC2={ev2:.4f}  PC1+PC2={(ev1+ev2):.4f}  k_for_90={k_for_90}")
print(f"silhouette per k {ks}: {[round(s,3) for s in sils]}")
print("Loadings (PC1 leader, PC1 pair, PC2 leader, PC2 pair):")
for name, row in zip(load_rows, load_z):
    print(f"  {name:15s} " + "  ".join(f"{v:+.2f}" for v in row))
print(f"best_k={best_k}  best_sil={best_sil:.4f}")
print("KMeans clusters (chronological):")
for c in range(best_k):
    ys = sorted(years[km_labels == c])
    print(f"  C{c}: {ys[0]}–{ys[-1]}  (n={len(ys)})  contains1992={1992 in ys} contains1947={1947 in ys}")
print(f"KMeans boundaries (start-of-cluster, excl first): {boundaries(km_labels)}")
print("Ward clusters (chronological):")
for c in range(best_k):
    ys = sorted(years[hier_labels == c])
    print(f"  H{c}: {ys[0]}–{ys[-1]}  (n={len(ys)})")
print(f"Ward boundaries: {boundaries(hier_labels)}")
# Ward k=3 cut
lc3 = fcluster(Z, t=3, criterion="maxclust")
mean3 = {c: years[lc3 == c].mean() for c in np.unique(lc3)}
ranked3 = sorted(mean3, key=mean3.get)
print("Ward k=3 cut:")
for c in ranked3:
    ys = sorted(years[lc3 == c])
    print(f"  {ys[0]}–{ys[-1]}  (n={len(ys)})")
print("=" * 70)
import os
for f in sorted(os.listdir(OUTDIR)):
    p = OUTDIR / f
    print(f"WROTE {f}: {p.stat().st_size} bytes")
