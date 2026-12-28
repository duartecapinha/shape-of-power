"""
Headless export of the country-level (identity-aware) modelling figures for the
results chapter, plus a full verification dump of every number the section cites.

Replicates two analysis paths:
  * modeling_country_years.ipynb     — per-period KMeans tiers (cells 17/18),
        per-period country-mean Ward dendrograms (cell 23) and the top-tier
        sub-dendrograms (cell 25); the 2D PCA projection (cell 14).
  * modeling_country_similarity.ipynb — the (country, period) tier typology
        (cells 40, 42, 46, 47, 51, 53): k selection, tier membership, the
        US-WWII nuclear mean, and KMeans/Ward agreement.

The viz.py theme is used as-is. Figures are written at scale=3 to
figures/country_years/. After writing, every distance / silhouette /
tier-membership number is printed for verification against the notebooks.

Run:  cd notebooks/exports && python export_country_years_figs.py
"""

import sys
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.colors as pc

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import (
    load_data, prepare_features,
    FEATURES, PERIODS, SHORT_LABELS, RANDOM_STATE, N_INIT,
)
from viz import (
    PERIOD_STYLE, PERIOD_ORDER, period_color, COUNTRY_STYLE, apply_theme,
    apply_print_fonts, print_px, print_sizes,
)
from plots.country_style import PANEL_TITLE_PT
from plotly.subplots import make_subplots

np.random.seed(RANDOM_STATE)

# kaleido v1 derives a default export filename from the full title text even
# when to_image() only returns bytes; long title blocks overflow the 255-char
# filename limit, so neutralise that unused helper.
import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


# --outdir / --prefix write review copies elsewhere (paths from the project root).
OUTDIR = PROJECT_ROOT / _arg("--outdir", "figures/country_years")
OUTDIR.mkdir(parents=True, exist_ok=True)
PREFIX = _arg("--prefix", "")
SCALE = 3


def save(fig, name):
    (OUTDIR / f"{PREFIX}{name}").write_bytes(fig.to_image(format="png", scale=SCALE))


# Display names for print. Period names follow the §5.2 regime names, with
# hyphenated year ranges; the long official country names are shortened so the
# 40 rotated leaf labels of the WWII tree stay legible.
PERIOD_DISPLAY = {"WWII": "Second World War", "Cold War": "Cold War", "Post-Cold War": "Post-Cold War"}
SHORT_COUNTRY = {
    "Bolivia (Plurinational State of)": "Bolivia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Former Yugoslavia": "Yugoslavia",
}


def period_title(period):
    y0, y1 = PERIODS[period]
    return f"{PERIOD_DISPLAY[period]} ({y0}-{y1})"


def set_panel_title_size(fig, titles, width, include=1.0):
    """Subplot titles are annotations; give them the panel-title print size (~8.4 pt)."""
    size = print_px(width, PANEL_TITLE_PT, include)
    for a in fig.layout.annotations:
        if a.text in titles:
            a.font.size = size


# ======================================================================
# PART A — COUNTRY-YEAR VIEW
# ======================================================================
df = load_data()
df_model, X_scaled, scaler = prepare_features(df)

# ---- full PCA (inspection) ----
pca_full = PCA(n_components=10, random_state=RANDOM_STATE)
pca_full.fit(X_scaled)
explained = pca_full.explained_variance_ratio_
cumulative = np.cumsum(explained)

# ---- 2D PCA projection (cell 14) ----
pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca_2d.fit_transform(X_scaled)
df_model = df_model.copy()
df_model["PC1"] = X_pca[:, 0]
df_model["PC2"] = X_pca[:, 1]
ev1, ev2 = pca_2d.explained_variance_ratio_

# ---- per-period KMeans, silhouette-optimal k (cells 17/18) ----
K_RANGE = list(range(2, 9))
period_best_k = {}
period_best_sil = {}
period_sils = {}
for period in PERIODS:
    mask = (df_model["period"] == period).values
    X_period = X_scaled[mask]
    sils = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        labels = km.fit_predict(X_period)
        sils.append(silhouette_score(X_period, labels))
    best_k = K_RANGE[int(np.argmax(sils))]
    period_best_k[period] = best_k
    period_best_sil[period] = max(sils)
    period_sils[period] = sils

PERIOD_K = dict(period_best_k)

# ---- per-period country-mean matrices + Ward linkage (cell 23) ----
period_country_data = {}
for period, (y_start, y_end) in PERIODS.items():
    mask = df_model["period"] == period
    period_df = df_model.loc[mask]
    country_means = period_df.groupby("country")[FEATURES].mean()
    X_cm_log = np.log1p(country_means.values)
    X_cm_scaled = scaler.transform(X_cm_log)
    period_country_data[period] = {
        "countries": country_means.index.tolist(),
        "X_scaled": X_cm_scaled,
    }

period_linkages = {p: linkage(d["X_scaled"], method="ward")
                   for p, d in period_country_data.items()}


# ---- dendrogram coordinate helper (cell 25) ----
def compute_dendrogram_coords(Z, n):
    order = []

    def visit(node_id):
        if node_id < n:
            order.append(node_id)
            return
        left, right = int(Z[node_id - n, 0]), int(Z[node_id - n, 1])
        visit(left)
        visit(right)

    visit(2 * n - 2)
    leaf_x = {leaf: i for i, leaf in enumerate(order)}
    node_x = {leaf: leaf_x[leaf] for leaf in leaf_x}
    node_y = {leaf: 0.0 for leaf in leaf_x}
    links = []
    for k_idx, row in enumerate(Z):
        left, right = int(row[0]), int(row[1])
        height = float(row[2])
        node_id = n + k_idx
        x_left, x_right = node_x[left], node_x[right]
        y_left, y_right = node_y[left], node_y[right]
        x_mid = 0.5 * (x_left + x_right)
        node_x[node_id] = x_mid
        node_y[node_id] = height
        links.append((x_left, x_left, y_left, height, node_id))
        links.append((x_left, x_right, height, height, node_id))
        links.append((x_right, x_right, y_right, height, node_id))
    return order, links


PERIOD_SUB_K = {"WWII": 3, "Cold War": 2, "Post-Cold War": 3}


def top_tier_members(period):
    """Return (top_countries, X_top) for the outer-cut top tier of `period`."""
    data = period_country_data[period]
    Z_outer = period_linkages[period]
    countries = np.array(data["countries"])
    k_outer = PERIOD_K[period]
    labels = fcluster(Z_outer, t=k_outer, criterion="maxclust")
    pc1_all = pca_2d.transform(data["X_scaled"])[:, 0]
    cluster_means = {c: pc1_all[labels == c].mean() for c in np.unique(labels)}
    top_cluster = max(cluster_means, key=cluster_means.get)
    top_mask = labels == top_cluster
    return countries[top_mask], data["X_scaled"][top_mask]


def build_top_tier_fig(period, title, subtitle, height=560, width=900, subcut2=False):
    """Standalone top-tier sub-dendrogram for `period` (replicates cell 25).

    When `subcut2` is set, the (broad) top tier is first cut into two and only the
    higher-power branch is kept and re-clustered. Used for WWII, whose k=2 top tier
    is a coarse size split: the great-power belligerents are the higher-power
    sub-branch (they join the rest only at a very large Ward distance)."""
    top_countries, X_top = top_tier_members(period)
    if subcut2:
        lab2 = fcluster(linkage(X_top, method="ward"), t=2, criterion="maxclust")
        pc1 = pca_2d.transform(X_top)[:, 0]
        keep = max(np.unique(lab2), key=lambda c: pc1[lab2 == c].mean())
        sel = lab2 == keep
        top_countries, X_top = top_countries[sel], X_top[sel]
    n = len(top_countries)
    Z_top = linkage(X_top, method="ward")
    sub_k = min(PERIOD_SUB_K[period], n - 1)
    sub_labels = fcluster(Z_top, t=sub_k, criterion="maxclust")
    pc1_top = pca_2d.transform(X_top)[:, 0]
    sub_power = {c: pc1_top[sub_labels == c].mean() for c in np.unique(sub_labels)}
    ranked = sorted(sub_power, key=lambda c: -sub_power[c])

    cmap_name = PERIOD_STYLE[period]["cmap"]
    shades = pc.sample_colorscale(
        cmap_name, [0.88 - 0.55 * rank / max(sub_k - 1, 1) for rank in range(sub_k)]
    )
    sub_color = {c: shades[rank] for rank, c in enumerate(ranked)}

    cache = {}

    def cluster_of(node_id):
        if node_id in cache:
            return cache[node_id]
        if node_id < n:
            c = int(sub_labels[node_id])
        else:
            row = Z_top[node_id - n]
            left = cluster_of(int(row[0]))
            right = cluster_of(int(row[1]))
            c = left if left == right else None
        cache[node_id] = c
        return c

    leaf_order, links = compute_dendrogram_coords(Z_top, n)
    buckets = defaultdict(lambda: {"x": [], "y": []})
    for x0, x1, y0, y1, node_id in links:
        c = cluster_of(node_id)
        color = "#888888" if c is None else sub_color[c]
        buckets[color]["x"].extend([x0, x1, None])
        buckets[color]["y"].extend([y0, y1, None])

    fig = go.Figure()
    draw_order = ["#888888"] + [sub_color[c] for c in reversed(ranked)]
    for color in draw_order:
        if color not in buckets:
            continue
        fig.add_trace(go.Scatter(
            x=buckets[color]["x"], y=buckets[color]["y"], mode="lines",
            line=dict(color=color, width=1.8), hoverinfo="skip", showlegend=False,
        ))

    ordered_labels = [top_countries[i] for i in leaf_order]
    ordered_subc = [int(sub_labels[i]) for i in leaf_order]
    fig.add_trace(go.Scatter(
        x=list(range(n)), y=[0] * n, mode="markers",
        marker=dict(size=(8 if n > 15 else 10), color=[sub_color[c] for c in ordered_subc],
                    line=dict(color="white", width=0.6)),
        showlegend=False, hoverinfo="skip",
    ))
    # Leaf labels at print size (~7.7 pt). Many leaves: rotate them vertically (as
    # the notebook does for n>15) so they don't collide.
    text_px, title_px = print_sizes(width)
    crowded = n > 15
    angle = -90 if crowded else 0
    shown = []
    for i, label in enumerate(ordered_labels):
        disp = ("USSR" if (label == "Russian Federation" and period in ("WWII", "Cold War"))
                else "Russia" if label == "Russian Federation" else SHORT_COUNTRY.get(label, label))
        shown.append(disp)
        if not crowded and disp.startswith("United "):
            # Horizontal labels at print size: "United Kingdom" ran into its
            # neighbours in the eight-leaf tree, so the long names take two lines.
            disp = disp.replace(" ", "<br>", 1)
        fig.add_annotation(
            x=i, y=0, text=f"<b>{disp}</b>", showarrow=False, yshift=-10,
            textangle=angle, font=dict(size=text_px, color="#333"),
            # Centred for rotated labels too: "right" put the rotated box's right
            # edge on the leaf, drawing the text half a slot to its left.
            xanchor="center", yanchor="top",
        )

    # Top margin: title line, subtitle lines, padding. Bottom margin: the leaf
    # labels (their full length when rotated) plus a little air.
    n_sub = 0 if not subtitle else subtitle.count("<br>") + 1
    # Without a subtitle the title sat right on top of the y axis's top tick,
    # so it gets 40 px more air.
    margin_t = round(title_px * 2.4 + n_sub * text_px * 1.45 + 8) + (0 if subtitle else 40)
    margin_b = round((max(len(s) for s in shown) * 0.66 if crowded else 2.9) * text_px + 30)
    apply_theme(fig, title=title, subtitle=subtitle, height=height, width=width,
                legend=False, margin_t=margin_t, subtitle_size=text_px)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, ticks="",
                     range=[-0.6, n - 0.4])
    fig.update_yaxes(title_text="Ward distance", gridcolor="#f0f0f0", zeroline=False,
                     rangemode="tozero")
    fig.update_layout(margin=dict(t=margin_t, l=round(text_px * 4.5), r=40, b=margin_b))
    apply_print_fonts(fig, text_px, title_px)
    return fig, Z_top, top_countries, leaf_order


# ================================ FIG 1: Cold War top-tier sub-dendrogram
fig, Z_cw, cw_countries, cw_order = build_top_tier_fig(
    "Cold War",
    "The Two Superpowers Are Each Other's Nearest Neighbour",
    # No subtitle, as in the other §5.3 figures: the merge heights (US-USSR
    # d = 1.43) are in the text beside the figure.
    None,
)
save(fig, "01_cold_war_top_tier.png")

# ================================ FIG 2: Post-Cold War top-tier sub-dendrogram
fig, Z_pcw, pcw_countries, pcw_order = build_top_tier_fig(
    "Post-Cold War",
    "The US-Russia Pair Loosens and a China-India Pair Appears",
    # No subtitle, as in the other §5.3 figures: the merge heights (US-Russia
    # d = 1.86) and Israel and Pakistan's entry are in the text beside the figure.
    None,
    width=1000,
)
save(fig, "02_post_cold_war_top_tier.png")

# ================================ FIG 3: 2D PCA projection (cell 14)
combined_pct = (ev1 + ev2) * 100
# Axis titles shared by 03 and 04: colons, not dashes. PC2 on two lines, as at
# print size one line is longer than the plot is tall.
PC1_TITLE = f"PC1: overall national size ({ev1:.1%} of variance)"
PC2_TITLE = f"PC2: wealth & trade vs. demographic mass<br>({ev2:.1%} of variance)"
PROJ_WIDTH = 960
text_px, title_px = print_sizes(PROJ_WIDTH)
fig = go.Figure()
# In period order, so the legend reads chronologically (drawing order as before).
for period in PERIODS:
    sub = df_model[df_model["period"] == period]
    fig.add_trace(go.Scattergl(
        x=sub["PC1"], y=sub["PC2"], mode="markers",
        marker=dict(size=6, color=period_color(period), opacity=0.55, line=dict(width=0)),
        name=period_title(period),
        customdata=np.stack([sub["country"], sub["year"]], axis=-1),
        hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                       "PC1 = %{x:.2f}<br>PC2 = %{y:.2f}<extra></extra>"),
    ))
fig.add_hline(y=0, line=dict(color="#cccccc", width=0.6))
fig.add_vline(x=0, line=dict(color="#cccccc", width=0.6))
# No subtitle: the caption gives the variance share and the period colouring.
apply_theme(
    fig,
    title="A Dense Centre and a Thin Great-Power Tail (1939-2014)",
    height=620, width=PROJ_WIDTH, margin_t=95,
)
fig.update_layout(
    xaxis=dict(title=PC1_TITLE, showgrid=True, gridcolor="#f0f0f0", zeroline=False),
    yaxis=dict(title=PC2_TITLE, gridcolor="#f0f0f0", zeroline=False),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "03_pca_projection.png")


# ================================ FIG 7: PCA loadings heatmap (cell 22)
# Same visual language as year_similarity/06_pca_loadings.png: RdBu on the full
# -1..1 range, colour-bar ticks -1/0/1, values in the cells, PC headers with
# their share of variance to one decimal.
N_PCS = 4
var = explained[:N_PCS] * 100
loadings = pd.DataFrame(
    pca_full.components_[:N_PCS].T,
    index=[SHORT_LABELS[f] for f in FEATURES],
    columns=[f"PC{i+1} ({v:.1f}%)" for i, v in enumerate(var)],
)
LOAD_WIDTH, LOAD_INCLUDE = 720, 0.78      # results.tex includes it at 0.78\textwidth
text_px, _ = print_sizes(LOAD_WIDTH, include=LOAD_INCLUDE)
# This figure only: the title is one line at ~8.9 pt, below the standard
# FIGURE_TITLE_PT (9.3 pt), because at 9.3 pt it is wider than the figure
# (as for the year-view loadings, 2026-11-29).
LOAD_TITLE_PX = 18.6


def _luminance(rgb):
    """WCAG relative luminance of an 'rgb(r, g, b)' string."""
    chans = [float(v) / 255 for v in rgb[rgb.index("(") + 1:-1].split(",")]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


fig = go.Figure(go.Heatmap(
    z=loadings.values, x=loadings.columns, y=loadings.index,
    colorscale="RdBu", reversescale=True, zmin=-1, zmax=1, zmid=0,
    colorbar=dict(title=dict(text="Loading", font=dict(size=text_px)), thickness=14, len=0.85,
                  tickmode="array", tickvals=[-1, 0, 1], ticktext=["-1", "0", "1"],
                  tickfont=dict(size=text_px)),
    hovertemplate="<b>%{y}</b><br>%{x}<br>loading = %{z:.3f}<extra></extra>",
    xgap=2, ygap=2,
))
# Dark cell text, as in the year view, except where the fill is too dark for it
# (Nuclear on PC3 is 0.97): there the text turns white, whichever contrasts more.
for r, name in enumerate(loadings.index):
    for c, col in enumerate(loadings.columns):
        v = loadings.iloc[r, c]
        lum = _luminance(pc.sample_colorscale("RdBu_r", [(v + 1) / 2])[0])
        white = 1.05 / (lum + 0.05) > (lum + 0.05) / (0.0159 + 0.05)   # vs #222
        fig.add_annotation(x=col, y=name, text=f"{v:.2f}", showarrow=False,
                           font=dict(color="white" if white else "#222"))
# No subtitle: the caption gives the variance total and what red and blue mean.
apply_theme(
    fig,
    title="One Axis of Size, Then Wealth Against Mass, Then Nuclear Weapons",
    height=540, width=LOAD_WIDTH, legend=False, margin_t=85,
)
fig.update_xaxes(side="top", showgrid=False, ticks="", showline=False, zeroline=False)
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False, autorange="reversed")
apply_print_fonts(fig, text_px, LOAD_TITLE_PX)
save(fig, "07_pca_loadings.png")


# ================================ FIG 4: superpower trajectories (cell 16)
pc1_threshold = df_model["PC1"].quantile(0.99)
outliers = df_model[df_model["PC1"] >= pc1_threshold]
traj_countries = list(outliers["country"].unique())
x_min, x_max = df_model["PC1"].min() - 1, df_model["PC1"].max() + 2
y_min, y_max = df_model["PC2"].min() - 1, df_model["PC2"].max() + 2


def short_name(country, period):
    if country == "United States":
        return "US"
    if country == "Russian Federation":
        return "USSR" if period in ("WWII", "Cold War") else "Russia"
    return country


TRAJ_WIDTH = 1500
text_px, title_px = print_sizes(TRAJ_WIDTH)
# Start/end labels show the year only, in the country's colour (the legend and
# line colours name the country): at print size "USSR 1945"-style labels were
# too wide for the panels and covered the paths. Each sits in empty space with
# a thin leader to its point, as in §5.2: (dx, dy) of the label centre in px,
# dy positive = down, placed by hand against the paths in each panel.
TRAJ_DEFAULT_OFFSETS = {"first": (-60, 45), "last": (60, -45)}
TRAJ_OFFSETS = {
    # Second World War: China and the USSR start at almost the same point.
    ("WWII", "USSR", 1939): (-20, -60), ("WWII", "China", 1939): (-75, 0),
    ("WWII", "China", 1945): (-60, 32), ("WWII", "USSR", 1945): (60, 30),
    ("WWII", "US", 1939): (-50, -40), ("WWII", "US", 1945): (55, -35),
    # Cold War
    ("Cold War", "China", 1947): (-55, 40), ("Cold War", "China", 1991): (55, 45),
    ("Cold War", "USSR", 1947): (-65, -15), ("Cold War", "USSR", 1991): (65, 10),
    ("Cold War", "US", 1947): (-50, -45), ("Cold War", "US", 1991): (0, -55),
    # Post-Cold War: the US and Russia end points bunch up near the right edge.
    ("Post-Cold War", "China", 1992): (-45, 45), ("Post-Cold War", "China", 2014): (10, 60),
    ("Post-Cold War", "Russia", 1992): (-70, 5), ("Post-Cold War", "Russia", 2014): (-55, -50),
    ("Post-Cold War", "US", 1992): (-40, -95), ("Post-Cold War", "US", 2014): (15, -50),
}


def trajectory_label(fig, row_data, country, period, which, color, col):
    year = int(row_data["year"])
    text = f"<b>{year}</b>"
    dx, dy = TRAJ_OFFSETS.get((period, short_name(country, period), year), TRAJ_DEFAULT_OFFSETS[which])
    fig.add_annotation(x=row_data["PC1"], y=row_data["PC2"], text=text,
                       font=dict(color=color), bgcolor="rgba(255,255,255,0.8)",
                       showarrow=True, ax=dx, ay=dy, arrowhead=0, arrowwidth=0.8,
                       arrowcolor="#888", standoff=5, row=1, col=col)


traj_titles = [period_title(p) for p in PERIODS]
fig = make_subplots(rows=1, cols=3, subplot_titles=traj_titles,
                    shared_yaxes=True, horizontal_spacing=0.04)
legend_seen = set()
for col, (period, _) in enumerate(PERIODS.items(), start=1):
    pall = df_model[df_model["period"] == period]
    pbg = pall[~pall["country"].isin(traj_countries)]
    # Scatter, not Scattergl: plotly draws WebGL traces above all others, so the
    # grey points covered the coloured paths, and in this three-panel export it
    # also shifted them to the right of their true PC1.
    fig.add_trace(go.Scatter(x=pbg["PC1"], y=pbg["PC2"], mode="markers",
                             marker=dict(size=5, color="#bdbdbd", opacity=0.40, line=dict(width=0)),
                             hoverinfo="skip", showlegend=False), row=1, col=col)
    fig.add_hline(y=0, line=dict(color="#cccccc", width=0.5), row=1, col=col)
    fig.add_vline(x=0, line=dict(color="#cccccc", width=0.5), row=1, col=col)
    for country in traj_countries:
        cdata = df_model[(df_model["country"] == country) & (df_model["period"] == period)].sort_values("year")
        if cdata.empty:
            continue
        color = COUNTRY_STYLE.get(country, "#888")
        lbl = ("US" if country == "United States"
               else "USSR / Russia" if country == "Russian Federation" else country)
        show = lbl not in legend_seen
        legend_seen.add(lbl)
        fig.add_trace(go.Scatter(x=cdata["PC1"], y=cdata["PC2"], mode="lines+markers",
                                 line=dict(color=color, width=1.8),
                                 marker=dict(size=6, color=color, line=dict(color="white", width=0.6)),
                                 name=lbl, legendgroup=lbl, showlegend=show,
                                 hoverinfo="skip"), row=1, col=col)
        first, last = cdata.iloc[0], cdata.iloc[-1]
        trajectory_label(fig, first, country, period, "first", color, col)
        if len(cdata) > 1:
            trajectory_label(fig, last, country, period, "last", color, col)
    # PC1's title once, under the middle panel: at print size it is wider than a panel.
    fig.update_xaxes(range=[x_min, x_max], showgrid=True, gridcolor="#f0f0f0", zeroline=False,
                     title_text=(PC1_TITLE if col == 2 else None), row=1, col=col)
fig.update_yaxes(range=[y_min, y_max], showgrid=True, gridcolor="#f0f0f0", zeroline=False,
                 # Broken earlier than in 03: these panels are shorter.
                 title_text=f"PC2: wealth & trade vs.<br>demographic mass ({ev2:.1%} of variance)",
                 row=1, col=1)
for col in (2, 3):
    fig.update_yaxes(range=[y_min, y_max], showgrid=True, gridcolor="#f0f0f0", zeroline=False, row=1, col=col)
# No subtitle: the caption says what the lines and the grey points are.
apply_theme(fig, title="The US, the USSR and China Take Different Paths to the Edge",
            height=860, width=TRAJ_WIDTH, margin_t=150)
fig.update_layout(margin=dict(t=150, l=140, r=30, b=190),
                  legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5))
apply_print_fonts(fig, text_px, title_px)
set_panel_title_size(fig, traj_titles, TRAJ_WIDTH)
save(fig, "04_superpower_trajectories.png")


# ================================ FIG 5: per-period KMeans centroids heatmap (cell 19)
TIER_NAMES = {2: ["lower", "upper"], 3: ["minor", "major", "dominant"],
              4: ["minor", "mid", "major", "dominant"]}
# The three periods are stacked, not side by side: at print size a value like
# "-1.7" needs ~17 pt, and three panels in a row leave each cell ~13 pt. One
# feature axis at the bottom serves all three panels; each panel's height
# follows its number of tiers so all cells are the same size.
CENT_WIDTH = 1100
text_px, title_px = print_sizes(CENT_WIDTH)
cent_titles = [f"{period_title(p)}, k = {period_best_k[p]}" for p in PERIODS]
ks_by_panel = [period_best_k[p] for p in PERIODS]
fig = make_subplots(rows=3, cols=1, subplot_titles=cent_titles, shared_xaxes=True,
                    row_heights=[k / sum(ks_by_panel) for k in ks_by_panel],
                    vertical_spacing=0.09)
feat_labels = [SHORT_LABELS[f] for f in FEATURES]
CENT_LIMIT = 2
for row, period in enumerate(PERIODS, start=1):
    mask = (df_model["period"] == period).values
    Xp = X_scaled[mask]
    k = period_best_k[period]
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(Xp)
    cents = km.cluster_centers_
    order = np.argsort(cents.mean(axis=1))  # weakest -> strongest
    cents = cents[order]
    # The caption reads the rows weakest at the top to dominant at the bottom.
    assert np.all(np.diff(cents.mean(axis=1)) > 0), f"{period}: tiers not in rising order"
    names = TIER_NAMES.get(k, [f"t{i}" for i in range(k)])
    ylabels = [n.capitalize() for n in names]
    fig.add_trace(go.Heatmap(z=cents, x=feat_labels, y=ylabels,
                             colorscale="RdBu", reversescale=True,
                             zmin=-CENT_LIMIT, zmax=CENT_LIMIT, zmid=0,
                             showscale=(row == 1),
                             # Three ticks as in the loadings figures; "≤/≥" marks
                             # that the colour saturates at ±2 (nuclear cells reach 5.0).
                             colorbar=dict(title=dict(text="SD from<br>mean", font=dict(size=text_px)),
                                           thickness=14, len=0.6, y=0.5,
                                           tickmode="array", tickvals=[-2, 0, 2],
                                           ticktext=["≤ -2", "0", "≥ 2"],
                                           tickfont=dict(size=text_px)),
                             xgap=1, ygap=1, hoverinfo="skip"), row=row, col=1)
    # Cell values as annotations, each in dark or white text, whichever
    # contrasts more with its fill (values beyond +-2 take the end colour).
    for r, name in enumerate(ylabels):
        for c, feat in enumerate(feat_labels):
            v = cents[r, c]
            pos = (np.clip(v, -CENT_LIMIT, CENT_LIMIT) + CENT_LIMIT) / (2 * CENT_LIMIT)
            lum = _luminance(pc.sample_colorscale("RdBu_r", [pos])[0])
            white = 1.05 / (lum + 0.05) > (lum + 0.05) / (0.0159 + 0.05)   # vs #222
            fig.add_annotation(x=feat, y=name, text=f"{v:.1f}", showarrow=False,
                               font=dict(color="white" if white else "#222"), row=row, col=1)
    fig.update_xaxes(tickangle=-45, showgrid=False, ticks="", row=row, col=1)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", row=row, col=1)
# No subtitle: the caption gives the feature space, the k and the row order.
apply_theme(fig, title="K-means Tiers Rank States by Size, and Nuclear Marks the Top",
            height=840, width=CENT_WIDTH, legend=False, margin_t=100)
fig.update_layout(margin=dict(t=100, l=130, r=40, b=150))
apply_print_fonts(fig, text_px, title_px)
set_panel_title_size(fig, cent_titles, CENT_WIDTH)
save(fig, "05_kmeans_centroids.png")


# ================================ FIG 6: WWII top-tier sub-dendrogram
figw, Z_ww, ww_countries, ww_order = build_top_tier_fig(
    "WWII",
    "In Wartime No Pair Stands Above the Rest",
    # No subtitle: the caption already says the eight great-power belligerents
    # are the dark branch on the far left.
    None,
    # Taller than before (620): the rotated leaf labels are larger at print size.
    width=1500, height=780, subcut2=False,
)
save(figw, "06_wwii_top_tier.png")


# ---- merge-sequence printer for a top-tier linkage ----
def describe_merges(Z, labels, period):
    n = len(labels)
    members = {i: [labels[i]] for i in range(n)}

    def disp(name):
        if name == "Russian Federation":
            return "USSR" if period in ("WWII", "Cold War") else "Russia"
        return name

    print(f"\n  {period} top-tier Ward merge sequence (n={n}):")
    for k_idx, row in enumerate(Z):
        a, b, dist = int(row[0]), int(row[1]), float(row[2])
        node_id = n + k_idx
        members[node_id] = members[a] + members[b]
        la = "{" + ",".join(disp(x) for x in members[a]) + "}"
        lb = "{" + ",".join(disp(x) for x in members[b]) + "}"
        print(f"    d={dist:5.2f}  {la} + {lb}")


# ======================================================================
# PART B — COUNTRY-PERIOD VIEW (modeling_country_similarity.ipynb)
# ======================================================================
import pandas as pd  # noqa
df_cp_src = load_data()
# region column needed for nothing here; build complete-rows panel
df_complete = df_cp_src.dropna(subset=FEATURES).copy()

MIN_YEARS = {"WWII": 3, "Cold War": 10, "Post-Cold War": 7}
agg_rows = []
for (code_, period), grp in df_complete.groupby(["code", "period"]):
    if period not in MIN_YEARS or len(grp) < MIN_YEARS[period]:
        continue
    row = {"code": code_, "country": grp["country"].iloc[0], "period": period,
           "n_years": int(len(grp))}
    for feat in FEATURES:
        row[feat] = grp[feat].mean()
    agg_rows.append(row)
cp = pd.DataFrame(agg_rows)


def cp_display(row):
    if row["code"] == "RUS" and row["period"] in ("WWII", "Cold War"):
        return "USSR"
    if row["code"] == "RUS" and row["period"] == "Post-Cold War":
        return "Russia"
    return row["country"]


cp["label"] = cp.apply(cp_display, axis=1)
cp = cp.sort_values(["period", "code"]).reset_index(drop=True)

X_cp_log = np.log1p(cp[FEATURES].values)
cp_scaler = StandardScaler()
X_cp_scaled = cp_scaler.fit_transform(X_cp_log)

pca_cp = PCA(random_state=RANDOM_STATE)
X_cp_pca = pca_cp.fit_transform(X_cp_scaled)
cp["PC1"] = X_cp_pca[:, 0]
cp["PC2"] = X_cp_pca[:, 1]

cp_ks = list(range(2, 11))
cp_sils = []
for k in cp_ks:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    cp_sils.append(silhouette_score(X_cp_scaled, km.fit_predict(X_cp_scaled)))
# Fixed, not the silhouette maximum: see modeling_country_similarity.ipynb
cp_best_k = 4
cp_best_sil = cp_sils[cp_ks.index(cp_best_k)]

km_cp = KMeans(n_clusters=cp_best_k, random_state=RANDOM_STATE, n_init=N_INIT)
cp_raw = km_cp.fit_predict(X_cp_scaled)
pc1_means = {c: cp.loc[cp_raw == c, "PC1"].mean() for c in range(cp_best_k)}
order = sorted(pc1_means, key=pc1_means.get)
rank_map = {old: new for new, old in enumerate(order)}
cp["kmeans_cluster"] = [rank_map[c] for c in cp_raw]
cp_sizes = cp["kmeans_cluster"].value_counts().sort_index()

# hierarchical agreement
Z_cp = linkage(X_cp_scaled, method="ward")
hier_raw = fcluster(Z_cp, t=cp_best_k, criterion="maxclust") - 1
hier_pc1 = {c: cp.loc[hier_raw == c, "PC1"].mean() for c in np.unique(hier_raw)}
order_h = sorted(hier_pc1, key=hier_pc1.get)
rank_map_h = {old: new for new, old in enumerate(order_h)}
cp["hier_cluster"] = [rank_map_h[c] for c in hier_raw]
n_agree = int((cp["kmeans_cluster"].values == cp["hier_cluster"].values).sum())
pct_agree = 100 * n_agree / len(cp)

top_tier_cp = cp_best_k - 1
tier2 = cp[cp["kmeans_cluster"] == top_tier_cp]
tier2_agree = int((cp.loc[cp["kmeans_cluster"] == top_tier_cp, "hier_cluster"] == top_tier_cp).sum())

# US-WWII nuclear period-mean
us_wwii = cp[(cp["code"] == "USA") & (cp["period"] == "WWII")]
us_wwii_nuc = float(us_wwii["number of nuclear warheads"].iloc[0]) if len(us_wwii) else np.nan


# ======================================================================
# VERIFICATION DUMP
# ======================================================================
print("=" * 72)
print("COUNTRY-YEAR VIEW")
print("=" * 72)
print(f"complete country-year rows: {len(df_model)}  matrix {X_scaled.shape}")
print(f"PCA explained variance (PC1..PC4): {[round(float(v),3) for v in explained[:4]]}")
print(f"  cumulative PC2={cumulative[1]:.3f} PC3={cumulative[2]:.3f} PC4={cumulative[3]:.3f}")
print(f"2D projection PC1={ev1:.3f} PC2={ev2:.3f} combined={(ev1+ev2):.3f}")
print("\nPCA loadings (top contributors per PC):")
load = pd.DataFrame(pca_full.components_[:4].T,
                    index=[SHORT_LABELS[f] for f in FEATURES],
                    columns=[f"PC{i+1}" for i in range(4)])
for i in range(4):
    s = load[f"PC{i+1}"].sort_values(key=abs, ascending=False)
    top3 = ", ".join(f"{idx} {val:+.2f}" for idx, val in s.head(3).items())
    print(f"  PC{i+1} ({explained[i]*100:.1f}%): {top3}")
print("\nPer-period KMeans:")
for p in PERIODS:
    print(f"  {p:<14s} best_k={period_best_k[p]} sil={period_best_sil[p]:.3f} "
          f"sils={[round(s,3) for s in period_sils[p]]}")
for p in PERIODS:
    tc, _ = top_tier_members(p)
    disp = ["USSR" if (c == "Russian Federation" and p != "Post-Cold War")
            else "Russia" if c == "Russian Federation" else c for c in sorted(tc)]
    print(f"  {p} top tier ({len(tc)}): {', '.join(sorted(disp))}")
describe_merges(Z_cw, list(cw_countries), "Cold War")
describe_merges(Z_pcw, list(pcw_countries), "Post-Cold War")
_ww_c, _ww_X = top_tier_members("WWII")
# WWII great-power sub-branch: cut the (broad) top tier into 2, keep the higher-PC1 side.
_lab2 = fcluster(linkage(_ww_X, method="ward"), t=2, criterion="maxclust")
_pc1 = pca_2d.transform(_ww_X)[:, 0]
_keep = max(np.unique(_lab2), key=lambda c: _pc1[_lab2 == c].mean())
_gp = _lab2 == _keep
print(f"\n  WWII great-power sub-branch ({int(_gp.sum())} states): "
      f"{', '.join(sorted(np.array(_ww_c)[_gp]))}")
describe_merges(linkage(_ww_X[_gp], method="ward"), list(np.array(_ww_c)[_gp]), "WWII great powers")

print("\n" + "=" * 72)
print("COUNTRY-PERIOD VIEW")
print("=" * 72)
print(f"(country, period) rows: {len(cp)}")
print(f"silhouette per k {cp_ks}: {[round(s,3) for s in cp_sils]}")
print(f"best_k={cp_best_k} best_sil={cp_best_sil:.4f}")
print("tier sizes:")
for c in range(cp_best_k):
    print(f"  Tier {c}: {int(cp_sizes.get(c,0))} rows")
print(f"\nUS-WWII period-mean nuclear warheads: {us_wwii_nuc:.3f}")
print(f"KMeans/Ward agreement: {n_agree}/{len(cp)} = {pct_agree:.1f}%")
print(f"Tier 2 agreement: {tier2_agree}/{len(tier2)}")
print("\nTier 2 (top tier) membership by period:")
for p in PERIODS:
    sub = tier2[tier2["period"] == p]
    print(f"  {p:<14s} ({len(sub)}): {', '.join(sorted(sub['label'].tolist()))}")
# tier crossings
print("\nTier membership per country across periods (countries that move):")
pivot = cp.pivot_table(index="code", columns="period", values="kmeans_cluster", aggfunc="first")
for code_, r in pivot.iterrows():
    vals = r.dropna()
    if vals.nunique() > 1:
        lab = cp[cp["code"] == code_]["country"].iloc[0]
        print(f"  {lab} ({code_}): " +
              " ".join(f"{p}=T{int(r[p])}" for p in PERIODS if p in vals.index))

print("\n" + "=" * 72)
for f in sorted(os.listdir(OUTDIR)):
    print(f"WROTE {f}: {(OUTDIR / f).stat().st_size} bytes")
