"""
Headless export of the post-Cold-War sub-period figures for the results chapter
(the section that splits 1992-2014 at the 2006 break and contrasts Phase A with
Phase B), plus a verification dump of every number the section cites.

Replicates modeling_post_cold_war_subperiods.ipynb exactly:
  * per-sub-period KMeans (cell 7/10): both phases k=4, silhouette 0.399 / 0.415
  * top-tier membership (cell 19): Phase A = 7 states, Phase B = 8 (+ Israel)
  * top-tier Ward sub-dendrograms (cell 22)        -> 01_subperiod_dendrograms
  * top-tier PC1 positions across phases (cell 22) -> 02_pc1_compression
  * F-statistic per feature per phase (cell 25)    -> 03_subperiod_fstat
  * nuclear ablation (cell 27) and per-country decomposition (cell 29): printed

Three figures written at scale=3 to figures/subperiods/.

Run:  cd notebooks/exports && uv run python export_subperiod_figs.py
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import (
    load_data, prepare_features,
    FEATURES, SHORT_LABELS, RANDOM_STATE, N_INIT,
)
from viz import COUNTRY_STYLE, apply_theme, apply_print_fonts, print_px, print_sizes
from plots.country_style import PANEL_TITLE_PT

np.random.seed(RANDOM_STATE)

import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

OUTDIR = Path(__file__).resolve().parent.parent.parent / "figures" / "subperiods"
OUTDIR.mkdir(parents=True, exist_ok=True)
SCALE = 3


def save(fig, name):
    (OUTDIR / name).write_bytes(fig.to_image(format="png", scale=SCALE))


def set_panel_title_size(fig, titles, width, include=1.0):
    """Subplot titles are annotations; give them the panel-title print size (~8.4 pt)."""
    size = print_px(width, PANEL_TITLE_PT, include)
    for a in fig.layout.annotations:
        if a.text in titles:
            a.font.size = size


# The names double as panel and column labels in the figures, so they follow
# the chapter's wording, with plain hyphens in the year ranges.
SUB_PERIODS = {
    "Phase A (1992-2005)": (1992, 2005),
    "Phase B (2006-2014)": (2006, 2014),
}
SUB_PERIOD_CMAP = "Greens"
# Display names for print, as in §5.3: "Russia", never "Russian Federation".
DISPLAY = {"United States": "US", "Russian Federation": "Russia", "United Kingdom": "UK"}

# ----------------------------------------------------------------------
# Pipeline (cells 4, 7, 10)
# ----------------------------------------------------------------------
df = load_data()
df_model, X_scaled, scaler = prepare_features(df)
df_model["sub_period"] = df_model["year"].apply(
    lambda y: next((n for n, (a, b) in SUB_PERIODS.items() if a <= y <= b), np.nan))

K_RANGE = list(range(2, 9))
sub_results = {}
for name in SUB_PERIODS:
    mask = (df_model["sub_period"] == name).values
    X_sub = X_scaled[mask]
    sils = [silhouette_score(X_sub, KMeans(n_clusters=k, random_state=RANDOM_STATE,
            n_init=N_INIT).fit_predict(X_sub)) for k in K_RANGE]
    sub_results[name] = {"best_k": K_RANGE[int(np.argmax(sils))], "best_sil": max(sils)}

post_cw_mask = df_model["sub_period"].isin(SUB_PERIODS).values
pca_post = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_scaled[post_cw_mask])
_proj_post = pca_post.transform(X_scaled[post_cw_mask])
df_model.loc[post_cw_mask, "PC1_post"] = _proj_post[:, 0]
df_model.loc[post_cw_mask, "PC2_post"] = _proj_post[:, 1]

sub_models = {}
for name in SUB_PERIODS:
    mask = (df_model["sub_period"] == name).values
    X_sub = X_scaled[mask]
    best_k = sub_results[name]["best_k"]
    km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=N_INIT)
    raw = km.fit_predict(X_sub)
    pc1_local = df_model.loc[mask, "PC1_post"].values
    order = np.argsort([pc1_local[raw == c].mean() for c in range(best_k)])
    rank_map = {old: new for new, old in enumerate(order)}
    labels = np.array([rank_map[c] for c in raw])
    df_model.loc[mask, "cluster"] = labels
    sub_models[name] = {"k": best_k, "labels": labels, "mask": mask}

# ----------------------------------------------------------------------
# Top-tier per-country means, Ward linkage, PC1 (cell 22)
# ----------------------------------------------------------------------
panel = {}
for name, info in sub_models.items():
    sub_df = df_model.loc[info["mask"]].copy()
    sub_df["cluster"] = info["labels"]
    top_countries = sub_df.loc[sub_df["cluster"] == info["k"] - 1, "country"].unique()
    means = (df_model.loc[info["mask"]].loc[lambda d: d["country"].isin(top_countries)]
             .groupby("country")[FEATURES].mean())
    countries = means.index.tolist()
    X_top = scaler.transform(np.log1p(means.values))
    Z_top = linkage(X_top, method="ward")
    pc1_top = pca_post.transform(X_top)[:, 0]
    panel[name] = {"countries": countries, "Z": Z_top, "pc1": pc1_top,
                   "n": len(countries)}


# ======================================================================
# FIGURE 1 — the two top-tier sub-dendrograms (cell 22)
# ======================================================================
def compute_dendrogram_coords(Z, n):
    order = []
    def visit(node_id):
        if node_id < n:
            order.append(node_id); return
        visit(int(Z[node_id - n, 0])); visit(int(Z[node_id - n, 1]))
    visit(2 * n - 2)
    leaf_x = {leaf: i for i, leaf in enumerate(order)}
    node_x = dict(leaf_x)
    node_y = {leaf: 0.0 for leaf in leaf_x}
    links = []
    for k_idx, row in enumerate(Z):
        left, right, height = int(row[0]), int(row[1]), float(row[2])
        node_id = n + k_idx
        node_x[node_id] = 0.5 * (node_x[left] + node_x[right])
        node_y[node_id] = height
        links.append((node_x[left], node_x[left], node_y[left], height, node_id))
        links.append((node_x[left], node_x[right], height, height, node_id))
        links.append((node_x[right], node_x[right], node_y[right], height, node_id))
    return order, links


def axref(col): return "x" if col == 1 else f"x{col}"
def ayref(col): return "y" if col == 1 else f"y{col}"


SUB_K_TOP = {name: 3 for name in SUB_PERIODS}
DEND_WIDTH = 1180
text_px, title_px = print_sizes(DEND_WIDTH)
dend_titles = [f"{name}: top tier of {panel[name]['n']}" for name in SUB_PERIODS]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.07, subplot_titles=dend_titles)
leaf_names = []
for col, name in enumerate(SUB_PERIODS, start=1):
    countries, Z_top, n = panel[name]["countries"], panel[name]["Z"], panel[name]["n"]
    pc1_top = panel[name]["pc1"]
    sub_k = min(SUB_K_TOP[name], n - 1)
    sub_labels = fcluster(Z_top, t=sub_k, criterion="maxclust")
    sub_power = {c: pc1_top[sub_labels == c].mean() for c in np.unique(sub_labels)}
    ranked = sorted(sub_power, key=lambda c: -sub_power[c])
    shades = pc.sample_colorscale(
        SUB_PERIOD_CMAP, [0.88 - 0.55 * r / max(sub_k - 1, 1) for r in range(sub_k)])
    sub_color = {c: shades[r] for r, c in enumerate(ranked)}

    cache = {}
    def cluster_of(node_id, Z=Z_top, n=n, lc=sub_labels, cache=cache):
        if node_id in cache:
            return cache[node_id]
        if node_id < n:
            c = int(lc[node_id])
        else:
            row = Z[node_id - n]
            l, r = cluster_of(int(row[0])), cluster_of(int(row[1]))
            c = l if l == r else None
        cache[node_id] = c
        return c

    leaf_order, links = compute_dendrogram_coords(Z_top, n)
    buckets = defaultdict(lambda: {"x": [], "y": []})
    for x0, x1, y0, y1, node_id in links:
        c = cluster_of(node_id)
        color = "#888888" if c is None else sub_color[c]
        buckets[color]["x"].extend([x0, x1, None])
        buckets[color]["y"].extend([y0, y1, None])
    for color in ["#888888"] + [sub_color[c] for c in reversed(ranked)]:
        if color in buckets:
            fig.add_trace(go.Scatter(
                x=buckets[color]["x"], y=buckets[color]["y"], mode="lines",
                line=dict(color=color, width=1.8), hoverinfo="skip", showlegend=False,
            ), row=1, col=col)

    ordered_labels = [countries[i] for i in leaf_order]
    ordered_subc = [int(sub_labels[i]) for i in leaf_order]
    fig.add_trace(go.Scatter(
        x=list(range(n)), y=[0] * n, mode="markers",
        marker=dict(size=10, color=[sub_color[c] for c in ordered_subc],
                    line=dict(color="white", width=0.6)),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=col)
    # At print size a half-width panel leaves ~60 px per leaf, too narrow for
    # horizontal names ("Pakistan" next to "Israel" collides), so the labels are
    # vertical and centred under their leaf, as in the §5.3 WWII tree.
    for i, label in enumerate(ordered_labels):
        disp = "Russia" if label == "Russian Federation" else label
        leaf_names.append(disp)
        fig.add_annotation(
            xref=axref(col), yref=ayref(col), x=i, y=0, text=f"<b>{disp}</b>",
            showarrow=False, yshift=-10, textangle=-90,
            font=dict(size=text_px, color="#333"), xanchor="center", yanchor="top")
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False,
                     ticks="", range=[-0.6, n - 0.4], row=1, col=col)
    fig.update_yaxes(title_text="Ward distance" if col == 1 else None,
                     gridcolor="#f0f0f0", zeroline=False, rangemode="tozero", row=1, col=col)

# No subtitle: the caption carries the reading of the two trees.
margin_t = round(title_px * 2.4 + 8) + 40
margin_b = round(max(len(s) for s in leaf_names) * 0.66 * text_px + 30)
apply_theme(
    fig,
    title="Inside the Top Tier: China Finds a Partner in India",
    height=620, width=DEND_WIDTH, legend=False, margin_t=margin_t,
)
fig.update_layout(margin=dict(t=margin_t, l=round(text_px * 4.5), r=40, b=margin_b))
apply_print_fonts(fig, text_px, title_px)
set_panel_title_size(fig, dend_titles, DEND_WIDTH)
save(fig, "01_subperiod_dendrograms.png")


# ======================================================================
# FIGURE 2 — PC1 compression slope chart (the headline)
# ======================================================================
pc1_by = {name: dict(zip(panel[name]["countries"], panel[name]["pc1"])) for name in SUB_PERIODS}
A, B = list(SUB_PERIODS)
in_both = [c for c in pc1_by[A] if c in pc1_by[B]]
# One colour per country across the thesis: the palette majors (France and
# the UK included) keep their colours; Pakistan and Israel stay neutral grey.
NEUTRAL = "#b0b0b0"
SLOPE_WIDTH, SLOPE_INCLUDE = 940, 0.82      # results.tex includes it at 0.82\textwidth
text_px, title_px = print_sizes(SLOPE_WIDTH, include=SLOPE_INCLUDE)
# France and the UK sit ~0.05 (Phase A) and ~0.11 (Phase B) apart on PC1, so
# their labels overlapped: France is nudged up and the UK down (px, up = +).
LABEL_YSHIFT = {"France": 10, "United Kingdom": -10}
xA, xB = 0, 1
fig = go.Figure()
# connecting lines
for c in in_both:
    color = COUNTRY_STYLE.get(c, NEUTRAL)
    width = 3.4 if c in ("United States", "China") else (2.2 if c in COUNTRY_STYLE else 1.3)
    fig.add_trace(go.Scatter(
        x=[xA, xB], y=[pc1_by[A][c], pc1_by[B][c]], mode="lines+markers",
        line=dict(color=color, width=width),
        marker=dict(size=9, color=color, line=dict(width=0)),
        showlegend=False, hoverinfo="skip",
    ))
    lab = DISPLAY.get(c, c)
    label_color = color if c in COUNTRY_STYLE else "#888"
    dy = LABEL_YSHIFT.get(c, 0)
    fig.add_annotation(x=xA, y=pc1_by[A][c], text=lab, showarrow=False,
                       xshift=-10, yshift=dy, xanchor="right", font=dict(color=label_color))
    fig.add_annotation(x=xB, y=pc1_by[B][c], text=lab, showarrow=False,
                       xshift=10, yshift=dy, xanchor="left", font=dict(color=label_color))
# Israel: Phase-B-only entrant
isr = pc1_by[B].get("Israel")
if isr is not None:
    fig.add_trace(go.Scatter(
        x=[xB], y=[isr], mode="markers", marker=dict(size=9, color=NEUTRAL,
        symbol="circle-open", line=dict(width=2, color="#999")), showlegend=False, hoverinfo="skip"))
    fig.add_annotation(x=xB, y=isr, text="Israel (Phase B only)", showarrow=False,
                       xshift=10, xanchor="left", font=dict(color="#888"))

# gap brackets US-China
for x, lab in ((xA, A), (xB, B)):
    us, cn = pc1_by[A if x == xA else B]["United States"], pc1_by[A if x == xA else B]["China"]
    gap = us - cn
    fig.add_annotation(
        x=x, y=(us + cn) / 2 + (1.2 if x == xA else 0.7),
        text=f"<b>US-China gap<br>{gap:.2f}</b>",
        showarrow=False, font=dict(color="#222"),
        bgcolor="rgba(255,255,255,0.85)", borderpad=3,
        xshift=70 if x == xA else -70,
    )

# No subtitle: the caption says what the axis is and how the two states move.
margin_t = round(title_px * 2.4 + 8) + 40
apply_theme(
    fig,
    title="The Unipolar Moment Ends by Compression, Not Decline",
    height=600, width=SLOPE_WIDTH, legend=False, margin_t=margin_t,
)
fig.update_layout(
    xaxis=dict(tickmode="array", tickvals=[xA, xB], ticktext=[A, B],
               # Wider on the right so "Israel (Phase B only)" is not clipped.
               range=[-0.45, 1.62], showgrid=False, zeroline=False),
    yaxis=dict(title="Position on the size axis (PC1)", gridcolor="#eee", zeroline=False),
    margin=dict(t=margin_t, l=round(text_px * 4.5), r=30, b=round(text_px * 3)),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "02_pc1_compression.png")


# ======================================================================
# FIGURE 3 — F-statistic per feature, Phase A vs Phase B (cell 25)
# ======================================================================
fstat_rows = []
for name, info in sub_models.items():
    F, _ = f_classif(X_scaled[info["mask"]], info["labels"])
    for feat, f_val in zip(FEATURES, F):
        fstat_rows.append({"period": name, "feature": SHORT_LABELS[feat], "F": f_val})
fstat = (pd.DataFrame(fstat_rows).pivot(index="feature", columns="period", values="F")
         [list(SUB_PERIODS)])
fstat_pct = fstat.div(fstat.sum(axis=0), axis=1) * 100
fstat_pct = fstat_pct.loc[fstat_pct.mean(axis=1).sort_values(ascending=False).index]

FSTAT_WIDTH, FSTAT_INCLUDE = 860, 0.72      # results.tex includes it at 0.72\textwidth
text_px, title_px = print_sizes(FSTAT_WIDTH, include=FSTAT_INCLUDE)
FSTAT_MAX = float(fstat_pct.values.max())


def _luminance(rgb):
    """WCAG relative luminance of an 'rgb(r, g, b)' string."""
    chans = [float(v) / 255 for v in rgb[rgb.index("(") + 1:-1].split(",")]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


fig = go.Figure(go.Heatmap(
    z=fstat_pct.values, x=list(fstat_pct.columns), y=list(fstat_pct.index),
    colorscale="YlOrRd", zmin=0, zmax=FSTAT_MAX,
    # Few ticks and a short title, as in the §5.3 heatmaps.
    colorbar=dict(title=dict(text="% of F", font=dict(size=text_px)), thickness=14, len=0.85,
                  tickmode="array", tickvals=[0, 20, 40], tickfont=dict(size=text_px)),
    xgap=2, ygap=2, hovertemplate="<b>%{y}</b><br>%{x}<br>%{z:.1f}%<extra></extra>",
))
# Cell values in dark or white text, whichever contrasts more with the fill:
# dark text was unreadable on the Phase B nuclear cell.
for r, feat in enumerate(fstat_pct.index):
    for c, col in enumerate(fstat_pct.columns):
        v = fstat_pct.iloc[r, c]
        lum = _luminance(pc.sample_colorscale("YlOrRd", [v / FSTAT_MAX])[0])
        white = 1.05 / (lum + 0.05) > (lum + 0.05) / (0.0159 + 0.05)   # vs #222
        fig.add_annotation(x=col, y=feat, text=f"{v:.0f}", showarrow=False,
                           font=dict(color="white" if white else "#222"))
# No subtitle: the caption says what the shares are. The longer title proposal
# ("As the Great Powers Converge, ...") is wider than the figure at print size.
margin_t = round(title_px * 2.4 + 8) + 20
apply_theme(
    fig,
    title="Nuclear Becomes the Last Axis Standing",
    height=520, width=FSTAT_WIDTH, legend=False, margin_t=margin_t,
)
fig.update_xaxes(side="bottom", showgrid=False, ticks="", showline=False, zeroline=False)
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False, autorange="reversed")
fig.update_layout(margin=dict(t=margin_t, l=round(text_px * 6.5), r=30, b=round(text_px * 2.5)))
apply_print_fonts(fig, text_px, title_px)
save(fig, "03_subperiod_fstat.png")


# ======================================================================
# FIGURE 4 — country-year clusters in the shared PC space (cell 22)
# The establishing 2D PCA projection of both phases, top tier labelled.
# ======================================================================
# The §5.3 centroid names for k = 4, weakest to strongest.
TIER_NAMES = {4: ["Minor", "Mid", "Major", "Dominant"]}

# Readable short names; US/UK kept as the two universally-understood abbreviations.
LABEL_CODES = {
    "United States": "US", "China": "China", "Russian Federation": "Russia",
    "France": "France", "United Kingdom": "UK", "India": "India",
    "Pakistan": "Pakistan", "Israel": "Israel",
}

# ----------------------------------------------------------------------
# Manual label placement. Each entry is the (dx, dy) offset, IN PLOT UNITS,
# of the label text from its country's mean point; a thin leader connects the
# two. Edit these by hand to nudge any label — positive dx = right, positive
# dy = up. Countries not listed default to (0, 0.6) (sit just above the point).
# Keys are per sub-period because the two phases place the same states
# differently. The axis ranges below are roughly PC1 -7..8, PC2 -3.5..4.
# ----------------------------------------------------------------------
LABEL_OFFSETS = {
    "Phase A (1992-2005)": {
        "United States":      (0.0,  0.7),
        "China":              (0.6, -0.2),
        "Russian Federation": (0.3,  0.8),
        "France":             (0.0,  0.8),
        "United Kingdom":     (-0.7, 0.4),
        "India":              (0.0, -0.6),
        "Pakistan":           (-1.3, -0.8),
    },
    "Phase B (2006-2014)": {
        # At print size the Israel, UK and France labels collided, and China's
        # ran off the right edge: Israel and the UK go up, France up-right,
        # Russia and China to the left of their points.
        "United States":      (0.2,  0.7),
        "China":              (-1.5,  0.1),
        "Russian Federation": (-1.5, -0.2),
        "France":             (1.6,  1.0),
        "United Kingdom":     (-0.3, 1.3),
        "India":              (0.0, -0.6),
        "Pakistan":           (-1.3, -0.4),
        "Israel":             (0.3,  1.8),
    },
}
DEFAULT_OFFSET = (0.0, 0.6)

x_min = df_model.loc[post_cw_mask, "PC1_post"].min() - 0.5
x_max = df_model.loc[post_cw_mask, "PC1_post"].max() + 0.5
y_min = df_model.loc[post_cw_mask, "PC2_post"].min() - 0.9
y_max = df_model.loc[post_cw_mask, "PC2_post"].max() + 0.6
ev1, ev2 = pca_post.explained_variance_ratio_

SCATTER_WIDTH = 1180
text_px, title_px = print_sizes(SCATTER_WIDTH)
scatter_titles = [f"{name}, k = {info['k']}" for name, info in sub_models.items()]
fig = make_subplots(rows=1, cols=2, subplot_titles=scatter_titles,
                    shared_yaxes=True, horizontal_spacing=0.06)

for col, (name, info) in enumerate(sub_models.items(), start=1):
    k = info["k"]
    shades = pc.sample_colorscale(
        SUB_PERIOD_CMAP, [0.30 + 0.55 * i / max(k - 1, 1) for i in range(k)])
    sub_df = df_model.loc[info["mask"]].copy()
    sub_df["cluster"] = info["labels"]
    for c in range(k):
        sel = sub_df[sub_df["cluster"] == c]
        fig.add_trace(go.Scattergl(
            x=sel["PC1_post"], y=sel["PC2_post"], mode="markers",
            marker=dict(size=6, color=shades[c], opacity=0.65, line=dict(width=0)),
            name=TIER_NAMES[k][c], showlegend=(col == 1), legendgroup=TIER_NAMES[k][c],
        ), row=1, col=col)

    # Label only the top tier, placed by hand via LABEL_OFFSETS with a thin leader
    # to each point. Annotations carry a white backing box so they stay legible
    # over the dense point cloud (e.g. Pakistan, India).
    top = sub_df[sub_df["cluster"] == k - 1]
    offsets = LABEL_OFFSETS.get(name, {})
    for country, g in top.groupby("country"):
        px, py = g["PC1_post"].mean(), g["PC2_post"].mean()
        dx, dy = offsets.get(country, DEFAULT_OFFSET)
        fig.add_annotation(
            xref=axref(col), yref=ayref(col), axref=axref(col), ayref=ayref(col),
            x=px, y=py, ax=px + dx, ay=py + dy,
            text=LABEL_CODES.get(country, country), showarrow=True,
            arrowwidth=0.6, arrowcolor="#aaa", arrowhead=0,
            font=dict(color="#222"),
            bgcolor="rgba(255,255,255,0.75)", borderpad=1,
        )

    # Axis titles in the §5.3 style (03_pca_projection): colons, not dashes;
    # PC2 on two lines, as one line is longer than the plot is tall.
    fig.update_xaxes(title_text=f"PC1: overall national size ({ev1:.1%} of variance)",
                     range=[x_min, x_max], row=1, col=col)
    if col == 1:
        fig.update_yaxes(
            title_text=f"PC2: wealth & trade vs. demographic mass<br>({ev2:.1%} of variance)",
            range=[y_min, y_max], row=1, col=col)
    else:
        fig.update_yaxes(range=[y_min, y_max], row=1, col=col)

# No subtitle: the caption says what the PC space and the tier shades are.
margin_t = round(title_px * 2.4 + 8) + 40
apply_theme(
    fig,
    title="A Wider Top Tier After 2006",
    height=640, width=SCATTER_WIDTH, margin_t=margin_t,
)
# Drop the legend below the panels so it clears the subplot titles at the top.
fig.update_layout(
    legend=dict(orientation="h", yanchor="top", y=-0.17, xanchor="center", x=0.5),
    margin=dict(t=margin_t, l=round(text_px * 6), r=30, b=round(text_px * 7)),
)
apply_print_fonts(fig, text_px, title_px)
set_panel_title_size(fig, scatter_titles, SCATTER_WIDTH)
save(fig, "04_subperiod_scatter.png")


# ======================================================================
# VERIFICATION DUMP
# ======================================================================
print("\n" + "=" * 68)
print("VERIFICATION — sub-period section")
print("=" * 68)
for name in SUB_PERIODS:
    print(f"  {name}: best_k={sub_results[name]['best_k']}, "
          f"silhouette={sub_results[name]['best_sil']:.3f}")

for name in SUB_PERIODS:
    countries, Z, n = panel[name]["countries"], panel[name]["Z"], panel[name]["n"]
    pc1 = panel[name]["pc1"]
    print(f"\n[{name}] top tier ({n}):")
    order = np.argsort(-pc1)
    for i in order:
        print(f"    {countries[i]:<24} PC1={pc1[i]:.2f}")
    def nm(nid): return countries[nid] if nid < n else f"node{nid}"
    print("  Ward merges:")
    for i, row in enumerate(Z):
        print(f"    {nm(int(row[0]))} + {nm(int(row[1]))}  d={row[2]:.2f}")

gA = pc1_by[A]["United States"] - pc1_by[A]["China"]
gB = pc1_by[B]["United States"] - pc1_by[B]["China"]
print(f"\n  US-China PC1 gap: Phase A {gA:.2f} -> Phase B {gB:.2f} "
      f"(shrinks {100*(gA-gB)/gA:.0f}%)")

print("\n  F-share (% of phase total):")
print(fstat_pct.round(1).to_string())

# ablation
FEATURES_NO_NUC = [f for f in FEATURES if f != "number of nuclear warheads"]
df_nn = df.dropna(subset=FEATURES_NO_NUC).copy()
X_nn = StandardScaler().fit_transform(np.log1p(df_nn[FEATURES_NO_NUC].values))
pca_nn = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_nn)
print("\n  Nuclear ablation:")
for name, info in sub_models.items():
    y0, y1 = SUB_PERIODS[name]
    mask_nn = ((df_nn["year"] >= y0) & (df_nn["year"] <= y1)).values
    X_p = X_nn[mask_nn]
    k = info["k"]
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(X_p)
    pc1 = pca_nn.transform(X_p)[:, 0]
    rank = pd.Series(pc1).groupby(km.labels_).mean().sort_values().index.astype(int)
    rmap = {old: new for new, old in enumerate(rank)}
    relabeled = np.array([rmap[l] for l in km.labels_])
    nn_top = set(df_nn.loc[mask_nn].loc[relabeled == k - 1, "country"].unique())
    mask = info["mask"]
    orig = set(df_model.loc[mask].loc[df_model.loc[mask, "cluster"] == k - 1, "country"].unique())
    j = 100 * len(orig & nn_top) / len(orig | nn_top)
    print(f"    {name}: {len(orig)} -> {len(nn_top)}, Jaccard {j:.0f}%, "
          f"dropped: {', '.join(sorted(orig - nn_top)) or 'none'}")

# per-country nuclear contribution
print("\n  Per-country nuclear push (% of distance):")
for name, info in sub_models.items():
    mask = info["mask"]
    X_p = X_scaled[mask]
    labels = info["labels"]
    top_mask = labels == info["k"] - 1
    sq = (X_p[top_mask] - X_p[~top_mask].mean(axis=0)) ** 2
    obs = pd.DataFrame(sq, columns=[SHORT_LABELS[f] for f in FEATURES])
    obs["country"] = df_model.loc[mask].loc[top_mask, "country"].values
    pcty = obs.groupby("country").mean()
    pct = pcty.div(pcty.sum(axis=1), axis=0) * 100
    nuc = pct["Nuclear"].sort_values(ascending=False)
    print(f"    {name} (avg {pct['Nuclear'].mean():.1f}%): "
          + ", ".join(f"{DISPLAY.get(c,c)} {v:.0f}" for c, v in nuc.items()))

print("\nFigures written to", OUTDIR)
for p in sorted(OUTDIR.glob("*.png")):
    print("  ", p.name, f"({p.stat().st_size//1024} KB)")
