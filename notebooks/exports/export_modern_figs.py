"""
Headless export of the modern-panel (2015-2024; no 2025 row is complete) figures for results section 5.6,
plus a verification dump of every number the section cites.

Replicates modeling_country_years_modern.ipynb exactly, and recomputes the legacy
loadings alongside so the "same axes recur" claim is a direct side-by-side:
  * PCA loadings, legacy vs modern (cells 6/8)     -> 01_loadings_legacy_vs_modern
  * top-tier Ward sub-dendrogram (cells 17-20)      -> 02_modern_top_tier
  * country-years in the modern PC space (cell 13)  -> 03_modern_scatter
  * KMeans k=4 top tier, F-statistic, nuclear ablation, per-country nuclear push,
    cross-era continuity ratios: printed in the verification dump

Three figures written at scale=3 to figures/modern/.

Run:  cd notebooks/exports && uv run python export_modern_figs.py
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
from viz import apply_theme, PERIOD_STYLE, period_color, apply_print_fonts, print_px, print_sizes
from plots.country_style import PANEL_TITLE_PT

np.random.seed(RANDOM_STATE)

# kaleido v1 derives a default export filename from the title text even when
# to_image only returns bytes; long titles overflow the filename limit.
import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

OUTDIR = Path(__file__).resolve().parent.parent.parent / "figures" / "modern"
OUTDIR.mkdir(parents=True, exist_ok=True)
SCALE = 3
PERIOD_CMAP = PERIOD_STYLE["Modern"]["cmap"]
PERIOD_COLOR = period_color("Modern")


def save(fig, name):
    (OUTDIR / name).write_bytes(fig.to_image(format="png", scale=SCALE))


def set_panel_title_size(fig, titles, width, include=1.0):
    """Subplot titles are annotations; give them the panel-title print size (~8.4 pt)."""
    size = print_px(width, PANEL_TITLE_PT, include)
    for a in fig.layout.annotations:
        if a.text in titles:
            a.font.size = size


def _luminance(rgb):
    """WCAG relative luminance of an 'rgb(r, g, b)' string."""
    chans = [float(v) / 255 for v in rgb[rgb.index("(") + 1:-1].split(",")]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


# Display names for print: the modern data says "United States of America".
DISPLAY = {"United States of America": "United States", "Russian Federation": "Russia"}


# ----------------------------------------------------------------------
# PCA on both panels (legacy cell 6 path, modern cell 6 path)
# ----------------------------------------------------------------------
def pca_loadings(modern, n_pcs=4):
    df = load_data(modern=modern)
    df_model, X_scaled, scaler = prepare_features(df)
    pca = PCA(n_components=10, random_state=RANDOM_STATE).fit(X_scaled)
    var = pca.explained_variance_ratio_
    comps = pca.components_
    return df, df_model, X_scaled, scaler, pca, var, comps


(_, _, Xl, _, _, var_l, comps_l) = pca_loadings(False)
(df_m, df_model_m, X_m, scaler_m, pca_m, var_m, comps_m) = pca_loadings(True)

N_PCS = 4
# Sign-align the modern components to the legacy ones (PCA sign is arbitrary;
# flipping a component is a valid freedom, done here only so the two heatmaps
# share a colour convention and the magnitude agreement is legible).
comps_m_aligned = comps_m.copy()
for i in range(N_PCS):
    if np.dot(comps_l[i], comps_m[i]) < 0:
        comps_m_aligned[i] = -comps_m[i]


# ======================================================================
# FIGURE 1 - loadings, legacy vs modern, side by side
# ======================================================================
def loadings_df(comps, var):
    return pd.DataFrame(
        comps[:N_PCS].T,
        index=[SHORT_LABELS[f] for f in FEATURES],
        # One decimal, as in country_years 07.
        columns=[f"PC{i+1} ({v*100:.1f}%)" for i, v in enumerate(var[:N_PCS])],
    )


L_legacy = loadings_df(comps_l, var_l)
L_modern = loadings_df(comps_m_aligned, var_m)

# Same visual language as country_years 07: RdBu on the full -1..1 range,
# colour-bar ticks -1 / 0 / 1, and cell text dark or white by contrast.
LOAD_WIDTH = 1180
text_px, title_px = print_sizes(LOAD_WIDTH)
load_titles = ["Legacy panel (1939-2014)", "Modern panel (2015-2024)"]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.04, subplot_titles=load_titles)
for col, L in enumerate([L_legacy, L_modern], start=1):
    fig.add_trace(go.Heatmap(
        z=L.values, x=list(L.columns), y=list(L.index),
        colorscale="RdBu", reversescale=True, zmin=-1, zmax=1, zmid=0,
        showscale=(col == 2),
        colorbar=dict(title=dict(text="Loading", font=dict(size=text_px)), thickness=14, len=0.85,
                      tickmode="array", tickvals=[-1, 0, 1], ticktext=["-1", "0", "1"],
                      tickfont=dict(size=text_px)) if col == 2 else None,
        hovertemplate="<b>%{y}</b><br>%{x}<br>loading = %{z:.3f}<extra></extra>",
        xgap=2, ygap=2,
    ), row=1, col=col)
    # Dark text was unreadable on the darkest cells (Nuclear 0.97 on legacy
    # PC3, Mil. expend. 0.94 on modern PC4): there it turns white.
    for r, feat in enumerate(L.index):
        for c, pcname in enumerate(L.columns):
            v = L.iloc[r, c]
            lum = _luminance(pc.sample_colorscale("RdBu_r", [(v + 1) / 2])[0])
            white = 1.05 / (lum + 0.05) > (lum + 0.05) / (0.0159 + 0.05)   # vs #222
            fig.add_annotation(x=pcname, y=feat, text=f"{v:.2f}", showarrow=False,
                               font=dict(color="white" if white else "#222"), row=1, col=col)
    # Headers on two lines ("PC1" over "(61.3%)"): on one line at print size
    # they were wider than a cell and plotly tilted them.
    fig.update_xaxes(side="bottom", showgrid=False, ticks="", showline=False, zeroline=False,
                     tickmode="array", tickvals=list(L.columns),
                     ticktext=[h.replace(" ", "<br>") for h in L.columns], tickangle=0,
                     row=1, col=col)
    # Both panels list the features in the same order, so the names show once.
    fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False,
                     autorange="reversed", showticklabels=(col == 1), row=1, col=col)

# No subtitle: the caption says which components recur. The old title claimed
# all four axes recur, but only PC1-PC3 do: modern PC4 is military spending alone.
margin_t = round(title_px * 2.4 + 8) + 40
apply_theme(
    fig,
    title="The Same Leading Axes, Recovered From Largely Separate Sources",
    height=560, width=LOAD_WIDTH, legend=False, margin_t=margin_t,
)
fig.update_layout(margin=dict(t=margin_t, l=round(text_px * 6.5), r=40, b=round(text_px * 2.5)))
apply_print_fonts(fig, text_px, title_px)
set_panel_title_size(fig, load_titles, LOAD_WIDTH)
save(fig, "01_loadings_legacy_vs_modern.png")


# ======================================================================
# Modern KMeans (k=4 comparable) + hierarchical top tier (cells 13/17-20)
# ======================================================================
pca_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_m)
df_model_m = df_model_m.copy()
df_model_m["PC1"] = pca_2d.transform(X_m)[:, 0]

K_RANGE = list(range(2, 9))
sils = [silhouette_score(X_m, KMeans(n_clusters=k, random_state=RANDOM_STATE,
        n_init=N_INIT).fit_predict(X_m)) for k in K_RANGE]
best_k = K_RANGE[int(np.argmax(sils))]
best_sil = max(sils)


def fit_and_order(k):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(X_m)
    pc1_means = pd.Series(df_model_m["PC1"].values).groupby(km.labels_).mean().sort_values()
    rank_map = {old: new for new, old in enumerate(pc1_means.index.astype(int))}
    return np.array([rank_map[l] for l in km.labels_])


df_model_m["cluster_k4"] = fit_and_order(4)

# Hierarchical on country means (cell 17-20)
country_means = df_model_m.groupby("country")[FEATURES].mean()
X_cm = scaler_m.transform(np.log1p(country_means.values))
countries_arr = np.array(country_means.index.tolist())
Z_outer = linkage(X_cm, method="ward")
K_OUTER = 4
labels_outer = fcluster(Z_outer, t=K_OUTER, criterion="maxclust")
pc1_country = pca_2d.transform(X_cm)[:, 0]
cluster_means = {c: pc1_country[labels_outer == c].mean() for c in np.unique(labels_outer)}
top_cluster_id = max(cluster_means, key=cluster_means.get)
top_mask = labels_outer == top_cluster_id
top_countries = countries_arr[top_mask]
X_top = X_cm[top_mask]
n_top = len(top_countries)
Z_top = linkage(X_top, method="ward")
pc1_top = pca_2d.transform(X_top)[:, 0]


# ======================================================================
# FIGURE 2 - modern top-tier sub-dendrogram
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


SUB_K = 3
sub_labels = fcluster(Z_top, t=SUB_K, criterion="maxclust")
sub_power = {c: pc1_top[sub_labels == c].mean() for c in np.unique(sub_labels)}
sub_ranked = sorted(sub_power, key=lambda c: -sub_power[c])
shades = pc.sample_colorscale(PERIOD_CMAP, [0.88 - 0.55 * r / max(SUB_K - 1, 1) for r in range(SUB_K)])
sub_color = {c: shades[r] for r, c in enumerate(sub_ranked)}

cache = {}
def cluster_of(node_id, Z=Z_top, n=n_top, lc=sub_labels):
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


leaf_order, links = compute_dendrogram_coords(Z_top, n_top)
buckets = defaultdict(lambda: {"x": [], "y": []})
for x0, x1, y0, y1, node_id in links:
    c = cluster_of(node_id)
    color = "#888888" if c is None else sub_color[c]
    buckets[color]["x"].extend([x0, x1, None])
    buckets[color]["y"].extend([y0, y1, None])

fig = go.Figure()
for color in ["#888888"] + [sub_color[c] for c in reversed(sub_ranked)]:
    if color in buckets:
        fig.add_trace(go.Scatter(
            x=buckets[color]["x"], y=buckets[color]["y"], mode="lines",
            line=dict(color=color, width=1.8), hoverinfo="skip", showlegend=False))

ordered_labels = [top_countries[i] for i in leaf_order]
ordered_subc = [int(sub_labels[i]) for i in leaf_order]
fig.add_trace(go.Scatter(
    x=list(range(n_top)), y=[0] * n_top, mode="markers",
    marker=dict(size=10, color=[sub_color[c] for c in ordered_subc],
                line=dict(color="white", width=0.6)),
    showlegend=False, hoverinfo="skip"))
# Tree style of the §5.3 Cold War / post-Cold War trees (export_country_years_figs
# build_top_tier_fig, width 1000): horizontal leaf labels at print size, the
# long "United ..." names on two lines so they clear their neighbours.
TREE_WIDTH = 1000
text_px, title_px = print_sizes(TREE_WIDTH)
for i, label in enumerate(ordered_labels):
    disp = DISPLAY.get(label, label)
    if disp.startswith("United "):
        disp = disp.replace(" ", "<br>", 1)
    fig.add_annotation(x=i, y=0, text=f"<b>{disp}</b>", showarrow=False,
                       yshift=-10, font=dict(size=text_px, color="#333"),
                       xanchor="center", yanchor="top")

# No subtitle: the merge heights are in the text beside the figure.
margin_t = round(title_px * 2.4 + 8) + 40
margin_b = round(2.9 * text_px + 30)
apply_theme(
    fig,
    title="Four Pairs and No Single State Set Apart in the Modern Top Tier",
    height=560, width=TREE_WIDTH, legend=False, margin_t=margin_t, subtitle_size=text_px,
)
fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, ticks="",
                 range=[-0.6, n_top - 0.4])
fig.update_yaxes(title_text="Ward distance", gridcolor="#f0f0f0", zeroline=False, rangemode="tozero")
fig.update_layout(margin=dict(t=margin_t, l=round(text_px * 4.5), r=40, b=margin_b))
apply_print_fonts(fig, text_px, title_px)
save(fig, "02_modern_top_tier.png")


# ======================================================================
# FIGURE 3 - modern country-years in the shared PC space (the trajectory)
# The establishing 2D projection backing "The Trajectory Holds": top tier
# labelled, the US holding the far edge of the size axis as China pushes out.
# Mirrors the country-years and sub-period scatters so the modern section
# carries the same establishing view every other modelling section has.
# ======================================================================
proj_2d = pca_2d.transform(X_m)
pc1_plot, pc2_plot = proj_2d[:, 0].copy(), proj_2d[:, 1]
K_SCAT = 4
top_mask_plot = df_model_m["cluster_k4"].values == K_SCAT - 1
# PCA sign is arbitrary; orient PC1 so the strongest tier sits at the right edge.
if pc1_plot[top_mask_plot].mean() < pc1_plot.mean():
    pc1_plot = -pc1_plot
df_model_m["PC1_plot"] = pc1_plot
df_model_m["PC2_plot"] = pc2_plot
ev1, ev2 = pca_2d.explained_variance_ratio_

# The §5.3 centroid names for k = 4, weakest to strongest.
TIER_NAMES = ["Minor", "Mid", "Major", "Dominant"]
# Modern panel country names ("United States of America", "Russia") differ from
# the legacy panel's; keys must match the modern names exactly.
LABEL_CODES = {
    "United States of America": "US", "China": "China", "Russia": "Russia",
    "France": "France", "United Kingdom": "UK", "India": "India",
    "Pakistan": "Pakistan",
}
# Manual label nudges (plot units) so the seven top-tier labels clear the cloud;
# positive dx = right, positive dy = up. Edit by hand to taste.
LABEL_OFFSETS = {
    "United States of America": (0.3,  0.7),
    "China":                    (0.5, -0.6),
    "Russia":                   (-0.6, 0.8),
    "France":                   (0.6,  0.5),
    "United Kingdom":           (-0.8, 0.6),
    # Left of its points: below them, at print size, it sat on the x axis.
    "India":                    (-0.9, 0.0),
    "Pakistan":                 (-1.0, -0.6),
}
DEFAULT_OFFSET = (0.0, 0.6)

x_min, x_max = pc1_plot.min() - 0.5, pc1_plot.max() + 0.9
y_min, y_max = pc2_plot.min() - 0.7, pc2_plot.max() + 0.6
shades = pc.sample_colorscale(PERIOD_CMAP, [0.30 + 0.55 * i / (K_SCAT - 1) for i in range(K_SCAT)])

fig = go.Figure()
for c in range(K_SCAT):
    sel = df_model_m[df_model_m["cluster_k4"] == c]
    fig.add_trace(go.Scattergl(
        x=sel["PC1_plot"], y=sel["PC2_plot"], mode="markers",
        marker=dict(size=6, color=shades[c], opacity=0.65, line=dict(width=0)),
        name=TIER_NAMES[c],
    ))

top = df_model_m[df_model_m["cluster_k4"] == K_SCAT - 1]
for country, g in top.groupby("country"):
    px, py = g["PC1_plot"].mean(), g["PC2_plot"].mean()
    dx, dy = LABEL_OFFSETS.get(country, DEFAULT_OFFSET)
    fig.add_annotation(
        x=px, y=py, ax=px + dx, ay=py + dy, axref="x", ayref="y",
        text=LABEL_CODES.get(country, country), showarrow=True,
        arrowwidth=0.6, arrowcolor="#aaa", arrowhead=0,
        font=dict(color="#222"),
        bgcolor="rgba(255,255,255,0.75)", borderpad=1,
    )

# No subtitle. The old one said the US holds the far edge of the size axis,
# but China's mean lies beyond it (PC1 7.52 vs 7.22).
SCAT_WIDTH = 1020
text_px, title_px = print_sizes(SCAT_WIDTH)
margin_t = round(title_px * 2.4 + 8) + 40
apply_theme(
    fig,
    title="China Lies Beyond the US on the Size Axis (2015-2024)",
    height=600, width=SCAT_WIDTH, margin_t=margin_t,
)
# Axis titles in the country_years 03 style: colons, not dashes; PC2 on two
# lines, as one line is longer than the plot is tall.
fig.update_xaxes(title_text=f"PC1: overall national size ({ev1:.1%} of variance)",
                 range=[x_min, x_max], gridcolor="#f0f0f0", zeroline=False)
fig.update_yaxes(title_text=f"PC2: wealth & trade vs. demographic mass<br>({ev2:.1%} of variance)",
                 range=[y_min, y_max], gridcolor="#f0f0f0", zeroline=False)
fig.update_layout(
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
    margin=dict(t=margin_t, l=round(text_px * 6), r=30, b=round(text_px * 7)),
)
apply_print_fonts(fig, text_px, title_px)
save(fig, "03_modern_scatter.png")


# ======================================================================
# Cross-era continuity (cell 25) - computed for the prose ratios and the
# verification dump only; no longer rendered as a chapter figure.
# ======================================================================
df_legacy = load_data(modern=False)
df_modern = load_data(modern=True)
leg_2014 = df_legacy[df_legacy["year"] == 2014].set_index("code")[FEATURES]
mod_2015 = df_modern[df_modern["year"] == 2015].set_index("code")[FEATURES]
shared = leg_2014.index.intersection(mod_2015.index)

rows = []
for feat in FEATURES:
    a = leg_2014.loc[shared, feat]
    b = mod_2015.loc[shared, feat]
    mask = a.notna() & b.notna() & (a != 0)
    ratios = (b[mask] / a[mask]).dropna()
    if len(ratios) == 0:
        rows.append({"feature": SHORT_LABELS[feat], "n": 0, "median": np.nan,
                     "q25": np.nan, "q75": np.nan})
        continue
    rows.append({"feature": SHORT_LABELS[feat], "n": int(len(ratios)),
                 "median": float(ratios.median()),
                 "q25": float(ratios.quantile(0.25)),
                 "q75": float(ratios.quantile(0.75))})

continuity = pd.DataFrame(rows).sort_values(
    "median", key=lambda s: (s - 1).abs(), ascending=False)


# ======================================================================
# VERIFICATION DUMP
# ======================================================================
print("\n" + "=" * 70)
print("VERIFICATION - modern panel section (5.6)")
print("=" * 70)

print("\n[PCA variance] first 4 PCs (PC = size / wealth-mass / nuclear / mil-industry):")
print("  legacy:", ", ".join(f"PC{i+1} {v*100:.1f}%" for i, v in enumerate(var_l[:4])),
      f" | sum {var_l[:4].sum()*100:.1f}%")
print("  modern:", ", ".join(f"PC{i+1} {v*100:.1f}%" for i, v in enumerate(var_m[:4])),
      f" | sum {var_m[:4].sum()*100:.1f}%")
print("\n[Modern loadings, sign-aligned to legacy]:")
print(L_modern.round(2).to_string())

print(f"\n[KMeans] silhouette-optimal k = {best_k} (sil {best_sil:.3f})")
k4_top = sorted(df_model_m.loc[df_model_m['cluster_k4'] == df_model_m['cluster_k4'].max(),
                'country'].unique())
print(f"  k=4 top tier ({len(k4_top)}): {', '.join(k4_top)}")

print(f"\n[Hierarchical] top tier ({n_top}): {', '.join(sorted(top_countries))}")
order = np.argsort(-pc1_top)
for i in order:
    print(f"    {top_countries[i]:<22} PC1={pc1_top[i]:.2f}")
def nm(nid): return top_countries[nid] if nid < n_top else f"node{nid}"
print("  Ward merge sequence:")
for i, row in enumerate(Z_top):
    print(f"    {nm(int(row[0]))} + {nm(int(row[1]))}  d={row[2]:.2f}")

# F-statistic (k=4)
labels = df_model_m["cluster_k4"].astype(int).values
F, _ = f_classif(X_m, labels)
fstat = pd.DataFrame({"feature": [SHORT_LABELS[f] for f in FEATURES], "F": F})
fstat["pct"] = 100 * fstat["F"] / fstat["F"].sum()
fstat = fstat.sort_values("pct", ascending=False)
print("\n[F-statistic, k=4] % of separating power:")
print(fstat.round(1).to_string(index=False))

# ablation
FEATURES_NO_NUC = [f for f in FEATURES if f != "number of nuclear warheads"]
df_nn = df_modern.dropna(subset=FEATURES_NO_NUC).copy()
X_nn = StandardScaler().fit_transform(np.log1p(df_nn[FEATURES_NO_NUC].values))
pca_nn = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_nn)
km_nn = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=N_INIT).fit(X_nn)
pc1_nn = pca_nn.transform(X_nn)[:, 0]
rank = pd.Series(pc1_nn).groupby(km_nn.labels_).mean().sort_values().index.astype(int)
rmap = {old: new for new, old in enumerate(rank)}
labels_nn = np.array([rmap[l] for l in km_nn.labels_])
top_nn = set(df_nn.loc[labels_nn == 3, "country"].unique())
top_orig = set(df_model_m.loc[df_model_m["cluster_k4"] == 3, "country"].unique())
jacc = 100 * len(top_orig & top_nn) / len(top_orig | top_nn)
print(f"\n[Ablation, k=4] {len(top_orig)} -> {len(top_nn)}, Jaccard {jacc:.0f}%, "
      f"dropped: {', '.join(sorted(top_orig - top_nn)) or 'none'}")

# per-country nuclear push
top_mask_cy = labels == 3
non_top_centroid = X_m[~top_mask_cy].mean(axis=0)
sq = (X_m[top_mask_cy] - non_top_centroid) ** 2
obs = pd.DataFrame(sq, columns=[SHORT_LABELS[f] for f in FEATURES])
obs["country"] = df_model_m.loc[top_mask_cy, "country"].values
pcty = obs.groupby("country").mean()
pct = pcty.div(pcty.sum(axis=1), axis=0) * 100
nuc = pct["Nuclear"].sort_values(ascending=False)
print(f"\n[Per-country nuclear push, k=4] avg {pct['Nuclear'].mean():.1f}%:")
print("   " + ", ".join(f"{c} {v:.0f}" for c, v in nuc.items()))

print(f"\n[A1 continuity] shared countries at boundary: {len(shared)}")
print(continuity.round(2).to_string(index=False))

print("\nFigures written to", OUTDIR)
for p in sorted(OUTDIR.glob("*.png")):
    print("   ", p.name, f"({p.stat().st_size // 1024} KB)")
