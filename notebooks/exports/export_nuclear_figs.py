"""
Headless export of the nuclear "two-verdicts" diagnostic figures for the
results chapter (the section on what the three robustness diagnostics reveal
about nuclear weapons), plus a full verification dump of every number cited.

Replicates two analysis paths, exactly as in the notebooks:

  * modeling_country_years.ipynb  (identity-aware, raw levels in log space)
        - per-period KMeans tiers (cell 32, silhouette-optimal k = 2/3/4)
        - F-statistic per feature per period       (cell 48)
        - nuclear ablation: drop warheads, refit    (cell 50)
        - per-country squared-distance decomposition (cell 52)

  * modeling_year_similarity.ipynb (identity-blind, distribution shapes)
        - 20-column top-1/top-2 matrix → impute → scale → PCA → KMeans k=6
        - F-statistic per metric, aggregated to features (cell 43)
        - nuclear ablation: drop the 2 nuclear metrics, re-cluster (cell 45)
        - per-regime centroid-deviation decomposition (cell 47)

Three figures written at scale=3 to figures/nuclear/:
  01_two_verdicts_fstat.png        country-year F-share heatmap (indicators x periods)
  02_ablation_year_timeline.png    early regimes move when nuclear is removed, later ones hold
  03_contribution_post_cold_war.png who is in the top tier because of warheads

The year-view F-share is still computed and printed in the verification dump,
but no longer drawn (author, 2026-12-01): warheads are zero in every 1939-44
year, so its 94.5% nuclear share is an artefact of that block, not a finding.

Run:  cd notebooks/exports && uv run python export_nuclear_figs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.colors as pc

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import f_classif

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import (
    load_data, prepare_features,
    FEATURES, PERIODS, SHORT_LABELS, RANDOM_STATE, N_INIT,
)
from viz import apply_theme, apply_print_fonts, print_px, print_sizes

np.random.seed(RANDOM_STATE)

# kaleido v1 derives an export filename from the title; long titles overflow the
# 255-char filename limit, so neutralise that unused helper (same as the
# country-years export script).
import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

OUTDIR = Path(__file__).resolve().parent.parent.parent / "figures" / "nuclear"
OUTDIR.mkdir(parents=True, exist_ok=True)
SCALE = 3
# Explicit list (light at 0, dark at 1) so the cell-text contrast below samples
# exactly the colours the heatmap draws.
YLORRD = pc.get_colorscale("YlOrRd")

PERIOD_DISPLAY = {"WWII": "Second World War", "Cold War": "Cold War", "Post-Cold War": "Post-Cold War"}
COUNTRY_DISPLAY = {"Russian Federation": "Russia"}

# Must match REGIME_COLORS in export_year_similarity_figs.py, so a regime has
# one colour across the chapter.
REGIME_COLORS = ["#a01e1e", "#2e5fa0", "#5a8ac4", "#a8c1e0", "#2e7d32", "#7cb342"]


def save(fig, name):
    (OUTDIR / name).write_bytes(fig.to_image(format="png", scale=SCALE))


def period_title(period):
    y0, y1 = PERIODS[period]
    return f"{PERIOD_DISPLAY[period]} ({y0}-{y1})"


def _luminance(rgb):
    """WCAG relative luminance of an 'rgb(r, g, b)' string (as in the country-years script)."""
    chans = [float(v) / 255 for v in rgb[rgb.index("(") + 1:-1].split(",")]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def annotate_cells(fig, table, zmax):
    """Cell values as annotations, white or dark (#222), whichever contrasts more with the fill."""
    for name, row in table.iterrows():
        for col, v in row.items():
            lum = _luminance(pc.sample_colorscale(YLORRD, [min(v / zmax, 1.0)])[0])
            white = 1.05 / (lum + 0.05) > (lum + 0.05) / (0.0159 + 0.05)
            fig.add_annotation(x=col, y=name, text=f"{v:.0f}", showarrow=False,
                               font=dict(color="white" if white else "#222"))


def percent_colorbar(text_px, zmax, title):
    """Short title and three ticks, as the §5.3 heatmaps."""
    step = 20 if zmax < 60 else 30
    ticks = list(range(0, int(zmax) + 1, step))
    return dict(title=dict(text=title, font=dict(size=text_px)), thickness=14, len=0.85,
                tickmode="array", tickvals=ticks, ticktext=[str(t) for t in ticks],
                tickfont=dict(size=text_px))


# ======================================================================
# PART A — COUNTRY-YEAR VIEW  (identity-aware, raw levels)
# ======================================================================
df = load_data()
df_model, X_scaled, scaler = prepare_features(df)

pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca_2d.fit_transform(X_scaled)
df_model = df_model.copy()
df_model["PC1"] = X_pca[:, 0]

K_RANGE = list(range(2, 9))
period_models = {}
for period in PERIODS:
    mask = (df_model["period"] == period).values
    X_period = X_scaled[mask]
    sils = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        sils.append(silhouette_score(X_period, km.fit_predict(X_period)))
    best_k = K_RANGE[int(np.argmax(sils))]
    km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = km.fit_predict(X_period)
    df_model.loc[mask, "cluster"] = labels
    # rank clusters by mean PC1 → cluster k-1 = top tier
    means = df_model.loc[mask].groupby("cluster")["PC1"].mean().sort_values()
    rank_map = {old: new for new, old in enumerate(means.index.astype(int))}
    df_model.loc[mask, "cluster"] = df_model.loc[mask, "cluster"].map(rank_map)
    period_models[period] = {"k": best_k}
df_model["cluster"] = df_model["cluster"].astype("Int64")

# ---- F-statistic per feature per period (cell 48) ----
fstat_rows = []
for period in PERIODS:
    mask = (df_model["period"] == period).values
    F, _ = f_classif(X_scaled[mask], df_model.loc[mask, "cluster"].astype(int).values)
    for feat, f_val in zip(FEATURES, F):
        fstat_rows.append({"period": period, "feature": SHORT_LABELS[feat], "F": f_val})
cy_fstat = (pd.DataFrame(fstat_rows)
            .pivot(index="feature", columns="period", values="F")[list(PERIODS.keys())])
cy_fstat_pct = cy_fstat.div(cy_fstat.sum(axis=0), axis=1) * 100

# ---- nuclear ablation (cell 50) ----
FEATURES_NO_NUC = [f for f in FEATURES if f != "number of nuclear warheads"]
df_nn = df.dropna(subset=FEATURES_NO_NUC).copy()
X_nn = StandardScaler().fit_transform(np.log1p(df_nn[FEATURES_NO_NUC].values))
pca_nn = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_nn)
ablation_rows = []
for period in PERIODS:
    k = period_models[period]["k"]
    mask_nn = (df_nn["period"] == period).values
    X_p = X_nn[mask_nn]
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(X_p)
    pc1 = pca_nn.transform(X_p)[:, 0]
    rank = pd.Series(pc1).groupby(km.labels_).mean().sort_values().index.astype(int)
    rank_map = {old: new for new, old in enumerate(rank)}
    relabeled = np.array([rank_map[l] for l in km.labels_])
    nn_top = set(df_nn.loc[mask_nn].loc[relabeled == k - 1, "country"].unique())

    mask = (df_model["period"] == period).values
    orig_top = set(df_model.loc[mask].loc[
        df_model.loc[mask, "cluster"] == k - 1, "country"].unique())
    inter, union = orig_top & nn_top, orig_top | nn_top
    ablation_rows.append({
        "period": period, "k": k,
        "orig_n": len(orig_top), "nn_n": len(nn_top),
        "jaccard": 100 * len(inter) / len(union),
        "kept": f"{len(inter)}/{len(orig_top)}",
        "dropped": ", ".join(sorted(orig_top - nn_top)) or "—",
    })
cy_ablation = pd.DataFrame(ablation_rows).set_index("period")

# ---- per-country contribution (cell 52) ----
contrib_panels = {}
for period in PERIODS:
    mask = (df_model["period"] == period).values
    X_p = X_scaled[mask]
    labels = df_model.loc[mask, "cluster"].astype(int).values
    top = period_models[period]["k"] - 1
    top_mask = labels == top
    non_top_centroid = X_p[~top_mask].mean(axis=0)
    sq_dev = (X_p[top_mask] - non_top_centroid) ** 2
    feat_cols = [SHORT_LABELS[f] for f in FEATURES]
    obs = pd.DataFrame(sq_dev, columns=feat_cols)
    obs["country"] = df_model.loc[mask].loc[top_mask, "country"].values
    per_country = obs.groupby("country").mean()
    per_country_pct = per_country.div(per_country.sum(axis=1), axis=0) * 100
    order = per_country.sum(axis=1).sort_values(ascending=False).index
    contrib_panels[period] = per_country_pct.loc[order]


# ======================================================================
# PART B — YEAR-SIMILARITY VIEW  (identity-blind, distribution shapes)
# ======================================================================
def compute_shares(values):
    v = values[np.isfinite(values)]
    v = v[v >= 0]
    total = v.sum()
    return v / total if total > 0 and len(v) else np.array([])


def top_n_share(shares, n):
    return float(np.sort(shares)[::-1][:n].sum()) if len(shares) else np.nan


dfy = load_data()
dfy = dfy[dfy["year"] != 1946].copy()
rows = []
for year, grp in dfy.groupby("year"):
    row = {"year": int(year)}
    for f in FEATURES:
        shares = compute_shares(grp[f].values)
        row[f"{f}__top1"] = top_n_share(shares, 1)
        row[f"{f}__top2"] = top_n_share(shares, 2)
    rows.append(row)
year_df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

METRIC_COLS = [f"{f}__{m}" for f in FEATURES for m in ("top1", "top2")]
years = year_df["year"].values
# 1939-44: no warheads anywhere, so nuclear concentration is 0 (not the column median).
nuclear_cols = [c for c in METRIC_COLS if c.startswith("number of nuclear warheads")]
year_df[nuclear_cols] = year_df[nuclear_cols].fillna(0.0)
X_imputed = SimpleImputer(strategy="median").fit_transform(year_df[METRIC_COLS].values)
X_scaled_y = StandardScaler().fit_transform(X_imputed)
pca_y = PCA(random_state=RANDOM_STATE).fit(X_scaled_y)
X_pca_y = pca_y.transform(X_scaled_y)
cum_var = np.cumsum(pca_y.explained_variance_ratio_)
k_for_90 = int((cum_var < 0.9).sum() + 1)
X_cluster = X_pca_y[:, :k_for_90]

ks = list(range(2, 9))
sils_y = [silhouette_score(X_cluster, KMeans(n_clusters=k, random_state=RANDOM_STATE,
          n_init=N_INIT).fit_predict(X_cluster)) for k in ks]
# k = 6 is chosen on the flat silhouette plateau (k = 6 to 8 within 0.01), as in the notebook.
best_k = 6

km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=N_INIT)
raw_labels = km.fit_predict(X_cluster)
order = np.argsort([years[raw_labels == c].mean() for c in range(best_k)])
rank_map = {old: new for new, old in enumerate(order)}
labels_y = np.array([rank_map[c] for c in raw_labels])

# ---- F-statistic per metric → aggregate to feature (cell 43) ----
F, _ = f_classif(X_scaled_y, labels_y)
fstat = pd.DataFrame({"metric": METRIC_COLS, "F": F})
fstat["feature"] = fstat["metric"].str.split("__").str[0].map(SHORT_LABELS)
fstat["F_pct"] = fstat["F"] / fstat["F"].sum() * 100
ys_fstat = fstat.groupby("feature")["F_pct"].sum()

# ---- nuclear ablation (cell 45) ----
no_nuc_cols = [c for c in METRIC_COLS if not c.startswith("number of nuclear")]
X_nn_y = SimpleImputer(strategy="median").fit_transform(year_df[no_nuc_cols].values)
X_nn_scaled = StandardScaler().fit_transform(X_nn_y)
pca_nn_y = PCA(random_state=RANDOM_STATE).fit(X_nn_scaled)
k90_nn = int((np.cumsum(pca_nn_y.explained_variance_ratio_) < 0.9).sum() + 1)
X_nn_clu = pca_nn_y.transform(X_nn_scaled)[:, :k90_nn]
raw_nn = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=N_INIT).fit_predict(X_nn_clu)
order_nn = np.argsort([years[raw_nn == c].mean() for c in range(best_k)])
rank_nn = {old: new for new, old in enumerate(order_nn)}
labels_nn = np.array([rank_nn[c] for c in raw_nn])
n_changed = int((labels_y != labels_nn).sum())


def boundaries(lab, yrs):
    pairs = sorted(zip(yrs, lab))
    bs, prev = [], pairs[0][1]
    for y, c in pairs[1:]:
        if c != prev:
            bs.append(int(y)); prev = c
    return bs


b_orig, b_nn = boundaries(labels_y, years), boundaries(labels_nn, years)

# ---- per-regime decomposition (cell 47), nuclear share per regime ----
centroids = np.array([X_scaled_y[labels_y == c].mean(axis=0) for c in range(best_k)])
nuc_per_regime = {}
for c in range(best_k):
    others = np.delete(centroids, c, axis=0).mean(axis=0)
    diff_sq = (centroids[c] - others) ** 2
    pct = diff_sq / diff_sq.sum() * 100
    nuc_idx = [i for i, m in enumerate(METRIC_COLS) if m.startswith("number of nuclear")]
    nuc_per_regime[c] = float(pct[nuc_idx].sum())


# ======================================================================
# FIGURE 1 — country-year F-share per indicator and period
# ======================================================================
# Country-year view only (author, 2026-12-01): the year-view panel is dropped,
# its nuclear share being an artefact of the all-zero 1939-44 warhead block.
# Rows ordered by their average share across the three periods, largest first.
feat_order = cy_fstat_pct.mean(axis=1).sort_values(ascending=False).index.tolist()
fstat_tbl = cy_fstat_pct.loc[feat_order]
# Period labels on two lines: on one line they are wider than a column at print size.
fstat_tbl.columns = [period_title(p).replace(" (", "<br>(") for p in fstat_tbl.columns]
ZMAX = float(fstat_tbl.values.max())  # = Cold-War nuclear, ~41

FSTAT_WIDTH = 900
text_px, title_px = print_sizes(FSTAT_WIDTH)
fig = go.Figure(go.Heatmap(
    z=fstat_tbl.values, x=list(fstat_tbl.columns), y=list(fstat_tbl.index),
    colorscale=YLORRD, zmin=0, zmax=ZMAX, xgap=2, ygap=2,
    colorbar=percent_colorbar(text_px, ZMAX, "% of F"),
    hovertemplate="<b>%{y}</b><br>%{x}<br>%{z:.1f}% of F<extra></extra>",
))
annotate_cells(fig, fstat_tbl, ZMAX)
# No subtitle: the caption says what the F-share is and how rows are ordered.
apply_theme(fig, title="From 1945 On, Nuclear Weapons Draw the Top-Tier Line",
            height=570, width=FSTAT_WIDTH, legend=False, margin_t=100)
fig.update_xaxes(side="top", showgrid=False, ticks="", showline=False, zeroline=False)
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False, autorange="reversed")
fig.update_layout(margin=dict(l=130, r=30, b=20))
apply_print_fonts(fig, text_px, title_px)
save(fig, "01_two_verdicts_fstat.png")

# ======================================================================
# FIGURE 2 — year-similarity ablation timeline (early regimes move, later ones hold)
# ======================================================================
# Regimes are ranked by mean year in both partitions, so rank c takes the
# colour of the same-rank regime in year_similarity 01.
ABL_WIDTH, ABL_MARKER = 1100, 16
# Boundary labels and ticks as in year_similarity 01/03 (author, 2026-11-29).
BOUNDARY_LABEL_PT = 6.5
BOUNDARY_TICK_PX = 10


def label_boundaries(fig, lab, y, above):
    """Mark each boundary year with a short tick at the strip edge and a small label.

    The tick sits at the left edge of the first square of the new regime
    (x = year - 0.5). Breaks in consecutive years (the 1974-1976 flips without
    nuclear) keep one tick each but share one label, which would otherwise
    overprint. Call after apply_print_fonts, which would otherwise reset these
    labels to the tick-text size.
    """
    sign = 1 if above else -1
    label_px = print_px(ABL_WIDTH, BOUNDARY_LABEL_PT)
    edge = sign * ABL_MARKER / 2
    groups = []
    for b in boundaries(lab, years):
        if groups and b == groups[-1][-1] + 1:
            groups[-1].append(b)
        else:
            groups.append([b])
    for g in groups:
        for b in g:
            fig.add_shape(type="line", xref="x", yref="y", x0=b - 0.5, x1=b - 0.5,
                          ysizemode="pixel", yanchor=y, y0=edge, y1=edge + sign * BOUNDARY_TICK_PX,
                          # simple_white draws shapes at opacity 0.3; the ticks need full ink.
                          opacity=1, line=dict(color="#333", width=1))
        text = str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}"
        fig.add_annotation(
            x=(g[0] + g[-1]) / 2 - 0.5, y=y, showarrow=False, text=text,
            yshift=edge + sign * (BOUNDARY_TICK_PX + 0.7 * label_px),
            font=dict(size=label_px, color="#333"),
        )


text_px, title_px = print_sizes(ABL_WIDTH)
fig = go.Figure()
for c in range(best_k):
    for lab, ypos in ((labels_y, 1), (labels_nn, 0)):
        m = lab == c
        fig.add_trace(go.Scatter(
            x=years[m], y=[ypos] * int(m.sum()), mode="markers",
            marker=dict(symbol="square", size=ABL_MARKER, color=REGIME_COLORS[c],
                        line=dict(color="white", width=0.6)),
            showlegend=False,
            hovertemplate="<b>%{x}</b><extra></extra>",
        ))
# No subtitle: the caption gives the 16 of 75 years and which breaks move.
apply_theme(fig, title="Removing Nuclear Moves the Early Breaks, Not the Late Ones",
            height=300, width=ABL_WIDTH, legend=False, margin_t=70)
fig.update_layout(
    yaxis=dict(tickmode="array", tickvals=[0, 1],
               ticktext=["Without nuclear", "All 20 indicators"],
               range=[-0.8, 1.8], showgrid=False, zeroline=False, showline=False, ticks=""),
    xaxis=dict(title="Year", showgrid=False, zeroline=False,
               range=[int(years.min()) - 1, int(years.max()) + 1]),
    margin=dict(l=150, r=30, b=60),
)
apply_print_fonts(fig, text_px, title_px)
# Full-data breaks above the upper strip, no-nuclear breaks below the lower one.
label_boundaries(fig, labels_y, 1, True)
label_boundaries(fig, labels_nn, 0, False)
save(fig, "02_ablation_year_timeline.png")

# ======================================================================
# FIGURE 3 — per-country contribution, Post-Cold War (who is here for warheads)
# ======================================================================
pcw = contrib_panels["Post-Cold War"]
# order columns by mean contribution (largest driver first), nuclear will lead
col_order = pcw.mean(axis=0).sort_values(ascending=False).index
pcw = pcw[col_order].rename(index=COUNTRY_DISPLAY)
PCW_ZMAX = float(pcw.values.max())  # = Russia nuclear, ~69

CONTRIB_WIDTH = 1100
text_px, title_px = print_sizes(CONTRIB_WIDTH)
fig = go.Figure(go.Heatmap(
    z=pcw.values, x=list(pcw.columns), y=list(pcw.index),
    colorscale=YLORRD, zmin=0, zmax=PCW_ZMAX,
    colorbar=percent_colorbar(text_px, PCW_ZMAX, "% of<br>distance"),
    xgap=2, ygap=2,
    hovertemplate="<b>%{y}</b><br>%{x}<br>%{z:.1f}%<extra></extra>",
))
annotate_cells(fig, pcw, PCW_ZMAX)
# No subtitle: the caption says what a cell is and that rows sum to 100%.
apply_theme(fig, title="Warheads Hold Most States in the Post-Cold-War Top Tier",
            height=520, width=CONTRIB_WIDTH, legend=False, margin_t=80)
fig.update_xaxes(side="bottom", tickangle=-45, showgrid=False, ticks="", showline=False, zeroline=False)
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False, autorange="reversed")
fig.update_layout(margin=dict(l=150, r=30, b=130))
apply_print_fonts(fig, text_px, title_px)
save(fig, "03_contribution_post_cold_war.png")


# ======================================================================
# VERIFICATION DUMP
# ======================================================================
print("\n" + "=" * 70)
print("VERIFICATION — every number the section cites")
print("=" * 70)

print("\n[A1] Country-year F-statistic (% of period total):")
print(cy_fstat_pct.loc[feat_order].round(1).to_string())

print("\n[A2] Country-year nuclear ablation:")
print(cy_ablation[["k", "orig_n", "nn_n", "jaccard", "kept", "dropped"]].round(0).to_string())

print("\n[A3] Country-year per-country nuclear contribution (% of push):")
for period in PERIODS:
    nuc = contrib_panels[period]["Nuclear"]
    print(f"  {period}: mean {nuc.mean():.1f}%")
    if period != "WWII":
        for ctry, v in nuc.sort_values(ascending=False).items():
            print(f"      {ctry:<28} {v:5.1f}%")

print("\n[B1] Year-similarity: best_k =", best_k, "| k_for_90 =", k_for_90)
print("[B2] Year-similarity feature F-share (%):")
print(ys_fstat.sort_values(ascending=False).round(1).to_string())

print("\n[B3] Year-similarity nuclear ablation:")
print(f"  years changed: {n_changed}/{len(years)} ({100*n_changed/len(years):.1f}%)")
print(f"  boundaries with nuclear:    {b_orig}")
print(f"  boundaries without nuclear: {b_nn}")

print("\n[B4] Year-similarity nuclear share per regime (%):")
for c in range(best_k):
    yr = f"{years[labels_y==c].min()}-{years[labels_y==c].max()}"
    print(f"  R{c} ({yr}): {nuc_per_regime[c]:.1f}%")
print(f"  mean across regimes: {np.mean(list(nuc_per_regime.values())):.1f}%")

print("\nFigures written to", OUTDIR)
for p in sorted(OUTDIR.glob("*.png")):
    print("  ", p.name, f"({p.stat().st_size//1024} KB)")
