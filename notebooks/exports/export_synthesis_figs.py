"""
Headless export of the synthesis figure for results section 5.7, plus a
verification dump of the Period x Dimension polarity-label table.

Replicates modeling_power_shares.ipynb exactly:
  * per-(year, feature) share metrics: top1, top2, gap, hhi, n_eff_top5 (cell 2)
  * the editorial labelling rule top1/gap -> {unipolar, bipolar, leader-led,
    multipolar} (cell 6)
  * the period-level synthesis: modal leader/runner-up, mean top1/gap/n_eff_top5,
    modal label (cell 7), pivoted to Period x Dimension (cell 8)

One figure written at scale=3 to figures/synthesis/:
  * 01_polarity_matrix.png  -- the Period x Dimension label heatmap (the headline)

Run:  cd notebooks/exports && uv run python export_synthesis_figs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import FEATURES, PERIODS, SHORT_LABELS, load_data, RANDOM_STATE
from viz import apply_theme

np.random.seed(RANDOM_STATE)

import kaleido._fig_tools as _kft  # noqa: E402
_kft._next_filename = lambda directory, prefix, ext: f"_kaleido_tmp.{ext}"

OUTDIR = Path(__file__).resolve().parent.parent.parent / "figures" / "synthesis"
OUTDIR.mkdir(parents=True, exist_ok=True)
SCALE = 3


def save(fig, name):
    (OUTDIR / name).write_bytes(fig.to_image(format="png", scale=SCALE))


# ----------------------------------------------------------------------
# Share metrics + labelling rule (cells 2 / 6)
# ----------------------------------------------------------------------
df = load_data()
SHARE_FEATURES = [f for f in FEATURES if f != "gdppc"]


def per_year_metrics(df, feature):
    rows = []
    for year, group in df.groupby("year"):
        sub = group[["code", feature]].dropna()
        sub = sub[sub[feature] > 0]
        total = sub[feature].sum()
        if total <= 0 or sub.empty:
            continue
        sub = sub.assign(share=sub[feature] / total).sort_values("share", ascending=False)
        shares = sub["share"].to_numpy()
        s1 = shares[0]
        s2 = shares[1] if shares.size > 1 else 0.0
        top5 = shares[:5]
        top5_norm = top5 / top5.sum() if top5.sum() > 0 else top5
        hhi5 = float((top5_norm ** 2).sum())
        rows.append({
            "year": int(year), "feature": feature,
            "top1": s1, "top2": s1 + s2, "gap": s1 - s2,
            "n_eff_top5": 1.0 / hhi5 if hhi5 > 0 else float("nan"),
            "top1_code": sub["code"].iloc[0],
            "top2_code": sub["code"].iloc[1] if len(sub) > 1 else None,
        })
    return pd.DataFrame(rows)


metrics = pd.concat([per_year_metrics(df, f) for f in SHARE_FEATURES], ignore_index=True)
metrics["period"] = metrics["year"].map(
    lambda y: next((name for name, (s, e) in PERIODS.items() if s <= y <= e), None))
metrics["feature_short"] = metrics["feature"].map(SHORT_LABELS)


def label_row(top1, gap):
    if pd.isna(top1) or pd.isna(gap):
        return None
    if top1 >= 0.50:
        return "unipolar"
    if top1 >= 0.30 and gap <= 0.10:
        return "bipolar"
    if top1 >= 0.25 and gap > 0.10:
        return "leader-led"
    return "multipolar"


metrics["label"] = [label_row(t, g) for t, g in zip(metrics["top1"], metrics["gap"])]


# ----------------------------------------------------------------------
# Period-level synthesis (cell 7) + pivots (cell 8)
# ----------------------------------------------------------------------
def mode_or_none(s):
    s = s.dropna()
    return None if s.empty else s.value_counts().idxmax()


def runner_up_given_leader(group):
    leader = mode_or_none(group["top1_code"])
    if leader is None:
        return None
    return mode_or_none(group.loc[group["top1_code"] == leader, "top2_code"])


rows = []
for (period, feature), grp in metrics.dropna(subset=["period"]).groupby(
        ["period", "feature"], observed=True):
    rows.append({
        "period": period, "feature": SHORT_LABELS[feature],
        "leader": mode_or_none(grp["top1_code"]),
        "runner_up": runner_up_given_leader(grp),
        "top1_share": grp["top1"].mean(),
        "gap": grp["gap"].mean(),
        "n_eff_top5": grp["n_eff_top5"].mean(),
        "label": mode_or_none(pd.Series(grp["label"])),
    })

synth = pd.DataFrame(rows)
synth["period"] = pd.Categorical(synth["period"], categories=list(PERIODS.keys()), ordered=True)
synth = synth.sort_values(["period", "feature"]).reset_index(drop=True)

PERIOD_COLS = list(PERIODS.keys())
pivot_label = synth.pivot(index="feature", columns="period", values="label")[PERIOD_COLS]
pivot_top1 = synth.pivot(index="feature", columns="period", values="top1_share")[PERIOD_COLS]
pivot_leader = synth.pivot(index="feature", columns="period", values="leader")[PERIOD_COLS]
pivot_neff = synth.pivot(index="feature", columns="period", values="n_eff_top5")[PERIOD_COLS]


# ======================================================================
# FIGURE — Period x Dimension polarity-label matrix
# ======================================================================
# Rows ordered strategic -> industrial/economic -> demographic so the
# dimension-dependence reads top-to-bottom.
ROW_ORDER = ["Nuclear", "Mil. expend.", "Steel", "Energy",
             "Imports", "Exports", "Mil. personnel", "Population", "Urban pop."]
ROW_ORDER = [r for r in ROW_ORDER if r in pivot_label.index]

# cool (diffuse) -> hot (concentrated). leader-led and bipolar are both
# "moderately concentrated" but qualitatively distinct, so each gets its own hue.
LABEL_LEVEL = {"multipolar": 0, "leader-led": 1, "bipolar": 2, "unipolar": 3}
LABEL_COLOR = {
    "multipolar": "#4a8fb8",   # blue
    "leader-led": "#e0902b",   # amber
    "bipolar":    "#d6604d",   # orange-red
    "unipolar":   "#b2182b",   # deep red
}

# leader country code -> display name for the cell labels
LEADER_NAME = {"USA": "US", "USSR": "USSR", "RUS": "Russia", "CHN": "China",
               "GMY": "Germany", "JPN": "Japan", "UKG": "UK", "IND": "India"}

z, cell_text, hover = [], [], []
for feat in ROW_ORDER:
    zrow, trow, hrow = [], [], []
    for per in PERIOD_COLS:
        lab = pivot_label.loc[feat, per]
        leader = pivot_leader.loc[feat, per]
        top1 = pivot_top1.loc[feat, per]
        if lab is None or (isinstance(lab, float) and pd.isna(lab)):
            zrow.append(np.nan); trow.append(""); hrow.append("")
            continue
        zrow.append(LABEL_LEVEL[lab])
        nm = LEADER_NAME.get(leader, leader)
        share = f"{top1*100:.0f}%" if pd.notna(top1) else ""
        trow.append(f"<b>{lab}</b><br>{nm}")
        hrow.append(f"{feat} — {per}<br>{lab}<br>leader {nm} ({share} mean share)")
    z.append(zrow); cell_text.append(trow); hover.append(hrow)

# build a discrete colourscale over the 4 levels 0..3
levels = ["multipolar", "leader-led", "bipolar", "unipolar"]
colorscale = []
for i, lab in enumerate(levels):
    lo, hi = i / len(levels), (i + 1) / len(levels)
    colorscale.append([lo, LABEL_COLOR[lab]])
    colorscale.append([hi, LABEL_COLOR[lab]])

fig = go.Figure(go.Heatmap(
    z=z, x=PERIOD_COLS, y=ROW_ORDER,
    text=cell_text, texttemplate="%{text}", textfont=dict(size=12, color="white"),
    customdata=hover, hovertemplate="%{customdata}<extra></extra>",
    colorscale=colorscale, zmin=-0.5, zmax=3.5, showscale=False,
    xgap=3, ygap=3,
))
apply_theme(
    fig,
    title="No single label fits a period: polarity is dimension-dependent",
    subtitle=("Polarity verdict for each capability dimension in each era, from leader's "
              "world share and the gap to the runner-up.<br>Strategic dimensions concentrate; "
              "industrial, economic and demographic dimensions stay multipolar throughout."),
    height=560, width=900, legend=False, margin_t=130,
)
fig.update_xaxes(side="top", showgrid=False, ticks="", showline=False, zeroline=False,
                 tickfont=dict(size=13))
fig.update_yaxes(showgrid=False, ticks="", showline=False, zeroline=False,
                 autorange="reversed", tickfont=dict(size=12))
# manual legend swatches under the matrix, ordered concentrated -> diffuse
for i, lab in enumerate(["unipolar", "bipolar", "leader-led", "multipolar"]):
    fig.add_annotation(
        xref="paper", yref="paper", x=0.02 + i * 0.21, y=-0.10,
        text=f"<span style='color:{LABEL_COLOR[lab]}'>■</span> {lab}",
        showarrow=False, font=dict(size=12, color="#333"), xanchor="left")
fig.update_layout(margin=dict(b=70))
save(fig, "01_polarity_matrix.png")


# ======================================================================
# VERIFICATION DUMP
# ======================================================================
print("\n" + "=" * 70)
print("VERIFICATION - synthesis section (5.7), Period x Dimension table")
print("=" * 70)
print("\n[Polarity label]")
print(pivot_label.reindex(ROW_ORDER).to_string())
print("\n[Leader]")
print(pivot_leader.reindex(ROW_ORDER).to_string())
print("\n[Leader mean top-1 share]")
print((pivot_top1.reindex(ROW_ORDER) * 100).round(1).to_string())
print("\n[N_eff top-5]")
print(pivot_neff.reindex(ROW_ORDER).round(2).to_string())
print("\n[Runner-up | leader]")
print(synth.pivot(index="feature", columns="period", values="runner_up")[PERIOD_COLS]
      .reindex(ROW_ORDER).to_string())

print("\nFigures written to", OUTDIR)
for p in sorted(OUTDIR.glob("*.png")):
    print("   ", p.name, f"({p.stat().st_size // 1024} KB)")
