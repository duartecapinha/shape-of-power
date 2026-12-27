"""
Shared helpers for the robustness notebooks.

Why this exists:
    Every robustness experiment changes exactly one pipeline choice and asks
    whether findings F1–F4 survive. Keeping the parameterised pipeline and the
    scorers in one module guarantees that `Variant()` (all defaults) is the
    reference pipeline, so any difference a notebook reports comes from the
    one parameter it changed.

Usage:
    import robustness as rb
    df = rb.load_panel(v)
    df_model, X, fitted = rb.prepare_country_year(df, v)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

# pipeline.py lives one folder up. Appended, not inserted: with notebooks/ first on
# the path, `import robustness` could resolve to this folder instead of this module.
sys.path.append(str(Path(__file__).resolve().parent.parent))
import pipeline  # noqa: E402
from pipeline import FEATURES, N_INIT, PERIODS, RANDOM_STATE, load_data  # noqa: E402

RESULTS_DIR = pipeline._PROJECT_ROOT / "results" / "robustness"

NUCLEAR = "number of nuclear warheads"
STEEL = "iron and steel production (thousands of tons)"
GDPPC, IMPORTS, EXPORTS = "gdppc", "imports", "exports"
US, USSR = "USA", "RUS"

REF_K_COUNTRY_YEAR = {"WWII": 2, "Cold War": 3, "Post-Cold War": 4}
# Fixed, not selected: the silhouette maximum is k = 2, a size split with no nuclear tier.
# modeling_country_similarity.ipynb sets k = 4 and records why.
REF_K_COUNTRY_PERIOD = 4
# Fixed, not selected: k = 2 and 3 tie at the silhouette maximum, too coarse to date regimes;
# among the finer solutions k = 6 and 8 tie, and modeling_year_similarity.ipynb sets k = 6.
REF_K_YEAR = 6
F1_PERIODS = ("Cold War", "Post-Cold War")
MIN_YEARS = {"WWII": 3, "Cold War": 10, "Post-Cold War": 7}

JACCARD_PASS = 0.8
F1_MIN_SHARE = 0.5
F2_RATIO_PASS = 0.5
F4_WINDOW = (2004, 2008)

DIMENSION_OF = {
    "military expenditure (constant us$)": "Military",
    NUCLEAR: "Military",
    "military personnel": "Military",
    GDPPC: "Economic",
    IMPORTS: "Economic",
    EXPORTS: "Economic",
    STEEL: "Industrial-energetic",
    "primary energy consumption (thousands of coal-ton equivalents)": "Industrial-energetic",
    "total population (thousands)": "Demographic",
    "urban population (cities greater than 100,000)": "Demographic",
    # Engineered columns inherit the dimension of what they replace.
    "gdp_total": "Economic",
    "trade_total": "Economic",
    "nuclear_flag": "Military",
}

# Only these two are mostly zeros, so only they are sensitive to the log offset (experiment 01).
OFFSET_FEATURES = (NUCLEAR, STEEL)


@dataclass(frozen=True)
class Variant:
    """One pipeline configuration. Defaults reproduce the thesis reference."""
    name: str = "reference"
    transform: str = "log1p"       # "none" | "log1p" | "asinh" | "log_offset"
    offset: float = 1.0            # c in log(x + c) for OFFSET_FEATURES
    scaler: str = "standard"       # "none" | "standard" | "robust_ex_nuclear"
    nuclear: str = "count"         # "count" | "two_part"
    gdp: str = "per_capita"        # "per_capita" | "total"
    trade: str = "separate"        # "separate" | "total"
    weighting: str = "none"        # "none" | "per_dimension"
    centering: str = "pooled"      # "pooled" | "per_year" | "log_world_share"
    interp_cap: int | None = None  # None = no cap (reference); 0 = complete cases
    interp_method: str = "linear"  # "linear" (positional, reference) | "index" (by year)
    country_filter: str = "reference"  # "reference" | "strict" | "loose"
    # Country-period view only: minimum complete years per (country, period) row,
    # as (WWII, Cold War, Post-Cold War). None = the reference MIN_YEARS.
    min_years: tuple[int, int, int] | None = None


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# --- Features and transforms ------------------------------------------------

def feature_columns(v: Variant) -> list[str]:
    cols = list(FEATURES)
    if v.gdp == "total":
        cols[cols.index(GDPPC)] = "gdp_total"
    if v.trade == "total":
        cols.remove(EXPORTS)
        cols[cols.index(IMPORTS)] = "trade_total"
    if v.nuclear == "two_part":
        cols.insert(cols.index(NUCLEAR), "nuclear_flag")
    return cols


def raw_features(df: pd.DataFrame, v: Variant) -> pd.DataFrame:
    """Build the untransformed feature frame for a variant (same index as df)."""
    out = df[FEATURES].copy()
    if v.gdp == "total":
        # pop and gdppc both come from Maddison, so their product is a consistent GDP.
        out["gdp_total"] = df[GDPPC] * df["pop"]
    if v.trade == "total":
        out["trade_total"] = df[IMPORTS] + df[EXPORTS]
    if v.nuclear == "two_part":
        # Built per country-year so a period mean reads as "share of years nuclear".
        out["nuclear_flag"] = (df[NUCLEAR] > 0).astype(float).where(df[NUCLEAR].notna())
    return out[feature_columns(v)]


def _transform(raw: pd.DataFrame, v: Variant) -> pd.DataFrame:
    out = raw.astype(float).copy()
    value_cols = [c for c in raw.columns if c != "nuclear_flag"]
    if v.transform == "log1p":
        out[value_cols] = np.log1p(out[value_cols])
    elif v.transform == "asinh":
        out[value_cols] = np.arcsinh(out[value_cols])
    elif v.transform == "log_offset":
        for c in value_cols:
            out[c] = np.log(raw[c] + v.offset) if c in OFFSET_FEATURES else np.log1p(raw[c])
    elif v.transform != "none":
        raise ValueError(f"unknown transform {v.transform!r}")
    if v.nuclear == "two_part":
        # Log of the count among holders; non-holders sit at 0 and are told apart by the flag.
        out[NUCLEAR] = np.log(np.maximum(raw[NUCLEAR].astype(float), 1.0))
    return out


def _center_rows(T: pd.DataFrame, years: pd.Series, v: Variant, raw: pd.DataFrame) -> pd.DataFrame:
    year_key = np.asarray(years)
    if v.centering == "per_year":
        # Subtract only the year mean; scaling stays pooled so 1945–48 cannot blow up.
        return T - T.groupby(year_key).transform("mean")
    if v.centering == "log_world_share":
        totals = raw.groupby(year_key).transform("sum")
        # A zero world total (nuclear in 1939-44) means nobody holds any: every share is 0, not 0/0.
        shares = (raw / totals).where(totals > 0, 0.0).where(raw.notna())
        out = shares.copy()
        for c in raw.columns:
            if c == "nuclear_flag":
                out[c] = raw[c]
                continue
            positive = shares[c][shares[c] > 0]
            # Half the smallest positive share: a zero sits just below the smallest holder.
            floor = positive.min() / 2 if len(positive) else 1e-12
            out[c] = np.log(shares[c] + floor)
        return out
    return T


@dataclass
class Fitted:
    """Everything needed to push new rows (e.g. country means) through a fitted variant."""
    variant: Variant
    columns: list[str]
    scaler: object | None = None
    nuclear_scaler: StandardScaler | None = None
    weights: np.ndarray = field(default_factory=lambda: np.ones(0))

    def apply(self, raw: pd.DataFrame) -> np.ndarray:
        if self.variant.centering != "pooled":
            raise ValueError("centering variants have no row-free transform; aggregate transformed rows instead")
        return self._scale(_transform(raw[self.columns], self.variant))

    def _scale(self, T: pd.DataFrame) -> np.ndarray:
        X = T[self.columns].to_numpy(dtype=float)
        if self.variant.scaler == "standard":
            X = self.scaler.transform(X)
        elif self.variant.scaler == "robust_ex_nuclear":
            j = self.columns.index(NUCLEAR)
            others = [i for i in range(X.shape[1]) if i != j]
            X = X.copy()
            X[:, others] = self.scaler.transform(X[:, others])
            X[:, [j]] = self.nuclear_scaler.transform(X[:, [j]])
        return X * self.weights


def _dimension_weights(columns: list[str], v: Variant) -> np.ndarray:
    if v.weighting == "none":
        return np.ones(len(columns))
    counts = pd.Series([DIMENSION_OF[c] for c in columns]).value_counts()
    # Squared distances add per feature, so 1/sqrt(count) equalises each dimension's total.
    return np.array([1 / np.sqrt(counts[DIMENSION_OF[c]]) for c in columns])


def fit_transform(raw: pd.DataFrame, v: Variant, years: pd.Series | None = None) -> tuple[np.ndarray, Fitted]:
    columns = list(raw.columns)
    T = _transform(raw, v)
    if v.centering != "pooled":
        T = _center_rows(T, years, v, raw)
    fitted = Fitted(variant=v, columns=columns, weights=_dimension_weights(columns, v))
    X = T.to_numpy(dtype=float)
    if v.scaler == "standard":
        fitted.scaler = StandardScaler().fit(X)
    elif v.scaler == "robust_ex_nuclear":
        # Nuclear's IQR is 0 (>75% zeros), so RobustScaler would leave it in raw log units.
        j = columns.index(NUCLEAR)
        others = [i for i in range(X.shape[1]) if i != j]
        fitted.scaler = RobustScaler().fit(X[:, others])
        fitted.nuclear_scaler = StandardScaler().fit(X[:, [j]])
    elif v.scaler != "none":
        raise ValueError(f"unknown scaler {v.scaler!r}")
    return fitted._scale(T), fitted


def prepare_country_year(df: pd.DataFrame, v: Variant) -> tuple[pd.DataFrame, np.ndarray, Fitted]:
    """Variant-aware counterpart of pipeline.prepare_features (complete rows only)."""
    raw = raw_features(df, v)
    complete = raw.notna().all(axis=1)
    df_model = df.loc[complete].copy()
    X, fitted = fit_transform(raw.loc[complete], v, years=df_model["year"])
    return df_model, X, fitted


def fit_pc1(X: np.ndarray) -> PCA:
    """PCA(2) with PC1 oriented so that bigger countries score higher."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    if pca.components_[0].sum() < 0:
        pca.components_[0] *= -1
    return pca


def pc1_scores(pca: PCA, X: np.ndarray) -> np.ndarray:
    return pca.transform(X)[:, 0]


# --- Country-year view: clustering, F1, F2 -----------------------------------

def rank_by_pc1(labels: np.ndarray, pc1: np.ndarray) -> np.ndarray:
    """Relabel clusters 0..k-1 by mean PC1, so k-1 is always the top tier."""
    means = pd.Series(pc1).groupby(np.asarray(labels)).mean().sort_values()
    rank_map = {old: new for new, old in enumerate(means.index)}
    return np.array([rank_map[label] for label in labels])


def kmeans_labels(X: np.ndarray, k: int, n_init: int = N_INIT, seed: int = RANDOM_STATE) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit_predict(X)


def cluster_country_years(df_model, X, pc1, k_by_period=REF_K_COUNTRY_YEAR,
                          n_init=N_INIT, seed=RANDOM_STATE, fit=None) -> pd.Series:
    """Per-period clustering, labels ranked by mean PC1 (k-1 = top tier).

    `fit` is an optional callable (X, k) -> labels, so GMM can reuse the same path.
    """
    fit = fit or (lambda X_p, k: kmeans_labels(X_p, k, n_init, seed))
    ranked = pd.Series(np.nan, index=df_model.index)
    for period, k in k_by_period.items():
        mask = (df_model["period"] == period).to_numpy()
        ranked.loc[mask] = rank_by_pc1(fit(X[mask], k), pc1[mask])
    return ranked


def top_tier_codes(df_period: pd.DataFrame, ranked, k: int) -> set[str]:
    in_top = pd.Series(np.asarray(ranked) == k - 1)
    share_top = in_top.groupby(df_period["code"].to_numpy()).mean()
    return set(share_top[share_top >= F1_MIN_SHARE].index)


def top_tiers(df_model, ranked: pd.Series, k_by_period=REF_K_COUNTRY_YEAR) -> dict[str, set]:
    tiers = {}
    for period, k in k_by_period.items():
        mask = df_model["period"] == period
        tiers[period] = top_tier_codes(df_model[mask], ranked[mask].to_numpy(), k)
    return tiers


def f1_score(ref_tiers: dict, var_tiers: dict) -> list[dict]:
    rows = []
    for p in F1_PERIODS:
        j = jaccard(ref_tiers[p], var_tiers[p])
        added, dropped = sorted(var_tiers[p] - ref_tiers[p]), sorted(ref_tiers[p] - var_tiers[p])
        rows.append(dict(finding="F1", period=p, metric="verdict", value=j, threshold=JACCARD_PASS,
                         passed=bool(j >= JACCARD_PASS), note=f"added={added} dropped={dropped}"))
        rows.append(dict(finding="F1", period=p, metric="tier_size", value=len(var_tiers[p]),
                         note=" ".join(sorted(var_tiers[p]))))
    return rows


def country_rows_for_f2(df_model, X, fitted: Fitted, period: str = "Cold War"):
    """One row per country for the period, built the way the reference builds it."""
    mask = (df_model["period"] == period).to_numpy()
    codes = df_model.loc[mask, "code"].to_numpy()
    if fitted.variant.centering == "pooled":
        # Reference: mean of raw features, then the transform fitted on country-year rows.
        raw = raw_features(df_model.loc[mask], fitted.variant).groupby(codes).mean()
        return fitted.apply(raw), list(raw.index)
    # Centering variants: a year mean cannot be removed from a period mean, so average the rows.
    M = pd.DataFrame(X[mask]).groupby(codes).mean()
    return M.to_numpy(), list(M.index)


def f2_score(M: np.ndarray, codes: list[str], pc1: np.ndarray, k_outer: int) -> dict:
    """US and USSR mutual nearest neighbours inside the Ward top tier, and pair/final height ratio."""
    out = dict(evaluable=US in codes and USSR in codes, in_top=False, mnn=False,
               pair_height=np.nan, final_height=np.nan, ratio=np.nan, top_members=[], passed=None)
    if not out["evaluable"]:
        return out
    labels = fcluster(linkage(M, method="ward"), t=k_outer, criterion="maxclust")
    top = max(np.unique(labels), key=lambda c: pc1[labels == c].mean())
    idx = np.flatnonzero(labels == top)
    top_codes = [codes[i] for i in idx]
    out["top_members"] = sorted(top_codes)
    out["in_top"] = US in top_codes and USSR in top_codes
    if not out["in_top"]:
        out["passed"] = False
        return out
    if len(idx) == 2:
        # The tier is just the pair: trivially mutual neighbours, but the pair merge IS the
        # final fusion, so nothing separates them from the rest of the tier (ratio 1).
        out.update(mnn=True, pair_height=float(pdist(M[idx])[0]), ratio=1.0, passed=False)
        out["final_height"] = out["pair_height"]
        return out
    Mt = M[idx]
    i_us, i_su = top_codes.index(US), top_codes.index(USSR)
    D = squareform(pdist(Mt))
    np.fill_diagonal(D, np.inf)
    out["mnn"] = bool(D[i_us].argmin() == i_su and D[i_su].argmin() == i_us)
    Z = linkage(Mt, method="ward")
    out["pair_height"] = float(squareform(cophenet(Z))[i_us, i_su])
    out["final_height"] = float(Z[-1, 2])
    out["ratio"] = out["pair_height"] / out["final_height"]
    out["passed"] = bool(out["mnn"] and out["ratio"] <= F2_RATIO_PASS)
    return out


def f2_rows(out: dict) -> list[dict]:
    note = f"mnn={out['mnn']} in_top={out['in_top']} evaluable={out['evaluable']} top={out['top_members']}"
    return [
        dict(finding="F2", period="Cold War", metric="verdict", value=out["ratio"],
             threshold=F2_RATIO_PASS, passed=out["passed"], note=note),
        dict(finding="F2", period="Cold War", metric="pair_height", value=out["pair_height"]),
        dict(finding="F2", period="Cold War", metric="final_height", value=out["final_height"]),
    ]


# --- Panel loading: interpolation cap and country filters (experiment 08) ----
# pipeline.load_data has no cap parameter and must not be edited, so its anchor
# and interpolation block is re-implemented once here. A test pins the uncapped
# version to pipeline.load_data so the two cannot drift apart.

_RAW_GDP_ANCHORS = {("CHN", 1938): 1003.0, ("POL", 1938): 3478.0}  # same anchors as pipeline.load_data
_REMOVED_FILES = ("removed_countries.csv", "removed_small_countries.csv")
# cleaning.ipynb cell 17: states exempt from the row-count rule.
_PROTECTED = {"BOS", "CRO", "CZR", "ERI", "EST", "GDR", "GFR", "GRG", "KYR", "KZK", "LAT", "LIT",
              "MAC", "MLD", "TAJ", "SLO", "RVN"}
_META = ("code", "country", "region", "year", "period")


def _gap_lengths(s: pd.Series) -> pd.Series:
    """Length of the interior NaN run each cell belongs to (0 for observed or edge cells)."""
    observed = np.flatnonzero(s.notna().to_numpy())
    lengths = np.zeros(len(s), dtype=int)
    for a, b in zip(observed[:-1], observed[1:]):
        if b - a > 1:
            lengths[a + 1:b] = b - a - 1
    return pd.Series(lengths, index=s.index)


def capped_interpolate(s: pd.Series, cap: int | None, method: str = "linear") -> pd.Series:
    """method="linear" is positional (the reference); "index" draws the line against s.index (years)."""
    filled = s.interpolate(method=method, limit_area="inside")
    if cap is None:
        return filled
    # pandas' `limit` would half-fill long gaps; the experiment wants long gaps left whole.
    return filled.mask(_gap_lengths(s) > cap)


def read_raw_panel() -> pd.DataFrame:
    """merged_data.csv before any interpolation, with periods assigned."""
    df = pd.read_csv(pipeline._DATA_PATH)
    df["year"] = df["year"].astype(int)
    df["period"] = df["year"].apply(pipeline._assign_period)
    return df


def _loose_extra_rows() -> pd.DataFrame:
    """Countries dropped by cleaning.ipynb, re-cleaned the way kept countries were."""
    frames = []
    for name in _REMOVED_FILES:
        extra = pd.read_csv(pipeline._PROJECT_ROOT / "data" / "processed" / name)
        extra = extra.replace(-9, np.nan)
        extra[NUCLEAR] = extra[NUCLEAR].fillna(0)
        if "military expenditures" in extra.columns:
            milex = "military expenditure (constant us$)"
            extra[milex] = extra[milex].fillna(extra["military expenditures"] * 1000)
            extra = extra.drop(columns=["military expenditures"])
        frames.append(extra[extra["country"].notna()])
    extra = pd.concat(frames, ignore_index=True)
    extra["year"] = extra["year"].astype(int)
    extra["period"] = extra["year"].apply(pipeline._assign_period)
    return extra


def _country_filter(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "reference":
        return df
    min_rows, max_nan = {"strict": (60, 0.5), "loose": (40, 0.8)}[rule]
    if rule == "loose":
        df = pd.concat([df, _loose_extra_rows()], ignore_index=True)
    value_cols = [c for c in df.columns if c not in _META]
    n_rows = df.groupby("code").size()
    nan_share = df.groupby("code")[value_cols].apply(lambda x: x.isna().to_numpy().mean())
    keep = n_rows.index[((n_rows > min_rows) | n_rows.index.isin(_PROTECTED)) & (nan_share < max_nan)]
    return df[df["code"].isin(keep)]


def _interpolate_group(s: pd.Series, years: pd.Series, cap, method) -> pd.Series:
    if method == "linear":
        return capped_interpolate(s, cap)
    # Index the series by year so a missing year counts as a real gap in time.
    by_year = pd.Series(s.to_numpy(), index=years.loc[s.index].to_numpy())
    return pd.Series(capped_interpolate(by_year, cap, method="index").to_numpy(), index=s.index)


def _interpolated_panel(cap: int | None, country_filter: str, method: str = "linear") -> pd.DataFrame:
    df = _country_filter(read_raw_panel(), country_filter)
    df = df.dropna(subset=FEATURES, how="all").copy()
    anchors = []
    for (code_, year), value in _RAW_GDP_ANCHORS.items():
        row = df[df["code"] == code_].iloc[0].copy()
        row["year"] = year
        for feat in FEATURES:
            row[feat] = np.nan
        row[GDPPC] = value
        anchors.append(row)
    df = pd.concat([df, pd.DataFrame(anchors)], ignore_index=True)
    df = df.sort_values(["code", "year"]).reset_index(drop=True)
    for feat in FEATURES:
        df[feat] = df.groupby("code")[feat].transform(
            lambda s: _interpolate_group(s, df["year"], cap, method))
    return df[df["year"] >= 1939].reset_index(drop=True)


def load_panel(v: Variant = Variant()) -> pd.DataFrame:
    if v.interp_cap is None and v.country_filter == "reference" and v.interp_method == "linear":
        return load_data()
    return _interpolated_panel(v.interp_cap, v.country_filter, v.interp_method)


def interpolation_audit(df_raw: pd.DataFrame, df_model: pd.DataFrame) -> pd.DataFrame:
    """One row per modelled cell that was missing in the raw data, with its gap length."""
    raw = df_raw.sort_values(["code", "year"]).set_index(["code", "year"])
    keys = pd.MultiIndex.from_frame(df_model[["code", "year"]])
    rows = []
    for feat in FEATURES:
        gaps = raw.groupby(level="code")[feat].transform(_gap_lengths).reindex(keys)
        was_missing = raw[feat].isna().reindex(keys, fill_value=False).to_numpy()
        for (code_, year), g in zip(keys[was_missing], gaps[was_missing]):
            rows.append({"code": code_, "year": int(year), "feature": feat, "gap_length": int(g)})
    return pd.DataFrame(rows, columns=["code", "year", "feature", "gap_length"])


# --- Year-distribution view: F4 ---------------------------------------------
# Mirrors modeling_year_similarity.ipynb: top-1 / top-2 world shares per feature,
# 1939-44 nuclear shares set to 0, median imputation for anything else, StandardScaler,
# PCA up to 90% variance, KMeans at the fixed k = 6, clusters ordered by year.

def _top_shares(values: np.ndarray) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    v = v[v >= 0]
    if len(v) == 0 or v.sum() <= 0:
        return np.nan, np.nan
    s = np.sort(v / v.sum())[::-1]
    return float(s[0]), float(s[:2].sum())


def build_year_matrix(df: pd.DataFrame, v: Variant = Variant()) -> pd.DataFrame:
    df = df[df["year"] != 1946]
    raw = raw_features(df, v).drop(columns=["nuclear_flag"], errors="ignore")
    rows = []
    for year, idx in df.groupby("year").groups.items():
        row = {"year": int(year)}
        for f in raw.columns:
            row[f"{f}__top1"], row[f"{f}__top2"] = _top_shares(raw.loc[idx, f].to_numpy(dtype=float))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def label_boundaries(years, labels) -> list[int]:
    """First year of every new run of labels."""
    years, labels = np.asarray(years), np.asarray(labels)
    return [int(years[i]) for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def select_k(X, ks, n_init=N_INIT, seed=RANDOM_STATE) -> tuple[int, list[float]]:
    """The reference selection rule: silhouette maximum."""
    sils = [float(silhouette_score(X, kmeans_labels(X, k, n_init, seed))) for k in ks]
    return list(ks)[int(np.argmax(sils))], sils


def year_matrix_scaled(df, v: Variant = Variant(), prewar_nuclear="zero", drop_features=()):
    """Imputed and standardised year matrix (before PCA), plus its years.

    prewar_nuclear="median" is an earlier reference, kept so the old fill can be measured.
    """
    ym = build_year_matrix(df, v)
    cols = [c for c in ym.columns if c != "year" and c.split("__")[0] not in drop_features]
    X = ym[cols].copy()
    if prewar_nuclear == "zero":
        # No warheads existed in 1939–44, so their concentration is 0, not the Cold War median.
        nuclear_cols = [c for c in cols if c.startswith(NUCLEAR)]
        X[nuclear_cols] = X[nuclear_cols].fillna(0.0)
    X = SimpleImputer(strategy="median").fit_transform(X.to_numpy())
    return StandardScaler().fit_transform(X), ym["year"].to_numpy()


def year_view(df, v: Variant = Variant(), k=REF_K_YEAR, prewar_nuclear="zero",
              drop_features=(), n_init=N_INIT, seed=RANDOM_STATE) -> dict:
    X, years = year_matrix_scaled(df, v, prewar_nuclear, drop_features)
    pca = PCA(random_state=RANDOM_STATE).fit(X)
    n_pcs = int((np.cumsum(pca.explained_variance_ratio_) < 0.9).sum() + 1)
    X_cluster = pca.transform(X)[:, :n_pcs]
    raw_labels = kmeans_labels(X_cluster, k, n_init, seed)
    # Order clusters chronologically, as the reference does.
    order = np.argsort([years[raw_labels == c].mean() for c in range(k)])
    rank_map = {old: new for new, old in enumerate(order)}
    labels = np.array([rank_map[c] for c in raw_labels])
    return dict(years=years, labels=labels, boundaries=label_boundaries(years, labels),
                X_cluster=X_cluster, n_pcs=n_pcs, pca=pca,
                silhouette=float(silhouette_score(X_cluster, labels)))


def f4_score(boundaries, source: str) -> list[dict]:
    lo, hi = F4_WINDOW
    inside = [b for b in boundaries if lo <= b <= hi]
    return [dict(finding="F4", period="year view", metric="verdict",
                 value=inside[0] if inside else np.nan, threshold=f"{lo}-{hi}",
                 passed=bool(inside), note=f"{source} boundaries={list(boundaries)}")]


# --- Change-point wrappers (experiment 05) -----------------------------------

def _to_years(bkps: list[int], years) -> list[int]:
    # ruptures returns segment ends (exclusive) and always appends n; a break year starts the next segment.
    return [int(np.asarray(years)[b]) for b in bkps[:-1]]


def dynp_breaks(X, years, n_bkps, model="l2", min_size=5) -> list[int]:
    # jump=1: the default of 5 would snap breaks to every fifth year.
    algo = rpt.Dynp(model=model, min_size=min_size, jump=1).fit(np.asarray(X))
    return _to_years(algo.predict(n_bkps=n_bkps), years)


def pelt_breaks(X, years, pen, model="l2", min_size=5) -> list[int]:
    algo = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(np.asarray(X))
    return _to_years(algo.predict(pen=pen), years)


def robust_sigma2(X) -> float:
    """Noise variance per dimension from year-to-year differences, via MAD (one jump can't inflate it)."""
    d = np.diff(np.asarray(X, dtype=float), axis=0)
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    # A difference of two noisy points has twice the noise variance.
    sigma = 1.4826 * mad / np.sqrt(2)
    return float(np.mean(sigma ** 2))


# --- Stability helpers (experiment 04) ---------------------------------------

def subsample_codes(codes, frac, rng) -> np.ndarray:
    """Draw whole countries without replacement: dropping single years would fake stability."""
    codes = np.unique(codes)
    return np.sort(rng.choice(codes, size=int(round(frac * len(codes))), replace=False))


def best_match_jaccard(ref: pd.Series, run: pd.Series) -> dict[int, float]:
    """Hennig-style: each reference cluster's best Jaccard match among run clusters, on shared rows."""
    common = ref.index.intersection(run.index)
    ref, run = ref.loc[common], run.loc[common]
    run_sets = [set(run.index[run == c]) for c in run.unique()]
    return {int(c): max(jaccard(set(ref.index[ref == c]), s) for s in run_sets)
            for c in sorted(ref.unique())}


# --- Results ----------------------------------------------------------------

RESULT_COLUMNS = ["notebook", "experiment", "variant", "view", "finding", "period",
                  "metric", "value", "threshold", "passed", "note"]


def load_reference(notebook: str = "robustness_00_reference") -> dict:
    """Reference sets saved by notebook 00, so every comparison uses exactly the checked reference."""
    ref = pd.read_csv(RESULTS_DIR / f"{notebook}.csv")
    members = ref[ref["metric"] == "members"]
    f1 = {row.period: set(row.note.split()) for row in members[members["finding"] == "F1"].itertuples()}
    f3_note = members.loc[members["finding"] == "F3", "note"].iloc[0]
    f3 = {tuple(m.split("@")) for m in f3_note.split(";")}
    bounds = ref.loc[ref["metric"] == "boundaries", "note"].iloc[0]
    return {"f1_tiers": f1, "f3_tier": f3, "boundaries": [int(b) for b in str(bounds).split()]}


def distance_shares(df_model, X, ranked: pd.Series, columns: list[str], period: str, k: int) -> pd.Series:
    """Share of each feature in the top tier's squared distance from the non-top centroid.

    Same decomposition as modeling_country_years.ipynb cell 52: per top-tier row,
    squared deviation per feature; averaged per country; normalised per country;
    then averaged across countries. Unlike ANOVA F, it moves when a feature is reweighted.
    """
    mask = (df_model["period"] == period).to_numpy()
    X_p, labels = X[mask], np.asarray(ranked)[mask]
    top = labels == k - 1
    sq_dev = (X_p[top] - X_p[~top].mean(axis=0)) ** 2
    per_country = pd.DataFrame(sq_dev, columns=columns).groupby(
        df_model.loc[mask, "code"].to_numpy()[top]).mean()
    return per_country.div(per_country.sum(axis=1), axis=0).mean()


def write_results(rows: list[dict], notebook: str):
    """One long-format CSV per notebook; the summary notebook reads only these."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    out["notebook"] = notebook
    path = RESULTS_DIR / f"{notebook}.csv"
    out.to_csv(path, index=False)
    return path


# --- Country-period view: F3 ------------------------------------------------

def build_country_period(df: pd.DataFrame, v: Variant = Variant()):
    """(country, period) means over complete years, with the reference coverage thresholds.

    Mirrors modeling_country_similarity.ipynb: the scaler is fitted on these
    326 rows, not on the country-year panel.
    """
    df = df[df["year"] != 1946]
    raw = raw_features(df, v)
    complete = raw.notna().all(axis=1)
    df_c, raw_c = df.loc[complete], raw.loc[complete]
    if v.centering == "pooled":
        source = raw_c
    else:
        # Centering is defined per year, so centre the rows first and average afterwards.
        source = _center_rows(_transform(raw_c, v), df_c["year"], v, raw_c)

    min_years = MIN_YEARS if v.min_years is None else dict(zip(MIN_YEARS, v.min_years))
    rows, value_rows = [], []
    for (code_, period), idx in df_c.groupby(["code", "period"]).groups.items():
        if period not in min_years or len(idx) < min_years[period]:
            continue
        rows.append({"code": code_, "country": df_c.loc[idx, "country"].iloc[0], "period": period,
                     "n_years": len(idx), NUCLEAR: df_c.loc[idx, NUCLEAR].mean()})
        value_rows.append(source.loc[idx].mean())
    cp = pd.DataFrame(rows)
    values = pd.DataFrame(value_rows).reset_index(drop=True)
    order = cp.sort_values(["period", "code"]).index
    cp = cp.loc[order].reset_index(drop=True)
    values = values.loc[order].reset_index(drop=True)

    if v.centering == "pooled":
        X, fitted = fit_transform(values, v)
    else:
        # Already transformed and centred at row level; only scale (and weight) here.
        X, fitted = fit_transform(values, Variant(name=v.name, transform="none", scaler=v.scaler,
                                                  weighting=v.weighting))
    return cp, X, fitted


def cluster_country_period(cp, X, k=REF_K_COUNTRY_PERIOD, n_init=N_INIT, seed=RANDOM_STATE, fit=None):
    labels = (fit or (lambda X_, k_: kmeans_labels(X_, k_, n_init, seed)))(X, k)
    # The reference ranks country-period tiers by PC1 of a PCA fitted on the cp matrix itself.
    return rank_by_pc1(labels, pc1_scores(fit_pc1(X), X))


def nuclear_tier(cp: pd.DataFrame, ranked, k: int = REF_K_COUNTRY_PERIOD) -> set[tuple[str, str]]:
    top = cp.loc[np.asarray(ranked) == k - 1]
    return set(zip(top["code"], top["period"]))


def f3_score(cp: pd.DataFrame, ref_tier: set, var_tier: set) -> list[dict]:
    # Members are (code, period): RUS is the USSR in the Cold War and Russia afterwards.
    nuclear_mean = dict(zip(zip(cp["code"], cp["period"]), cp[NUCLEAR]))
    non_nuclear = sorted(m for m in var_tier if not nuclear_mean.get(m, 0) > 0)
    j = jaccard(ref_tier, var_tier)
    added, dropped = sorted(var_tier - ref_tier), sorted(ref_tier - var_tier)
    return [
        dict(finding="F3", period="all", metric="verdict", value=j, threshold=JACCARD_PASS,
             passed=bool(j >= JACCARD_PASS and not non_nuclear),
             note=f"non_nuclear={non_nuclear} added={added} dropped={dropped}"),
        dict(finding="F3", period="all", metric="tier_size", value=len(var_tier)),
    ]


def tier_entries(cp: pd.DataFrame, tier: set) -> pd.DataFrame:
    """Countries entering the tier after the first period, with their warheads the period before."""
    order = list(PERIODS)
    rows = []
    for code_, period in sorted(tier, key=lambda m: (m[0], order.index(m[1]))):
        i = order.index(period)
        if i == 0 or (code_, order[i - 1]) in tier:
            continue
        prev = cp[(cp["code"] == code_) & (cp["period"] == order[i - 1])]
        rows.append({"code": code_, "period": period,
                     "nuclear_before": float(prev[NUCLEAR].iloc[0]) if len(prev) else np.nan})
    return pd.DataFrame(rows, columns=["code", "period", "nuclear_before"])


# --- Earlier start: a panel from 1928 (experiment 10) ------------------------
# cleaning.ipynb is the reference and must not be edited, and its start year is
# fixed in its first cell. Its steps are restated here as one function so they can
# run from another year. A test pins the default call to merged_data.csv, so the
# port cannot drift from the notebook unnoticed.

EARLY_START = 1928
INTERWAR = "Interwar"
EARLY_PERIODS = {INTERWAR: (EARLY_START, 1938), **PERIODS}
EARLY_PANEL_PATH = pipeline._PROJECT_ROOT / "data" / "processed" / "merged_data_1928.csv"
BOUNDARY_TOLERANCE = 2   # years; the match rule of robustness_04_year_view
WAR_YEARS = (1939, 1944)  # the reference's first regime

_RAW_XLSX = pipeline._PROJECT_ROOT / "data" / "raw" / "polarity_data.xlsx"
_SHEETS = ("GDP", "Military Spending", "Nuclear Warheads", "NationalTrade", "National Material Capabilities")
_SOURCE_COLUMNS = ["source1", "source2", "ccode", "cow code", "world regions according to owid",
                   "alt_imports", "alt_exports"]
# cleaning.ipynb cell 16: alias code -> the COW code of the same state.
_SAME_STATE = {
    "KOR": "ROK", "TWN": "TAW", "VNM": "DRV", "COD": "DRC", "CIV": "CDI", "SDN": "SUD", "TZA": "TAZ",
    "MKD": "MAC", "MDA": "MLD", "LCA": "SLU", "CPV": "CAP", "BHS": "BHM", "BRN": "BRU", "BTN": "BHU",
    "FJI": "FIJ", "MDV": "MAD", "TLS": "ETM", "SRB": "YUG", "OWID_KOS": "KOS", "OWID_CZS": "CZE",
    "OWID_RVN": "RVN", "OWID_YPR": "YPR", "OWID_YGS": "YUG",
}
# cleaning.ipynb cell 19, as written there (it differs from _PROTECTED above).
_CLEANING_PROTECTED = ["BOS", "CRO", "CZR", "ERI", "GDR", "GFR", "GRG", "KYR", "KZK", "LAT", "LIT",
                       "MAC", "MLD", "TAJ", "SLO", "RVN", "OWID_GDR", "OWID_GFR"]
_MILEX = "military expenditure (constant us$)"
_COW_MILEX = "military expenditures"
_NMC_COLUMNS = ["military personnel", STEEL,
                "primary energy consumption (thousands of coal-ton equivalents)",
                "total population (thousands)", "urban population (cities greater than 100,000)"]


def _read_source_sheets(year_min: int, year_max: int) -> dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(_RAW_XLSX)
    sheets = {}
    for name in _SHEETS:
        df = xl.parse(name)
        df.columns = df.columns.str.lower()
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df = df[(df["year"] >= year_min) & (df["year"] <= year_max)]
        sheets[name] = df.drop(columns=[c for c in _SOURCE_COLUMNS if c in df.columns]).reset_index(drop=True)
    return sheets


def build_merged_panel(year_min: int = 1939, year_max: int = 2014, small_codes=None,
                       keep_codes=None) -> tuple[pd.DataFrame, dict]:
    """cleaning.ipynb as a function: the merged panel before interpolation, and a record of its steps.

    The two country rules count over the whole window, so a longer window would keep other
    countries. `small_codes` (dropped by the row-count rule) and `keep_codes` (the final set)
    let a run from another year reuse the choices of the reference window; None applies the
    notebook's rule to this window.
    """
    s = _read_source_sheets(year_min, year_max)
    gdp = s["GDP"].rename(columns={"countrycode": "code"})
    military = s["Military Spending"].rename(columns={"entity": "country"})
    nuclear = s["Nuclear Warheads"].rename(columns={"entity": "country"})
    trade = s["NationalTrade"].rename(columns={"stateabb": "code", "statename": "country"})
    nmc = s["National Material Capabilities"].rename(columns={"country abbreviation": "code"})

    # Cell 11: one code per country name, then an outer merge of the five sheets.
    names = pd.read_csv(pipeline._PROJECT_ROOT / "data" / "raw" / "codes_plus_regions.csv")
    name_to_code = names.set_index("country")["code"].to_dict()
    military["country"] = military["code"].map(gdp.drop_duplicates("code").set_index("code")["country"].to_dict())
    for sheet in (gdp, military, nuclear, trade):
        sheet["code"] = sheet["country"].map(name_to_code).fillna(sheet["code"])
    m = gdp
    for sheet in (military, nuclear, trade):
        m = m.merge(sheet.drop(columns="country"), on=["code", "year"], how="outer")
    m = m.merge(nmc, on=["code", "year"], how="outer")
    m["country"] = m["country"].fillna(m["code"].map(names.set_index("code")["country"].to_dict()))
    m["region"] = m["region"].fillna(m["code"].map(names.set_index("code")["region"].to_dict()))

    # Cell 16: the same state under two codes. The GDP sheet keeps summing Yugoslavia and
    # Czechoslovakia after they dissolved, and Serbia is not COW's Yugoslavia before 1992.
    m.loc[(m["code"] == "YUG") & (m["year"] >= 1992), ["gdppc", "pop"]] = np.nan
    m.loc[(m["code"] == "CZE") & (m["year"] >= 1993), ["gdppc", "pop"]] = np.nan
    m = m[~((m["code"] == "SRB") & (m["year"] < 1992))].copy()
    m["_is_alias"] = m["code"].isin(_SAME_STATE)
    m["code"] = m["code"].replace(_SAME_STATE)
    # The COW row sorts first, so its name and region are the ones kept.
    m = m.sort_values(["code", "year", "_is_alias"])
    m = m.groupby(["code", "year"], as_index=False).first().drop(columns="_is_alias")

    # Cell 19: countries with 50 rows or fewer.
    if small_codes is None:
        sizes = m.groupby("code").size()
        small_codes = [c for c in sizes[sizes <= 50].index if c not in _CLEANING_PROTECTED]
    m = m[~m["code"].isin(small_codes)]

    # Cells 21 to 27: unnamed rows out, no warhead record means none held, East and West
    # Germany's spending moved from the OWID codes to the COW ones.
    m.loc[m["code"] == "OWID_GDR", ["country", "region"]] = ["East Germany", "Eastern Europe"]
    m = m[m["country"].notna()].copy()
    m[NUCLEAR] = m[NUCLEAR].fillna(0)
    for owid, cow in {"OWID_GDR": "GDR", "OWID_GFR": "GFR"}.items():
        for _, row in m.loc[m["code"] == owid, ["year", _MILEX]].iterrows():
            m.loc[(m["code"] == cow) & (m["year"] == row["year"]), _MILEX] = row[_MILEX]
    m = m[~m["code"].isin(["OWID_GDR", "OWID_GFR"])]
    m = m.replace(-9, pd.NA)

    # Cell 31: COW spending is in current dollars; each year's median ratio converts it
    # before it fills a gap in the constant-dollar series.
    milex = pd.to_numeric(m[_MILEX], errors="coerce")
    cow_current = pd.to_numeric(m[_COW_MILEX], errors="coerce") * 1000
    overlap = milex.notna() & (cow_current > 0)
    year_ratio = np.exp(np.log(milex[overlap] / cow_current[overlap]).groupby(m.loc[overlap, "year"]).median())
    m[_MILEX] = milex.fillna(cow_current * m["year"].map(year_ratio))
    milex_filled = m.loc[milex.isna() & m[_MILEX].notna(), ["code", "year"]]
    m = m.drop(columns=[_COW_MILEX])

    # Cell 35: one series under RUS, the USSR's GDP values until 1991.
    sun = m[m["code"] == "SUN"].set_index("year")
    soviet = (m["code"] == "RUS") & (m["year"] <= 1991)
    for col in ("gdppc", "pop"):
        m.loc[soviet, col] = m.loc[soviet, "year"].map(sun[col])
    m = m[m["code"] != "SUN"].sort_values(["code", "year"]).reset_index(drop=True)

    # Cell 38: one Germany, the sum of West and East from 1955 to 1990.
    m["cinc score"] = pd.to_numeric(m["cinc score"], errors="coerce")

    def by_year(code_, col):
        rows = m[m["code"] == code_]
        return pd.to_numeric(rows[col], errors="coerce").set_axis(rows["year"])

    divided = (m["code"] == "GMY") & m["year"].between(1955, 1990)
    divided_years = m.loc[divided, "year"]
    for col in _NMC_COLUMNS + [_MILEX, "cinc score"]:
        parts = [divided_years.map(by_year(c, col)) for c in ("GFR", "GDR")]
        m.loc[divided, col] = pd.concat(parts, axis=1).sum(axis=1, min_count=1)
    for col in (IMPORTS, EXPORTS):
        # COW trade files West Germany under GFR until 1959 and under GMY from 1960.
        west = pd.to_numeric(m.loc[divided, col], errors="coerce").fillna(divided_years.map(by_year("GFR", col)))
        east = divided_years.map(by_year("GDR", col))
        m.loc[divided, col] = pd.concat([west, east], axis=1).sum(axis=1, min_count=1)
    m = m[~m["code"].isin(["GFR", "GDR"])]

    # Cell 38: no rows for interior years in which COW records nothing for a state. "Interior"
    # is relative to the window, so this is the one cleaning rule a longer window changes.
    def years_without_state(rows):
        in_cow = rows[_NMC_COLUMNS].notna().any(axis=1)
        first, last = rows.loc[in_cow, "year"].min(), rows.loc[in_cow, "year"].max()
        return rows["year"].between(first, last) & ~in_cow

    m = m.sort_values(["code", "year"]).reset_index(drop=True)
    no_state = m.groupby("code", group_keys=False)[["year"] + _NMC_COLUMNS].apply(years_without_state).astype(bool)
    removed_years = m.loc[no_state, ["code", "year"]].astype({"year": int})
    m = m[~no_state].reset_index(drop=True)

    # Cell 40: countries with more than 70% of their values missing.
    if keep_codes is None:
        value_cols = [c for c in m.columns if c not in ("country", "region", "code", "year")]
        nan_share = m.groupby("code")[value_cols].apply(lambda x: x.isnull().sum().sum() / (len(x) * len(value_cols)))
        keep_codes = set(nan_share.index[~(nan_share > 0.7)])
    m = m[m["code"].isin(keep_codes)].reset_index(drop=True)
    info = dict(small_codes=sorted(small_codes), years_without_state=removed_years,
                milex_ratio=year_ratio, milex_filled=milex_filled[milex_filled["code"].isin(keep_codes)])
    return m, info


def assign_period(year: int, periods: dict = EARLY_PERIODS):
    for name, (start, end) in periods.items():
        if start <= year <= end:
            return name
    return np.nan


def interpolate_early_panel(raw: pd.DataFrame, periods: dict = EARLY_PERIODS) -> pd.DataFrame:
    """pipeline.load_data for a panel that holds its own earlier years.

    Same interior-only linear interpolation, but without the two injected 1938 GDP values
    (the panel has the real ones) and without the cut at 1939.
    """
    df = raw.copy()
    df["year"] = df["year"].astype(int)
    df["period"] = df["year"].map(lambda y: assign_period(y, periods))
    df = df.dropna(subset=FEATURES, how="all").sort_values(["code", "year"]).reset_index(drop=True)
    for feat in FEATURES:
        df[feat] = df.groupby("code")[feat].transform(
            lambda s: s.interpolate(method="linear", limit_area="inside"))
    return df


def load_early_panel(path: Path = EARLY_PANEL_PATH) -> pd.DataFrame:
    return interpolate_early_panel(pd.read_csv(path))


def panel_differences(ref: pd.DataFrame, new: pd.DataFrame, columns: list[str]) -> dict[str, pd.DataFrame]:
    """Every difference between two panels: rows in only one of them, and cells that differ on shared rows."""
    a = ref.set_index(["code", "year"])[columns].sort_index()
    b = new.set_index(["code", "year"])[columns].sort_index()
    common = a.index.intersection(b.index)
    A = a.loc[common].apply(pd.to_numeric, errors="coerce")
    B = b.loc[common].apply(pd.to_numeric, errors="coerce")
    kinds = {"filled only in new": A.isna() & B.notna(),
             "missing only in new": A.notna() & B.isna(),
             "value differs": A.notna() & B.notna() & ~np.isclose(A.to_numpy(float), B.to_numpy(float),
                                                                 rtol=1e-9, atol=0)}
    cells = []
    for kind, mask in kinds.items():
        for r, c in np.argwhere(mask.to_numpy()):
            cells.append({"code": common[r][0], "year": int(common[r][1]), "column": columns[c],
                          "ref": A.iat[r, c], "new": B.iat[r, c], "kind": kind})
    return {"only_ref": a.index.difference(b.index).to_frame(index=False),
            "only_new": b.index.difference(a.index).to_frame(index=False),
            "cells": pd.DataFrame(cells, columns=["code", "year", "column", "ref", "new", "kind"])}


def boundaries_matched(reference, boundaries, tol: int = BOUNDARY_TOLERANCE) -> list[int]:
    """Reference boundaries that have a boundary of the run within `tol` years."""
    return [int(r) for r in reference if any(abs(r - b) <= tol for b in boundaries)]


def early_years_regime(years, labels, start: int = 1939, tol: int = BOUNDARY_TOLERANCE,
                       war: tuple[int, int] = WAR_YEARS) -> str:
    """Where the years before `start` go: "own" regime, "joined" to the war years, or "mixed".

    The definitions were fixed before the run.
    """
    years, labels = np.asarray(years), np.asarray(labels)
    near_start = [b for b in label_boundaries(years, labels) if abs(b - start) <= tol]
    # Own regime: a boundary near the start year that no later year crosses back over.
    if any(not set(labels[years < b]) & set(labels[years >= b]) for b in near_start):
        return "own"
    early = set(labels[years < start])
    war_labels = pd.Series(labels[(years >= war[0]) & (years <= war[1])])
    if not near_start and len(early) == 1 and early == {war_labels.mode().iloc[0]}:
        return "joined"
    return "mixed"


def ward_top_tier(M: np.ndarray, pc1: np.ndarray, k_outer: int) -> np.ndarray:
    """Row positions of the Ward cluster with the highest mean PC1, as f2_score finds it."""
    labels = fcluster(linkage(M, method="ward"), t=k_outer, criterion="maxclust")
    top = max(np.unique(labels), key=lambda c: pc1[labels == c].mean())
    return np.flatnonzero(labels == top)


def tier_pairs(M: np.ndarray, codes: list[str], pc1: np.ndarray, k_outer: int) -> tuple[list[str], pd.DataFrame]:
    """Every mutual-nearest-neighbour pair inside the Ward top tier, scored as F2 scores the US and USSR.

    F2 names its pair in advance. Asked of any pair, its two conditions are also met by states
    that are merely alike (France and the United Kingdom in the Cold War), so `set_apart` adds
    a third: the pair is one whole branch of the tier's last merge, joining the rest only at the end.
    """
    idx = ward_top_tier(M, pc1, k_outer)
    members = [codes[i] for i in idx]
    columns = ["a", "b", "pair_height", "final_height", "ratio", "own_branch", "set_apart"]
    if len(idx) < 3:
        # One state, or a tier that is only a pair: there are no others to be set apart from.
        return sorted(members), pd.DataFrame(columns=columns)
    Mt = M[idx]
    D = squareform(pdist(Mt))
    np.fill_diagonal(D, np.inf)
    nearest = D.argmin(axis=1)
    Z = linkage(Mt, method="ward")
    heights, final = squareform(cophenet(Z)), float(Z[-1, 2])
    branch = fcluster(Z, t=2, criterion="maxclust")
    rows = []
    for i, j in enumerate(nearest):
        if nearest[j] != i or i > j:
            continue
        ratio = float(heights[i, j]) / final
        own_branch = bool(branch[i] == branch[j] and (branch == branch[i]).sum() == 2)
        rows.append({"a": members[i], "b": members[j], "pair_height": float(heights[i, j]),
                     "final_height": final, "ratio": ratio, "own_branch": own_branch,
                     "set_apart": bool(ratio <= F2_RATIO_PASS and own_branch)})
    return sorted(members), pd.DataFrame(rows, columns=columns)
