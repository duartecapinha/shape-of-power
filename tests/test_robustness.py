import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "robustness"))
import robustness as rb  # noqa: E402


# --- Task 2: core pipeline -------------------------------------------------

def test_jaccard_basic():
    assert rb.jaccard({"A", "B"}, {"A", "B"}) == 1.0
    assert rb.jaccard({"A", "B", "C", "D", "E"}, {"A", "B", "C", "D"}) == 0.8
    assert rb.jaccard(set(), set()) == 1.0


def test_reference_variant_matches_pipeline():
    from pipeline import load_data, prepare_features
    df = load_data()
    ref_model, ref_X, _ = prepare_features(df)
    df_model, X, fitted = rb.prepare_country_year(df, rb.Variant())
    assert df_model.index.equals(ref_model.index)
    np.testing.assert_allclose(X, ref_X, rtol=0, atol=1e-12)


def test_orient_pc1_flips_negative_axis():
    rng = np.random.default_rng(0)
    size = rng.normal(size=200)
    X = np.column_stack([size + rng.normal(scale=0.1, size=200) for _ in range(4)])
    assert rb.fit_pc1(-X).components_[0].sum() > 0
    assert rb.fit_pc1(X).components_[0].sum() > 0


def test_robust_scaler_keeps_nuclear_standardised():
    from pipeline import load_data
    variant = rb.Variant(name="E", scaler="robust_ex_nuclear")
    df_model, X, fitted = rb.prepare_country_year(load_data(), variant)
    j = fitted.columns.index(rb.NUCLEAR)
    assert abs(X[:, j].mean()) < 1e-9 and abs(X[:, j].std() - 1) < 1e-9


def test_two_part_nuclear_adds_flag_column():
    from pipeline import load_data
    variant = rb.Variant(name="two_part", nuclear="two_part")
    df_model, X, fitted = rb.prepare_country_year(load_data(), variant)
    assert "nuclear_flag" in fitted.columns and X.shape[1] == 11


def test_log_world_share_handles_years_with_zero_world_total():
    # In 1939-44 nobody has warheads: the world total is 0, so every share must be 0, not 0/0.
    raw = pd.DataFrame({"a": [0.0, 0.0, 1.0, 3.0]})
    years = pd.Series([1940, 1940, 1950, 1950])
    v = rb.Variant(centering="log_world_share")
    out = rb._center_rows(raw, years, v, raw)
    assert out["a"].notna().all()
    assert out["a"].iloc[0] == out["a"].iloc[1] == out["a"].min()


# --- Task 3: F1 and F2 -------------------------------------------------------

def _toy_pair_matrix():
    # Two tight pairs far apart plus a cloud of small states: (USA, RUS) and (FRA, GBR).
    pts = {"USA": [10, 10], "RUS": [10.5, 10], "FRA": [7, 6], "GBR": [7, 6.4], "CHN": [8, 8]}
    rng = np.random.default_rng(1)
    small = {f"S{i}": list(rng.normal(0, 0.5, 2)) for i in range(30)}
    codes = list(pts) + list(small)
    M = np.array(list(pts.values()) + list(small.values()), dtype=float)
    return M, codes


def test_f2_mutual_nearest_pair_passes():
    M, codes = _toy_pair_matrix()
    out = rb.f2_score(M, codes, pc1=M.sum(axis=1), k_outer=2)
    assert out["evaluable"] and out["in_top"] and out["mnn"]
    assert out["ratio"] <= 0.5 and out["passed"] is True


def test_f2_fails_when_pair_not_in_top_tier():
    M, codes = _toy_pair_matrix()
    M[codes.index("RUS")] = [0, 0]  # the USSR becomes a minor state
    out = rb.f2_score(M, codes, pc1=M.sum(axis=1), k_outer=2)
    assert out["evaluable"] and not out["in_top"] and out["passed"] is False


def test_f2_two_member_tier_is_a_pair_but_fails_on_ratio():
    # A top tier of only the two superpowers: they are trivially mutual nearest
    # neighbours, but there is no rest of the tier, so the ratio is 1 and F2 fails.
    M = np.array([[10.0, 10.0], [10.5, 10.0]] + [[0.0, 0.1 * i] for i in range(20)])
    codes = ["USA", "RUS"] + [f"S{i}" for i in range(20)]
    out = rb.f2_score(M, codes, pc1=M.sum(axis=1), k_outer=2)
    assert out["in_top"] and out["mnn"] and out["ratio"] == 1.0 and out["passed"] is False


def test_f2_not_evaluable_when_country_absent():
    M, codes = _toy_pair_matrix()
    keep = [i for i, c in enumerate(codes) if c != "RUS"]
    out = rb.f2_score(M[keep], [codes[i] for i in keep], pc1=M[keep].sum(axis=1), k_outer=2)
    assert not out["evaluable"] and out["passed"] is None


def test_top_tier_uses_half_of_years_rule():
    df_p = pd.DataFrame({"code": ["A"] * 4 + ["B"] * 4})
    ranked = np.array([2, 2, 1, 1, 2, 1, 1, 1])  # A: 50% of years in top, B: 25%
    assert rb.top_tier_codes(df_p, ranked, k=3) == {"A"}


def test_f1_score_rows():
    ref = {"Cold War": {"A", "B", "C", "D", "E"}, "Post-Cold War": {"A", "B"}}
    var = {"Cold War": {"A", "B", "C", "D"}, "Post-Cold War": {"A", "B"}}
    verdict = {r["period"]: r for r in rb.f1_score(ref, var) if r["metric"] == "verdict"}
    assert verdict["Cold War"]["value"] == 0.8 and verdict["Cold War"]["passed"] is True
    assert verdict["Post-Cold War"]["value"] == 1.0


# --- Task 4: country-period view and F3 --------------------------------------

def _f3_verdict(cp, ref, var):
    return [r for r in rb.f3_score(cp, ref, var) if r["metric"] == "verdict"][0]


def test_f3_compares_code_period_tuples():
    cp = pd.DataFrame({"code": ["RUS", "RUS", "USA"],
                       "period": ["Cold War", "Post-Cold War", "Cold War"],
                       rb.NUCLEAR: [30000.0, 8000.0, 20000.0]})
    ref = {("RUS", "Cold War"), ("USA", "Cold War")}
    var = {("RUS", "Post-Cold War"), ("USA", "Cold War")}
    verdict = _f3_verdict(cp, ref, var)
    assert verdict["value"] == pytest.approx(1 / 3) and verdict["passed"] is False


def test_f3_fails_if_member_not_nuclear():
    cp = pd.DataFrame({"code": ["DEU", "USA"], "period": ["Cold War", "Cold War"],
                       rb.NUCLEAR: [0.0, 20000.0]})
    tier = {("DEU", "Cold War"), ("USA", "Cold War")}
    verdict = _f3_verdict(cp, tier, tier)
    assert verdict["value"] == 1.0 and verdict["passed"] is False


def test_country_period_reference_shape():
    from pipeline import load_data
    cp, X, _ = rb.build_country_period(load_data())
    assert len(cp) == 339 and X.shape == (339, 10)
    assert cp["period"].value_counts().to_dict() == {"Post-Cold War": 155, "Cold War": 137, "WWII": 47}


def test_country_period_min_years_override():
    from pipeline import load_data
    df = load_data()
    same, _, _ = rb.build_country_period(df, rb.Variant(min_years=(3, 10, 7)))
    stricter, _, _ = rb.build_country_period(df, rb.Variant(min_years=(4, 23, 12)))
    assert len(same) == 339
    assert len(stricter) < 339
    # Rows are only ever removed by a stricter minimum, never added.
    keys = lambda cp: set(zip(cp["code"], cp["period"]))
    assert keys(stricter) <= keys(same)


def test_tier_entries_flags_new_entrants():
    cp = pd.DataFrame({"code": ["IND", "IND", "USA", "USA", "USA"],
                       "period": ["Cold War", "Post-Cold War", "WWII", "Cold War", "Post-Cold War"],
                       rb.NUCLEAR: [0.0, 60.0, 0.29, 20000.0, 9000.0]})
    tier = {("IND", "Post-Cold War"), ("USA", "Cold War"), ("USA", "Post-Cold War")}
    entries = rb.tier_entries(cp, tier)
    # USA stays in the tier from the Cold War on, so only its Cold War arrival is an entry.
    assert entries.to_dict("records") == [
        {"code": "IND", "period": "Post-Cold War", "nuclear_before": 0.0},
        {"code": "USA", "period": "Cold War", "nuclear_before": 0.29},
    ]


# --- Task 5: panel loading and interpolation ---------------------------------

def test_capped_interpolation_leaves_long_gaps_empty():
    s = pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0, np.nan])
    out = rb.capped_interpolate(s, cap=3)
    assert out[1] == 2.0                  # 1-year gap filled
    assert out[3:7].isna().all()          # 4-year gap left whole, not partially filled
    assert np.isnan(out[8])               # no extrapolation
    assert rb.capped_interpolate(s, cap=None)[3:7].notna().all()
    assert np.isnan(rb.capped_interpolate(s, cap=0)[1])


def test_index_interpolation_respects_missing_years():
    # Years 2000, 2001, 2004: a positional line puts 2001's gap-filler halfway; a year line does not.
    s = pd.Series([0.0, np.nan, 4.0], index=[2000, 2002, 2004])
    assert rb.capped_interpolate(s, cap=None, method="index")[2002] == 2.0
    s = pd.Series([0.0, np.nan, 6.0], index=[2000, 2001, 2003])
    assert rb.capped_interpolate(s, cap=None, method="linear")[2001] == 3.0
    assert rb.capped_interpolate(s, cap=None, method="index")[2001] == 2.0


def test_load_panel_uncapped_matches_pipeline():
    from pipeline import load_data
    via_raw = rb._interpolated_panel(cap=None, country_filter="reference")
    pd.testing.assert_frame_equal(via_raw.reset_index(drop=True), load_data().reset_index(drop=True))


def test_strict_filter_is_subset():
    ref = set(rb.load_panel()["code"])
    strict = set(rb.load_panel(rb.Variant(name="strict", country_filter="strict"))["code"])
    assert strict <= ref and len(strict) < len(ref)


def test_loose_filter_is_superset():
    ref = set(rb.load_panel()["code"])
    loose = set(rb.load_panel(rb.Variant(name="loose", country_filter="loose"))["code"])
    assert ref <= loose and len(loose) > len(ref)


def test_interpolation_audit_counts_gap_length():
    raw = pd.DataFrame({"code": ["A"] * 4, "year": [2000, 2001, 2002, 2003]})
    for f in rb.FEATURES:
        raw[f] = [1.0, np.nan, np.nan, 4.0]
    model = raw[["code", "year"]].copy()
    audit = rb.interpolation_audit(raw, model)
    assert len(audit) == 2 * len(rb.FEATURES) and set(audit["gap_length"]) == {2}


# --- Task 6: year view, F4, change points, stability, results ----------------

def _f4_passed(boundaries):
    return [r for r in rb.f4_score(boundaries, "kmeans") if r["metric"] == "verdict"][0]["passed"]


def test_label_boundaries():
    years = np.arange(2000, 2010)
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    assert rb.label_boundaries(years, labels) == [2003, 2007]


def test_f4_window_is_inclusive():
    assert _f4_passed([1993, 2004])
    assert _f4_passed([1993, 2008])
    assert not _f4_passed([1993, 2003, 2009])


def test_dynp_breaks_finds_exact_year():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 0.1, (7, 2)), rng.normal(3, 0.1, (13, 2))])
    years = np.arange(1990, 2010)
    # Index 7 is not a multiple of ruptures' default jump=5.
    assert rb.dynp_breaks(X, years, n_bkps=1) == [1997]
    assert rb.pelt_breaks(X, years, pen=1.0) == [1997]


def test_robust_sigma2_ignores_one_jump():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1.0, (400, 1))
    X[200:] += 50  # one huge level shift must not inflate the noise estimate
    assert 0.7 < rb.robust_sigma2(X) < 1.3


def test_subsample_keeps_whole_countries():
    rng = np.random.default_rng(0)
    codes = np.array([f"C{i}" for i in range(100)] * 3)  # each country has 3 rows
    s = rb.subsample_codes(codes, 0.8, rng)
    assert len(s) == 80 and len(set(s)) == 80


def test_best_match_jaccard_on_common_rows():
    ref = pd.Series([0, 0, 1, 1], index=[1, 2, 3, 4])
    run = pd.Series([5, 5, 7], index=[1, 2, 3])  # row 4 absent in the run
    assert rb.best_match_jaccard(ref, run) == {0: 1.0, 1: 1.0}


def test_write_results_uses_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "RESULTS_DIR", tmp_path)
    path = rb.write_results([{"finding": "F1", "metric": "verdict", "value": 1.0, "extra": 3}], "nb_test")
    out = pd.read_csv(path)
    assert list(out.columns) == rb.RESULT_COLUMNS and out.loc[0, "notebook"] == "nb_test"


def test_load_reference_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "RESULTS_DIR", tmp_path)
    rows = [
        dict(finding="F1", period="Cold War", metric="members", note="RUS USA"),
        dict(finding="F1", period="Post-Cold War", metric="members", note="CHN USA"),
        dict(finding="F3", period="all", metric="members", note="RUS@Cold War;USA@Post-Cold War"),
        dict(finding="F4", period="year view", metric="boundaries", note="1948 2006"),
    ]
    rb.write_results(rows, "robustness_00_reference")
    ref = rb.load_reference()
    assert ref["f1_tiers"] == {"Cold War": {"RUS", "USA"}, "Post-Cold War": {"CHN", "USA"}}
    assert ref["f3_tier"] == {("RUS", "Cold War"), ("USA", "Post-Cold War")}
    assert ref["boundaries"] == [1948, 2006]


def test_distance_shares_follow_the_separating_feature():
    # Two features; the top tier differs from the rest only on the first one.
    df_p = pd.DataFrame({"code": ["A", "A", "B", "C", "D"], "period": ["Cold War"] * 5})
    X = np.array([[5.0, 0.0], [5.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    ranked = pd.Series([1, 1, 1, 0, 0])
    shares = rb.distance_shares(df_p, X, ranked, ["f1", "f2"], "Cold War", k=2)
    assert shares["f1"] == pytest.approx(1.0) and shares["f2"] == pytest.approx(0.0)


def test_year_view_reference_boundaries():
    # Reference: pre-war nuclear shares at 0, k = 6 fixed, N_INIT = 50.
    from pipeline import load_data
    out = rb.year_view(load_data())
    assert out["n_pcs"] == 5
    assert out["boundaries"] == [1945, 1955, 1970, 1993, 2006]


def test_year_view_prewar_nuclear_defaults_to_zero():
    from pipeline import load_data
    df = load_data()
    years = rb.build_year_matrix(df)["year"].to_numpy()
    cols = [c for c in rb.build_year_matrix(df).columns if c != "year"]
    nuclear = [i for i, c in enumerate(cols) if c.startswith(rb.NUCLEAR)]
    prewar = years <= 1944
    X_zero, _ = rb.year_matrix_scaled(df)
    X_median, _ = rb.year_matrix_scaled(df, prewar_nuclear="median")
    # After scaling, the 1939-44 rows share one value per nuclear column: the scaled 0, the column minimum.
    for j in nuclear:
        assert np.allclose(X_zero[prewar, j], X_zero[:, j].min())
    assert not np.allclose(X_zero, X_median)
    # The old median fill is still reachable and moves the three early boundaries.
    assert rb.year_view(df, prewar_nuclear="median")["boundaries"] == [1950, 1958, 1971, 1994, 2005]


# --- Experiment 10: a panel from 1928 ----------------------------------------

@pytest.fixture(scope="module")
def reference_build():
    return rb.build_merged_panel()


@pytest.fixture(scope="module")
def early_build(reference_build):
    reference, info = reference_build
    return rb.build_merged_panel(year_min=rb.EARLY_START, small_codes=info["small_codes"],
                                 keep_codes=set(reference["code"]))


def test_build_merged_panel_reproduces_the_cleaning_notebook(reference_build, tmp_path):
    # Through a CSV, as cleaning.ipynb writes it, so dtypes and missing values compare like for like.
    reference_build[0].to_csv(tmp_path / "port.csv", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "port.csv"), pd.read_csv(rb.pipeline._DATA_PATH),
                                  check_exact=False, rtol=1e-12)


def test_early_panel_has_the_reference_countries_and_values(reference_build, early_build):
    reference, early = reference_build[0], early_build[0]
    assert set(early["code"]) == set(reference["code"])
    assert early["year"].min() == rb.EARLY_START
    values = [c for c in reference.columns if c not in ("code", "year", "country", "region")]
    diff = rb.panel_differences(reference, early[early["year"] >= 1939], values)
    assert diff["cells"].empty and diff["only_new"].empty
    # The known difference: Austria and Ethiopia were annexed or occupied, and from 1928 those
    # years are interior years without a state, so the cleaning rule removes them.
    assert diff["only_ref"].groupby("code")["year"].agg(["min", "max"]).to_dict("index") == {
        "AUS": {"min": 1939, "max": 1954}, "ETH": {"min": 1939, "max": 1940}}


def test_early_panel_holds_the_two_gdp_anchors_as_real_values(early_build):
    early = early_build[0].set_index(["code", "year"])["gdppc"]
    for (code, year), value in rb._RAW_GDP_ANCHORS.items():
        assert early.loc[(code, year)] == value


def test_interpolate_early_panel_fills_a_gap_that_1939_left_at_the_edge():
    rows = [{"code": "AAA", "year": y, **{f: 1.0 for f in rb.FEATURES}} for y in (1937, 1939, 1940, 1941, 1946)]
    raw = pd.DataFrame(rows)
    raw.loc[raw["year"].isin([1939, 1940]), rb.GDPPC] = np.nan
    raw.loc[raw["year"] == 1937, rb.GDPPC] = 4.0
    out = rb.interpolate_early_panel(raw).set_index("year")
    assert out.loc[[1939, 1940], rb.GDPPC].tolist() == [3.0, 2.0]
    assert out.loc[1937, "period"] == rb.INTERWAR and out.loc[1939, "period"] == "WWII"
    assert pd.isna(out.loc[1946, "period"])


def test_panel_differences_lists_rows_and_cells():
    ref = pd.DataFrame({"code": ["A", "A", "B"], "year": [1939, 1940, 1939], "x": [1.0, np.nan, 3.0]})
    new = pd.DataFrame({"code": ["A", "A", "C"], "year": [1939, 1940, 1939], "x": [1.5, 2.0, 3.0]})
    diff = rb.panel_differences(ref, new, ["x"])
    assert diff["only_ref"]["code"].tolist() == ["B"] and diff["only_new"]["code"].tolist() == ["C"]
    assert dict(zip(diff["cells"]["year"], diff["cells"]["kind"])) == {1940: "filled only in new",
                                                                      1939: "value differs"}


def test_boundaries_matched_uses_two_years_of_tolerance():
    reference = [1945, 1955, 1970, 1993, 2006]
    assert rb.boundaries_matched(reference, [1939, 1947, 1955, 1973, 1993, 2004]) == [1945, 1955, 1993, 2006]


def test_early_years_regime():
    years = np.array(list(range(1928, 1946)) + list(range(1947, 1960)))
    own = np.where(years < 1940, 0, np.where(years < 1947, 1, 2))
    assert rb.early_years_regime(years, own) == "own"
    joined = np.where(years < 1947, 0, 1)
    assert rb.early_years_regime(years, joined) == "joined"
    # A boundary near 1939 that later years cross back over is not a regime of its own.
    returns = np.where(years < 1939, 0, np.where(years < 1947, 1, 0))
    assert rb.early_years_regime(years, returns) == "mixed"
    # A boundary inside the early years, far from 1939.
    split = np.where(years < 1932, 0, np.where(years < 1947, 1, 2))
    assert rb.early_years_regime(years, split) == "mixed"


def test_tier_pairs_sets_apart_only_a_pair_with_its_own_branch():
    M, codes = _toy_pair_matrix()
    members, pairs = rb.tier_pairs(M, codes, pc1=M.sum(axis=1), k_outer=2)
    assert members == ["CHN", "FRA", "GBR", "RUS", "USA"]
    by_pair = {frozenset((r.a, r.b)): r for r in pairs.itertuples()}
    # Both pairs are mutual nearest neighbours that merge low; only one is a whole branch of the last merge.
    assert set(by_pair) == {frozenset(("USA", "RUS")), frozenset(("FRA", "GBR"))}
    assert all(r.ratio <= rb.F2_RATIO_PASS for r in by_pair.values())
    assert sum(r.set_apart for r in by_pair.values()) == 1


def test_tier_pairs_reads_the_cold_war_reference_as_f2_does():
    from pipeline import load_data
    df_model, X, fitted = rb.prepare_country_year(load_data(), rb.Variant())
    M, codes = rb.country_rows_for_f2(df_model, X, fitted, "Cold War")
    pc1 = rb.pc1_scores(rb.fit_pc1(X), M)
    members, pairs = rb.tier_pairs(M, codes, pc1, rb.REF_K_COUNTRY_YEAR["Cold War"])
    assert members == ["CHN", "FRN", "RUS", "UKG", "USA"]
    apart = pairs[pairs["set_apart"]]
    assert [{r.a, r.b} for r in apart.itertuples()] == [{rb.US, rb.USSR}]
    f2 = rb.f2_score(M, codes, pc1, rb.REF_K_COUNTRY_YEAR["Cold War"])
    assert np.isclose(apart["ratio"].iloc[0], f2["ratio"])
