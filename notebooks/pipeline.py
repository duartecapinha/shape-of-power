"""
Shared data loading, cleaning, and transformation pipeline for all modeling notebooks.

Usage:
    from pipeline import load_data, prepare_features, FEATURES, PERIODS, PERIOD_COLORS, RANDOM_STATE, N_INIT

    df = load_data()
    df_model, X_scaled, scaler = prepare_features(df)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_PATH = _PROJECT_ROOT / "data" / "processed" / "merged_data.csv"
_DATA_PATH_MODERN = _PROJECT_ROOT / "data" / "processed" / "merged_data_modern.csv"


RANDOM_STATE = 42

# One K-means restart count everywhere. Fewer restarts let a single unlucky start
# change a partition; robustness_03 shows the tiers survive all 50 seeds at 50 restarts.
N_INIT = 50

FEATURES = [
    "gdppc",
    "military expenditure (constant us$)",
    "number of nuclear warheads",
    "imports",
    "exports",
    "military personnel",
    "iron and steel production (thousands of tons)",
    "primary energy consumption (thousands of coal-ton equivalents)",
    "total population (thousands)",
    "urban population (cities greater than 100,000)",
]

PERIODS = {
    "WWII":          (1939, 1945),
    "Cold War":      (1947, 1991),
    "Post-Cold War": (1992, 2014),
}

PERIOD_COLORS = {
    "WWII":          "#d62728",
    "Cold War":      "#1f77b4",
    "Post-Cold War": "#2ca02c",
}

# Short labels for plots
SHORT_LABELS = {
    "gdppc": "GDP p.c.",
    "military expenditure (constant us$)": "Mil. expend.",
    "number of nuclear warheads": "Nuclear",
    "imports": "Imports",
    "exports": "Exports",
    "military personnel": "Mil. personnel",
    "iron and steel production (thousands of tons)": "Steel",
    "primary energy consumption (thousands of coal-ton equivalents)": "Energy",
    "total population (thousands)": "Population",
    "urban population (cities greater than 100,000)": "Urban pop.",
}


def _assign_period(year: int) -> str:
    """Return the period label for a given year; NaN for transitional year 1946."""
    for name, (start, end) in PERIODS.items():
        if start <= year <= end:
            return name
    return np.nan  # type: ignore


def load_data(modern: bool = False) -> pd.DataFrame:
    """Load merged data, assign periods, interpolate gaps, drop fully-empty rows.

    Args:
        modern: if True, load merged_data_modern.csv (2015-2025) instead of the
            legacy merged_data.csv (1939-2014). The modern dataset has no
            historical periods defined, so `period` is set to "Modern" for all rows
            and the pre-1939 anchor injection is skipped.

    Returns the cleaned dataframe with all country-year rows (including those
    with some remaining NaN — use prepare_features() to get complete rows only).
    """
    if modern:
        df = pd.read_csv(_DATA_PATH_MODERN)
        df["year"] = df["year"].astype(int)
        df["period"] = "Modern"
        df_clean = df.dropna(subset=FEATURES, how="all").copy()
        df_clean = df_clean.sort_values(["code", "year"]).reset_index(drop=True)
        for feat in FEATURES:
            df_clean[feat] = df_clean.groupby("code")[feat].transform(
                lambda s: s.interpolate(method="linear", limit_area="inside")
            )
        return df_clean

    df = pd.read_csv(_DATA_PATH)
    df["year"] = df["year"].astype(int)
    df["period"] = df["year"].apply(_assign_period)

    # Drop rows entirely empty across all features
    df_clean = df.dropna(subset=FEATURES, how="all").copy()

    # Inject pre-1939 GDP anchors for interpolation boundary gaps
    RAW_GDP_ANCHORS = {
        ("CHN", 1938): 1003.0,  # China — last value before 11-year gap
        ("POL", 1938): 3478.0,  # Poland — last value before 9-year gap
    }

    anchor_rows = []
    for (code, year), gdppc_val in RAW_GDP_ANCHORS.items():
        template = df_clean[df_clean["code"] == code].iloc[0].copy()
        template["year"] = year
        for feat in FEATURES:
            template[feat] = np.nan
        template["gdppc"] = gdppc_val
        anchor_rows.append(template)

    df_clean = pd.concat([df_clean, pd.DataFrame(anchor_rows)], ignore_index=True)
    df_clean = df_clean.sort_values(["code", "year"]).reset_index(drop=True)

    # Linear interpolation per country per feature (inside only, no extrapolation)
    for feat in FEATURES:
        df_clean[feat] = df_clean.groupby("code")[feat].transform(
            lambda s: s.interpolate(method="linear", limit_area="inside")
        )

    # Remove temporary 1938 anchor rows
    df_clean = df_clean[df_clean["year"] >= 1939].reset_index(drop=True)

    return df_clean


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Drop rows with any remaining NaN in FEATURES, apply log1p + StandardScaler.

    Returns:
        df_model: DataFrame with complete rows only (copy, not a view)
        X_scaled: numpy array of shape (n_rows, 10) — log-transformed and standardized
        scaler: fitted StandardScaler (for inverse_transform or transforming new data)
    """
    df_model = df.dropna(subset=FEATURES).copy()

    X_log = np.log1p(df_model[FEATURES].values)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    return df_model, X_scaled, scaler
