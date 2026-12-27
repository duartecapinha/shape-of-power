"""
Download modern (2015-2025) data from public APIs for the polarity thesis.

Fetches what's available via free APIs and saves one CSV per series to
data/raw/modern/. Sources requiring manual download are listed in
data/raw/modern/README.md.

Usage:
    python scripts/download_modern_data.py

Network sources used:
    - World Bank Open Data API (no key required)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "modern"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_YEAR = 2015
END_YEAR = 2025

WB_INDICATORS = {
    # indicator code: (output filename, value column name in output)
    "NY.GDP.PCAP.KD":   ("wb_gdppc.csv",            "gdppc_constant_2015_usd"),
    "SP.POP.TOTL":      ("wb_population.csv",       "population_total"),
    "SP.URB.TOTL":      ("wb_urban_population.csv", "urban_population_total"),
    "MS.MIL.XPND.CD":   ("wb_milex_current.csv",    "milex_current_usd"),
    "MS.MIL.TOTL.P1":   ("wb_mil_personnel.csv",    "mil_personnel_total"),
    "BM.GSR.MRCH.CD":   ("wb_goods_imports.csv",    "goods_imports_usd"),
    "BX.GSR.MRCH.CD":   ("wb_goods_exports.csv",    "goods_exports_usd"),
}


def fetch_wb_indicator(indicator: str) -> pd.DataFrame:
    """Fetch a single World Bank indicator across all countries, 2015-END_YEAR."""
    url = (
        f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
        f"?date={START_YEAR}:{END_YEAR}&format=json&per_page=20000"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise RuntimeError(f"Unexpected response for {indicator}: {payload[:1]}")

    rows = []
    for item in payload[1]:
        rows.append({
            "code_wb": item["countryiso3code"] or item["country"]["id"],
            "country_wb": item["country"]["value"],
            "year": int(item["date"]),
            "value": item["value"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    print(f"Downloading World Bank series for {START_YEAR}-{END_YEAR}")
    print(f"Output: {OUT_DIR}")
    print()

    for indicator, (fname, value_col) in WB_INDICATORS.items():
        print(f"  {indicator:20s} -> {fname}", end=" ... ", flush=True)
        try:
            df = fetch_wb_indicator(indicator)
            df = df.rename(columns={"value": value_col})
            # Drop aggregate "countries" (regions): they have empty iso3 or codes not in real ISO-3
            df = df[df["code_wb"].str.len() == 3]
            df.to_csv(OUT_DIR / fname, index=False)
            n_countries = df["code_wb"].nunique()
            n_obs = df[value_col].notna().sum()
            print(f"{len(df):,} rows, {n_countries} countries, {n_obs:,} non-null")
        except Exception as e:
            print(f"FAILED: {e}")

    print()
    print("Done. Run the other downloaders (owid_energy, owid_nukes, worldsteel,")
    print("iiss_personnel); SIPRI milex is the only manual download. See README.md.")


if __name__ == "__main__":
    main()
