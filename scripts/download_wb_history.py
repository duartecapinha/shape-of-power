"""
Download World Bank series for 1960-2014, the second source for the source-agreement check.

Saved separately from data/raw/modern/, which holds the 2015-2025 contemporary panel.
World Bank data are CC BY 4.0. The files are not kept in the repository.

Usage:
    python scripts/download_wb_history.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "source_check"

START_YEAR = 1960
END_YEAR = 2014

WB_INDICATORS = {
    "NY.GDP.PCAP.KD": "wb_gdppc.csv",
    "SP.URB.TOTL": "wb_urban.csv",
    "MS.MIL.TOTL.P1": "wb_personnel.csv",
    "BM.GSR.MRCH.CD": "wb_imports.csv",
    "BX.GSR.MRCH.CD": "wb_exports.csv",
}


def fetch_wb_indicator(indicator: str) -> pd.DataFrame:
    url = (
        f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
        f"?date={START_YEAR}:{END_YEAR}&format=json&per_page=20000"
    )
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    meta, items = response.json()
    if meta["pages"] != 1:
        raise RuntimeError(f"{indicator} spans {meta['pages']} pages; raise per_page")
    return pd.DataFrame(
        {
            "country": item["country"]["value"],
            "year": int(item["date"]),
            "value": item["value"],
        }
        for item in items
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for indicator, filename in WB_INDICATORS.items():
        data = fetch_wb_indicator(indicator)
        data.to_csv(OUT_DIR / filename, index=False)
        print(f"{indicator:18s} {filename:20s} {data['value'].notna().sum():6d} values")


if __name__ == "__main__":
    main()
