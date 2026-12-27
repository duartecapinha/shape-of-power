"""
Scrape current military personnel by country from Wikipedia (sourced from IISS
Military Balance). Single snapshot (most recent published edition), used to
fill country-years where the World Bank time series has gaps.

Personnel counts are stable year-over-year for most countries (changes are
usually 0-5% annually), so applying a single snapshot as a fallback across
2015-2025 is a reasonable approximation. WB data takes precedence where
available.

Output: data/raw/modern/iiss_personnel.csv
Columns: country, active_personnel, reserve_personnel, paramilitary_personnel
         (all in number of persons; legacy column is in thousands)
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "modern" / "iiss_personnel.csv"
URL = "https://en.wikipedia.org/wiki/List_of_countries_by_number_of_military_and_paramilitary_personnel"


def main() -> None:
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    tables = pd.read_html(StringIO(r.text))

    # Table 1 is the main personnel table
    df = tables[1].copy()
    df = df.rename(columns={
        "Country": "country",
        "Active military": "active_personnel",
        "Reserve military": "reserve_personnel",
        "Paramilitary": "paramilitary_personnel",
    })
    df = df[["country", "active_personnel", "reserve_personnel", "paramilitary_personnel"]]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Drop ref-only rows
    df = df.dropna(subset=["active_personnel"]).copy()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(df)} countries")
    print("Top 10 by active personnel:")
    print(df.nlargest(10, "active_personnel").to_string(index=False))


if __name__ == "__main__":
    main()
