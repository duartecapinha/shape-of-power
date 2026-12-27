"""
Scrape crude steel production by country for 2015-2025 from Wikipedia.

Wikipedia's "List of countries by steel production" table is sourced directly
from the World Steel Association annual reports. Use it because worldsteel.org's
own downloads only cover 2021-2025 without a paid subscription.

Output: data/raw/modern/worldsteel_crude_steel.csv
Columns: country, year, crude_steel_tonnes
Units:   thousand metric tons (matches legacy COW column).

Run: python scripts/download_worldsteel.py
"""

from __future__ import annotations

import re
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "modern" / "worldsteel_crude_steel.csv"
URL = "https://en.wikipedia.org/wiki/List_of_countries_by_steel_production"


def main() -> None:
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    tables = pd.read_html(StringIO(r.text))

    # Table 0 has columns "Country/Region", "2025 [5]", "2024 [5]", ..., "2015 [12]"
    df = tables[0].copy()
    df = df.rename(columns={df.columns[0]: "country"})

    # Strip citation suffixes from year columns: "2019 [6][7]" -> 2019
    year_map = {}
    for col in df.columns[1:]:
        m = re.match(r"(\d{4})", str(col))
        if m:
            year_map[col] = int(m.group(1))
    df = df.rename(columns=year_map)

    # Drop the "World" total row
    df = df[df["country"].str.lower() != "world"].copy()

    long = df.melt(
        id_vars=["country"],
        value_vars=sorted(year_map.values()),
        var_name="year",
        value_name="crude_steel_mt",
    )
    long["crude_steel_mt"] = pd.to_numeric(long["crude_steel_mt"], errors="coerce")
    long = long.dropna(subset=["crude_steel_mt"]).copy()

    # Wikipedia/WSA values are in million metric tons. Convert to thousand metric tons
    # to match the legacy COW column "iron and steel production (thousands of tons)".
    long["crude_steel_tonnes"] = long["crude_steel_mt"] * 1000.0

    out = long[["country", "year", "crude_steel_tonnes"]].sort_values(["country", "year"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT}: {len(out)} rows, {out['country'].nunique()} countries, "
          f"years {out['year'].min()}-{out['year'].max()}")
    print("\nTop 10 producers in 2020:")
    print(out[out["year"] == 2020].nlargest(10, "crude_steel_tonnes").to_string(index=False))


if __name__ == "__main__":
    main()
