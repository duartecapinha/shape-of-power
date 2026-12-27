"""
Download primary energy consumption from Our World in Data.

OWID republishes the Energy Institute Statistical Review of World Energy as a
clean wide-format CSV under owid/energy-data. We extract primary_energy_consumption
(units: terawatt-hours) and convert to thousands of coal-ton equivalents (ktce) to
match the legacy COW column unit.

Conversion: 1 TWh = 3600 GJ = 3.6e-3 EJ; 1 EJ = 34,120.84 ktce
            => 1 TWh = 122.835 ktce

Output: data/raw/modern/ei_primary_energy.csv
Columns: country, iso_code, year, primary_energy_ktce
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "modern" / "ei_primary_energy.csv"
URL = "https://owid-public.owid.io/data/energy/owid-energy-data.csv"

TWH_TO_KTCE = 3.6e-3 * 34_120.84  # 122.835


def main() -> None:
    print(f"Fetching {URL}")
    r = requests.get(URL, timeout=180)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), usecols=["country", "iso_code", "year", "primary_energy_consumption"])

    # Keep only real countries (iso_code present excludes OWID regional aggregates like "World", "Africa")
    df = df[df["iso_code"].notna() & df["iso_code"].str.len().eq(3)].copy()
    df = df.dropna(subset=["primary_energy_consumption"]).copy()

    df["primary_energy_ktce"] = df["primary_energy_consumption"] * TWH_TO_KTCE
    out = df[["country", "iso_code", "year", "primary_energy_ktce"]].sort_values(["country", "year"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT}: {len(out):,} rows, {out['country'].nunique()} countries, "
          f"years {out['year'].min()}-{out['year'].max()}")
    print("\nUSA verification (2020 ktce vs legacy 2014 = 3,315,793):")
    print(out[(out['iso_code'] == 'USA') & (out['year'].between(2014, 2020))].to_string(index=False))


if __name__ == "__main__":
    main()
