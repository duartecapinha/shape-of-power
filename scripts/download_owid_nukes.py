"""
Download nuclear warhead stockpiles per country from Our World in Data (FAS source).

OWID grapher "nuclear-warhead-stockpiles-lines" publishes annual estimates from
the Federation of American Scientists, 1945-present, all nuclear states + World
aggregate, ISO-3 coded.

Note: this is the FAS "stockpile" (operational warheads, deployed + reserve),
not the "total inventory" (which includes retired warheads awaiting dismantlement).
Stockpile is the cleaner conceptual measure for power projection.

Output: data/raw/modern/nuclear_warheads_modern.csv
Columns: code (ISO-3), country, year, number_of_nuclear_warheads
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "modern" / "nuclear_warheads_modern.csv"
URL = "https://ourworldindata.org/grapher/nuclear-warhead-stockpiles-lines.csv?v=1&csvType=full&useColumnShortNames=false"


def main() -> None:
    print(f"Fetching {URL}")
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df = df.rename(columns={
        "Entity": "country",
        "Code": "code",
        "Year": "year",
        "Number of nuclear warheads": "number_of_nuclear_warheads",
    })

    # Drop World aggregate; keep only real country codes (3-letter ISO)
    df = df[df["code"].notna() & df["code"].str.len().eq(3)].copy()

    out = df[["code", "country", "year", "number_of_nuclear_warheads"]].sort_values(["country", "year"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT}: {len(out):,} rows, {out['country'].nunique()} countries, "
          f"years {out['year'].min()}-{out['year'].max()}")
    print("\n2024 stockpiles:")
    print(out[out["year"] == 2024].to_string(index=False))


if __name__ == "__main__":
    main()
