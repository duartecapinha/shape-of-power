# Modern data (2015–2025) — raw sources

This folder mirrors `data/raw/polarity_data.xlsx` but covers 2015–2025.
Each feature in the legacy COW-based dataset has an equivalent here, so
`merged_data_modern.csv` ends up with the same schema as `merged_data.csv`.

## Licensing

No source file is included in this repository. Each one is created locally by the
scripts below, or by one manual download, and is **git-ignored**. Every file keeps
the terms of its provider:

| File | Provider | Terms | Get it via |
|------|----------|-------|------------|
| Other `wb_*.csv` files | World Bank | [CC BY 4.0](https://datacatalog.worldbank.org/public-licenses) | `download_modern_data.py` |
| `wb_milex_current.csv` | World Bank, from SIPRI | The World Bank lists this series under SIPRI's terms, not CC BY; only a fallback when the SIPRI file is absent | `download_modern_data.py` |
| `SIPRI-Milex-data-1949-2025_v1.2.xlsx` | SIPRI | Fair use is non-commercial **and** <10% of a dataset; the full file is 100% | Manual download (below) |
| `worldsteel_crude_steel.csv` | World Steel Association | worldsteel sells this table; data "cannot be shared with a third party" | `download_worldsteel.py` |
| `iiss_personnel.csv` | IISS *Military Balance* | Paywalled, copyrighted publication | `download_iiss_personnel.py` |
| `ei_primary_energy.csv` | Energy Institute and US EIA (via OWID) | OWID processing is CC BY, but the underlying EI data keeps EI's terms (extensive reproduction needs permission; may embed S&P data) | `download_owid_energy.py` |
| `nuclear_warheads_modern.csv` | FAS Nuclear Notebook (via OWID) | OWID processing is CC BY, but FAS data keeps its own terms | `download_owid_nukes.py` |

When **using** (not redistributing) any of these in the thesis, cite the original
provider. SIPRI's required form:

> Information from the Stockholm International Peace Research Institute (SIPRI)
> Military Expenditure Database, https://doi.org/10.55163/CQGC9685

The notebook degrades gracefully: any file absent at runtime leaves its column NaN
and the pipeline still runs.

## Provenance map

| Legacy column (1939–2014)                                          | Modern source                                  | File in this folder                   | Unit notes                                                                 |
|---------------------------------------------------------------------|------------------------------------------------|---------------------------------------|----------------------------------------------------------------------------|
| `gdppc`                                                             | World Bank `NY.GDP.PCAP.KD`                    | `wb_gdppc.csv`                        | Constant 2015 US$. Legacy uses Maddison (2011 int. $); scale differs slightly — both real per-capita GDP. |
| `pop`                                                               | World Bank `SP.POP.TOTL`                       | `wb_population.csv`                   | Persons (legacy `pop` is in thousands — divide by 1000 on merge).         |
| `military expenditure (constant us$)`                               | **SIPRI Military Expenditure Database**        | `SIPRI-Milex-data-1949-2025_v1.2.xlsx` *(manual)* | Notebook reads the "Constant (2024) US$" sheet (header row 6). WB `MS.MIL.XPND.CD` (`wb_milex_current.csv`, current USD) is the fallback when SIPRI is absent. |
| `number of nuclear warheads`                                        | FAS Nuclear Notebook (via Our World in Data)   | `nuclear_warheads_modern.csv` (`download_owid_nukes.py`) | Only the ~10 nuclear-armed states; every other country filled with 0 at merge. |
| `imports`, `exports`                                                | World Bank `BM.GSR.MRCH.CD` / `BX.GSR.MRCH.CD` (goods, BoP) | `wb_goods_imports.csv`, `wb_goods_exports.csv` | Current US$; divided by 1e6 → millions to match legacy. (Originally planned IMF DOTS — switched to WB so it could be automated.) |
| `military personnel`                                                | World Bank `MS.MIL.TOTL.P1` (+ IISS fallback)  | `wb_mil_personnel.csv`, `iiss_personnel.csv` (`download_iiss_personnel.py`) | Persons → thousands (÷1000). WB wins where present; a single IISS snapshot fills countries WB misses (held flat across the window). |
| `iron and steel production (thousands of tons)`                     | **World Steel Association** (via `download_worldsteel.py`) | `worldsteel_crude_steel.csv`          | Crude steel in thousand metric tons (as produced by the downloader). Non-producers filled with 0 at merge. |
| `primary energy consumption (thousands of coal-ton equivalents)`    | **Energy Institute Statistical Review** (via Our World in Data) | `ei_primary_energy.csv` (`download_owid_energy.py`) | Already converted to ktce by the downloader (1 EJ = 34,120.84 ktce).       |
| `total population (thousands)`                                      | Same as `pop` (World Bank)                     | `wb_population.csv`                   | Divide by 1000.                                                            |
| `urban population (cities greater than 100,000)`                    | World Bank `SP.URB.TOTL` (proxy)               | `wb_urban_population.csv`             | **Definition differs** — WB is total urban, legacy is cities >100k. Document this caveat. For a stricter match, use UN World Urbanization Prospects (`File 12: Population of cities ≥300k`) and aggregate manually. |

## How to download the sources

Almost everything is scripted. Run these from the repo root (they write straight
into this folder):

```bash
python scripts/download_modern_data.py      # World Bank: gdppc, population, urban, milex (current, fallback), personnel, goods imports/exports
python scripts/download_owid_energy.py      # primary energy (EI via OWID), already converted to ktce
python scripts/download_owid_nukes.py       # nuclear warheads (FAS via OWID)
python scripts/download_worldsteel.py       # crude steel production
python scripts/download_iiss_personnel.py   # IISS personnel snapshot (fills WB gaps)
```

Then download the one remaining source by hand:

### SIPRI Military Expenditure (manual) → `SIPRI-Milex-data-1949-2025_v1.2.xlsx`
- URL: https://www.sipri.org/databases/milex
- Click "Download SIPRI Military Expenditure Database" (Excel)
- Save it with its original filename as `data/raw/modern/SIPRI-Milex-data-1949-2025_v1.2.xlsx`
- The notebook reads the "Constant (2024) US$" sheet (header row 6).
- If the file is absent, the notebook silently falls back to WB `MS.MIL.XPND.CD`
  (current US$) from `wb_milex_current.csv`.

Any source missing at runtime just leaves its column NaN — the notebook still runs.

## Country-code harmonization

The cleaning notebook maps every source's country identifier (ISO-3 from WB and OWID,
country names from SIPRI/Worldsteel) to the project's standard 3-letter code via
`data/raw/codes_plus_regions.csv`, the same reference used in the legacy pipeline.
Name-keyed sources go through the `NAME_ALIASES` table in the notebook; an unmatched
name is silently dropped, so add new rows to `codes_plus_regions.csv` (or a new alias)
if a 2015–2025 country isn't already there (e.g. South Sudan = SSD).
