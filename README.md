# shape-of-power

What structure does unsupervised learning find in the distribution of power among states?

This is the code for the master's thesis *Make Polarity Quantifiable Again: A Machine Learning Approach* (Data Science, Lusófona University, 2026). It applies principal component analysis and clustering to ten indicators of state capability, at the level of countries and at the level of years, and tests how far the results depend on the choices behind them.

There are two panels: a historical one (1939 to 2014) and a contemporary one (2015 to 2025). They come from different sources and are never joined into one series.

## Two views of the same data

**When does the distribution of power change?** Each year is described by how concentrated each capability is in the leading states, and similar years are grouped together. The model is not given the dates, yet the groups follow the calendar.

![The years 1939 to 2014 grouped into six clusters, which follow one another in calendar order, with breaks at 1945, 1955, 1970, 1993 and 2006](assets/year_regimes.png)

The 1993 break is the most robust: it is the only one that stays in place when the panel starts in 1928.

**Which states resemble each other?** Countries are grouped by their ten capabilities. This is the top group of the Cold War, where the United States and the Soviet Union form a pair.

<img src="assets/cold_war_top_tier.png" width="420" alt="Dendrogram of the Cold War top tier: the United States and the USSR pair together, apart from China, France and the United Kingdom">

The pair is one of the most stable results. Who else belongs to the group depends on how the indicators are weighted.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter notebook
```

## Data

**The source data are not in this repository.** Some sources do not allow their data to be redistributed: the Correlates of War (COW) terms, for example, forbid passing the data to third parties without written permission. All of them can be obtained from the original providers. The only data file here is `data/raw/codes_plus_regions.csv`, which matches country codes, names and regions.

| Source | Used for | Terms |
|---|---|---|
| [Maddison Project Database 2023](https://doi.org/10.34894/INZBF2) | GDP per capita | CC BY 4.0 |
| [COW National Material Capabilities v6.0](https://correlatesofwar.org/data-sets/national-material-capabilities/) | Personnel, steel, energy, population, urban population; gaps in military expenditure | [COW terms](https://correlatesofwar.org/data-sets/) |
| [COW National Trade v4.0](https://correlatesofwar.org/data-sets/bilateral-trade/) | Imports, exports | [COW terms](https://correlatesofwar.org/data-sets/) |
| [Global Military Spending Dataset v8, via OWID](https://archive.ourworldindata.org/20260518-093348/grapher/military-spending-gmsd.html) | Military expenditure | See source |
| [FAS warhead stockpiles, via OWID](https://archive.ourworldindata.org/20260518-090244/grapher/nuclear-warhead-stockpiles.html) | Nuclear warheads, both panels | See source |
| [World Bank, World Development Indicators](https://databank.worldbank.org/source/world-development-indicators) | Most of the contemporary panel; checks on the historical one | [CC BY 4.0](https://datacatalog.worldbank.org/public-licenses) |
| [SIPRI Military Expenditure Database](https://doi.org/10.55163/CQGC9685) | Military expenditure, contemporary | [SIPRI terms](https://www.sipri.org/about/terms-and-conditions) |
| [Energy Institute and US EIA, via OWID](https://github.com/owid/energy-data) | Energy, contemporary | See source |
| World Steel Association and IISS, via Wikipedia | Steel and personnel, contemporary | See source |

Providers revise their data, so a later download may give slightly different results from those in the thesis.

### Historical panel

`notebooks/cleaning.ipynb` reads one workbook, `data/raw/polarity_data.xlsx`, which has to be put together from the sources above. It needs five sheets, with these columns:

| Sheet | Source | Columns |
|---|---|---|
| `GDP` | Maddison 2023 | `countrycode`, `country`, `region`, `year`, `gdppc`, `pop` |
| `National Material Capabilities` | COW NMC v6.0 | `Country Abbreviation`, `CoW Code`, `Year`, `Military Expenditures`, `Military Personnel`, `Iron and Steel Production (Thousands of tons)`, `Primary Energy Consumption (Thousands of Coal-Ton Equivalents)`, `Total Population (Thousands)`, `Urban Population (Cities greater than 100,000)`, `CINC Score` |
| `Nuclear Warheads` | FAS via OWID | `Entity`, `Code`, `Year`, `Number of nuclear warheads` |
| `Military Spending` | GMSD v8 via OWID | `Entity`, `Code`, `Year`, `Military expenditure (constant US$)`, `World regions according to OWID` |
| `NationalTrade` | COW Trade v4.0 | `ccode`, `statename`, `stateabb`, `year`, `imports`, `exports`, `alt_imports`, `alt_exports`, `source1`, `source2` |

### Contemporary panel

See [`data/raw/modern/README.md`](data/raw/modern/README.md). Scripts download everything except the SIPRI file, which is a manual download.

### Second sources for the checks

`python scripts/download_wb_history.py` downloads the World Bank series that `notebooks/robustness/source_agreement.ipynb` compares with the historical panel.

## Running the analysis

Run the notebooks in this order:

1. `notebooks/cleaning.ipynb` and `notebooks/cleaning_modern.ipynb` assemble the two panels in `data/processed/`.
2. `notebooks/eda.ipynb` explores the indicators.
3. `notebooks/modeling_*.ipynb` hold the country, year and contemporary views.
4. `notebooks/robustness/` holds the checks. Start with `robustness_00_reference.ipynb`, which saves the reference results the others compare with.

The notebooks are published without their outputs, because those contain source data. The result tables are in `results/`.

`notebooks/exports/` redraws the figures, and `uv run pytest` runs the tests. Both need the assembled panels.

## Layout

```
assets/              Figures shown in this README
data/raw/            Country code table; the source files go here
notebooks/           Data assembly, exploration, models, robustness checks
notebooks/pipeline.py   Loading, interpolation and scaling shared by every model
plots/               Charts used in the exploration
results/             Result tables of the checks
scripts/             Download scripts
tests/               Tests of the robustness helpers
```

## Citation

Please cite the thesis. GitHub's "Cite this repository" button gives the reference, taken from [`CITATION.cff`](CITATION.cff).

## Licence

The code is released under the [MIT License](LICENSE). It does not cover the source data, which keep the terms of their providers, listed above.
