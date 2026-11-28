# Parks Under Climate Pressure

**Live site:** https://gautamik01.github.io/parks-under-pressure/

Measuring how often each park's signature climate hazard now goes beyond its own 1981-2005 normal, and mapping where within each park that pressure is building.

MUSA 5500 Geospatial Data Science in Python · University of Pennsylvania · Fall 2026
Gautami Kasat

## Parks and hazards

| Park | Signature hazard | Season | Measured with |
|---|---|---|---|
| Yosemite | Fire danger | May-Oct | Energy Release Component (gridMET) |
| Zion | Extreme monsoon rain (flash flood trigger) | Jul-Sep | Daily precipitation (gridMET) |
| Grand Canyon | Extreme heat | Jun-Aug | Daily maximum temperature (gridMET) |
| Great Smoky Mountains | Extreme rain | All year | Daily precipitation (gridMET) |
| Acadia | Coastal flooding | All year | Bar Harbor tide gauge (NOAA) |

## Method in brief

1. **Local normal:** for every 4 km cell, the 95th percentile of its own 1981-2005 days sets the cutoff for an extreme day.
2. **Times normal:** extreme days in each 5-year window (2006-10, 2011-15, 2016-20, 2021-25) divided by the 1981-2005 average.
3. **Trend:** Mann-Kendall test and Sen's slope on 45 years of yearly counts, with a false discovery rate correction (Benjamini-Hochberg) across all cells.
4. **Where:** hotspots (at least 2× normal in 2021-25 and a significant rise) and KMeans (k = 3) to find each park's highest-pressure zone.
5. **Acadia:** days above NOAA's flood levels at Bar Harbor, Kendall's tau and Theil-Sen for the trend, and a bathtub model on elevation for the land each flood level reaches.

The full method is on the site's How it works and Methods pages.

## Data

- **Climate:** gridMET, through Google Earth Engine
- **Elevation:** USGS 3DEP, through Google Earth Engine
- **Coastal water levels and flood thresholds:** NOAA CO-OPS, Bar Harbor station 8413320
- **Park boundaries:** National Park Service
- **State boundaries:** US Census
- **Peaks, lakes, rivers and viewpoints:** OpenStreetMap contributors, through OSMnx

## Repository

| Path | What it holds |
|---|---|
| Numbered notebooks (01-03) | Data collection and analysis, run in order |
| `data/` | Processed outputs: yearly counts, trends, pixel types, 250 m elevation, Acadia flood tables |
| `data/web/` | Lightweight layers the website reads |
| `index.qmd` | Home page with the map of the five parks |
| `site/` | Park pages, How it works, Explore, Data and Methods, plus the Python that draws them |
| `docs/` | The rendered website served by GitHub Pages |

## Reproduce

1. `pip install -r requirements.txt`
2. Install [Quarto](https://quarto.org/).
3. Sign in to Earth Engine (`earthengine authenticate`) with your own Google Cloud project.
4. Run the notebooks in order with Restart & Run All.
5. For the basemap, save your own CARTO key in `carto_key.txt` at the top of the repo. This file is not committed.
6. Run `quarto render`. The site is written to `docs/`.

## AI use

I used Claude (Anthropic) as a coding assistant for writing and debugging Python and for drafting site text. The research design, the choice of parks and hazards, the methodology research and the interpretation of results are my own.