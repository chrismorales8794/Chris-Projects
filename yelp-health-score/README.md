# Yelp Business Health Score

This project takes the Yelp Open Dataset and builds a single "health score" for each
small business, so you can see at a glance which ones are doing well and which ones
are quietly slipping, and why. The idea came from a simple frustration with star
ratings: a flat 4.0 tells you almost nothing on its own. A 4.0 coffee shop in a zip
where everyone else is a 4.5 is actually underperforming its neighbors, and a 4.0
that used to be a 3.5 is a business on the way up. A single average hides all of that.
So I wanted a score that looks at a business relative to its peers, factors in whether
the mood in recent reviews is improving or getting worse, and watches whether foot
traffic is trending up or down.

I built it as a portfolio piece to work through a full analytics pipeline end to end:
loading a few gigabytes of raw JSON, cleaning it, staging it in SQL, doing the EDA,
running sentiment analysis and clustering, building the composite score, and finishing
with an interactive map.

## A note on scope

The dataset advertises itself as a slice of businesses across the US, and this project
filters to California. But once I got into the EDA it was clear the California rows are
overwhelmingly a **Santa Barbara area** sample: Santa Barbara, Goleta, Isla Vista, and
Carpinteria, with only a scatter of stray rows elsewhere in the state. So I framed the
conclusions and the map around Santa Barbara rather than pretending this is a statewide
view. It is a smaller, honest scope, and the method would carry over to any region with
denser coverage.

## What the health score measures

Every business ends up with a `health_score` from 0 to 100 and a `health_tier` label.
The score is a weighted blend of three components, and each component is normalized to
0 to 100 before they get combined so no single piece dominates just because of its raw
units.

**Sentiment (40%).** The average VADER compound score of the business's reviews from
the most recent year of data. This is the biggest slice because how customers are
talking about a place right now is the strongest live signal of its health. For the
businesses that had no reviews in that recent window, this falls back to their
all-time average sentiment so they are not unfairly zeroed out.

**Momentum (35%).** The percent change in check-in volume, comparing the two most
recent quarters to the two quarters before that. This is the trend piece: is foot
traffic growing or shrinking? It is capped at plus or minus 100 percent so a business
that went from 1 check-in to 20 does not blow out the whole scale.

**Category benchmark (25%).** How the business's star rating compares to the median
stars for its own category in its own zip code. The formula is
`((stars - category_zip_median) / category_zip_median) * 100`, clipped to plus or minus
100. This is the peer-relative piece, and it is why a 4.0 can be good in one
neighborhood and mediocre in another.

The final formula is:

```
health_score = (sentiment_score * 0.40) + (momentum_score * 0.35) + (benchmark_score * 0.25)
```

And the tiers:

| Tier | Score |
|---|---|
| At Risk | below 40 |
| Watch | 40 to 65 |
| Stable | above 65 |

I kept all three component scores in the final output file too, not just the blended
number, so you can always see *why* a business landed where it did instead of having to
trust a black box.

## What I found

- **The score is not just a proxy for a wealthy neighborhood.** The correlation between
  a business's health score and its zip's median household income came out to about
  -0.03, which is essentially zero. That was the result I was hoping for. It means the
  score is measuring the business itself, not how rich the area around it is.
- **Sentiment and star ratings mostly agree, but not completely.** Average sentiment
  and stars correlate around 0.86. Strong, but the gap is the interesting part, because
  it means the review text is carrying signal that the star number alone misses.
- **The lowest scorers are national chains, the highest are local spots.** The bottom of
  the list is full of CVS, Subway, 7-Eleven, and Jack in the Box locations. The top is
  local Santa Barbara restaurants and wine spots. Chains get judged against local
  independents in the same category and zip, and they tend to lose that comparison.
- **Most of the spread is within categories, not between them.** Restaurants, bars,
  coffee shops, and retail all have very similar median scores. The real variation is
  business to business inside each category, which is exactly what a peer-relative score
  is built to surface.
- **The data ends in early 2022.** The most recent reviews and check-ins stop around
  January 2022, so everywhere the pipeline needed a "recent" window I anchored it to the
  latest date in the data rather than to today. Otherwise "the last 12 months" would have
  been empty.

The final run scored **2,623 businesses**: about 5 percent At Risk, 49 percent Watch,
and 46 percent Stable, with scores ranging from roughly 6 to 96 and a mean around 63.

## How to set it up and run it

You need Python 3 and a bit of disk space, since the raw review file is a few gigabytes.

**1. Install the dependencies.**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Get the raw data.** See the reproducibility note below for where the files go.

**3. Add a Census API key.** Create a `.env` file in the project root:

```
CENSUS_API_KEY=your_key_here
```

**4. Run the pipeline in order.** Each step depends on the output of the one before it.

```bash
# Phase 1: read the raw JSON into CSVs
python src/load_data.py

# Phase 2: filter to scope, build primary_category, join Census income
python src/clean_business.py

# Phase 5: VADER-score the reviews and roll them up per business
python src/sentiment_pipeline.py

# Phase 7: join everything and build the final health score
python src/score_builder.py

# Phase 9: build the Santa Barbara area choropleth map
python src/map_builder.py
```

The notebooks are meant to be run in between and read in order:

```
notebooks/01_eda.ipynb          # after Phase 2
notebooks/02_sentiment.ipynb    # after Phase 5
notebooks/03_clustering.ipynb   # after Phase 5, before Phase 7
notebooks/04_scoring.ipynb      # after Phase 7
```

The clustering notebook (Phase 6) writes out the cluster labels that the scoring step
reads, so run it before `score_builder.py`.

**5. Open the results.**

- `outputs/health_scores.csv` is the main deliverable, one row per business with the
  score, tier, cluster, and all three component scores.
- `outputs/figures/health_score_map.html` is the interactive map. Open it in a browser.

### The SQL layer

The files in `sql/` are the staging and analysis layer for local MySQL.
`schema.sql` creates the `businesses`, `reviews_staging`, and `checkin_staging` tables;
`business_benchmarks.sql` computes median stars and review count per category and zip
using a `ROW_NUMBER` window (MySQL has no native median function); and
`checkin_trends.sql` builds eight quarters of check-ins per business off a date spine so
every business has a row for every quarter, even the empty ones. To run them, create a
database, load the schema, bring in the processed CSVs, and then run the query files
against your local server:

```bash
mysql -u root -p -e "CREATE DATABASE yelp_health;"
mysql -u root -p yelp_health < sql/schema.sql
# load the CSVs from data/processed/ into the three tables, then:
mysql -u root -p yelp_health < sql/business_benchmarks.sql
mysql -u root -p yelp_health < sql/checkin_trends.sql
```

The Python pipeline mirrors the benchmark and trend logic in pandas, so you can produce
the final `health_scores.csv` without standing up the database. But the SQL is the real
version of those aggregations, and it is where the window-function and date-spine work
lives.

## Reproducibility

The raw Yelp files are too large to commit, so they are gitignored and you need to
download them yourself.

**Yelp Open Dataset.** Grab it from Kaggle (search for the "Yelp Dataset"). You need
three of the JSON files. Put them here exactly:

```
data/raw/business.json
data/raw/review.json
data/raw/checkin.json
```

**Census API key.** The cleaning step pulls median household income by zip from the
Census ACS 5-year API. Request a free key at
https://api.census.gov/data/key_signup.html and drop it in `.env` as `CENSUS_API_KEY`.

**Zip boundaries for the map.** `map_builder.py` downloads the Census cartographic
boundary ZCTA shapefile automatically on first run and caches it under
`data/raw/tiger/`. If you would rather grab it by hand, it is here:
https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip

## Tools and libraries

- **Python** for the whole pipeline
- **pandas / numpy** for the ETL and all the number crunching
- **NLTK (VADER)** for review sentiment scoring
- **scikit-learn** for StandardScaler and the K-means clustering
- **SQL / MySQL** (via SQLAlchemy + PyMySQL) for the staging schema and benchmark queries
- **GeoPandas + Folium** for the zip-level choropleth
- **matplotlib / seaborn** for the notebook charts
- **requests + python-dotenv** for the Census API pull and key handling
- **Jupyter** for the four analysis notebooks

## Project layout

```
yelp-health-score/
  data/
    raw/          raw Yelp JSON and the cached zip shapefile (gitignored)
    processed/    cleaned CSVs produced by the pipeline
  notebooks/      01 EDA, 02 sentiment, 03 clustering, 04 scoring
  sql/            schema and benchmark / trend queries
  src/            load_data, clean_business, sentiment_pipeline, score_builder, map_builder
  outputs/
    health_scores.csv     the main output
    figures/              the interactive map
```
