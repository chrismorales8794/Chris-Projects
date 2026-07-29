"""
Phase 9 - the spatial view. This takes the per business health scores from
Phase 7 and rolls them up to the zip code level, then paints each zip on an
interactive choropleth so you can see where the healthier and shakier pockets of
business are.

Why zip level and not the individual businesses? We have about 2,600 scored
businesses, and dropping 2,600 dots on a map is mostly noise. They pile up on top
of each other in the dense parts of town and you cannot read any pattern out of
it. Averaging the score up to the zip answers the question this map is actually
for, which is "which parts of the area are doing better or worse," and it does it
in a way you can take in at a glance.

A note on scope. This data set is really a Santa Barbara area sample, not a
statewide one. The Phase 4 EDA made that clear: the businesses cluster in Santa
Barbara, Goleta, Isla Vista, and Carpinteria, with only a scatter of stray rows
elsewhere in the state. So this is framed and titled as a Santa Barbara area map,
which is what the data honestly supports.

One more judgment call. A choropleth colors a whole zip polygon by its average,
so a zip with only one or two businesses would paint a single owner's score
across an entire neighborhood, which reads as more certain than it is. To keep
the map honest we only draw zips with at least MIN_BUSINESSES businesses in them.
That drops a handful of thin, mostly out of area zips (one or two businesses each)
and keeps the dozen or so zips that make up almost all of the sample. The count
behind each zip is in the tooltip so you can see how much is standing behind the
color.

The zip boundaries come from the Census cartographic boundary files (the
generalized version of TIGER/Line, which is lighter and cleaner for a web map
than the full resolution shapefile):
  https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip
"""

import os
import zipfile

import geopandas as gpd
import pandas as pd
import requests
import folium

PROCESSED_DIR = "data/processed"
OUTPUTS_DIR = "outputs"
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
SHAPEFILE_DIR = os.path.join("data", "raw", "tiger")

SCORES_PATH = os.path.join(OUTPUTS_DIR, "health_scores.csv")
MAP_PATH = os.path.join(FIGURES_DIR, "health_score_map.html")

# Census cartographic boundary ZCTAs, 2020 vintage (zip codes get redrawn with
# each decennial census, so the 2020 file is the current one). This is the
# nationwide file, we filter it down to the zips we actually have.
SHAPEFILE_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
SHAPEFILE_ZIP = os.path.join(SHAPEFILE_DIR, "cb_2020_us_zcta520_500k.zip")
SHAPEFILE_PATH = os.path.join(SHAPEFILE_DIR, "cb_2020_us_zcta520_500k.shp")

# the zip code column in the Census shapefile
SHAPEFILE_ZIP_COL = "ZCTA5CE20"

# only map zips with at least this many businesses, see the note up top on why
MIN_BUSINESSES = 5

# five color buckets, green for high scores down to red for low, per the spec
N_BUCKETS = 5

# fallback view if for some reason we cannot fit to the mapped zips, this is
# downtown Santa Barbara
SANTA_BARBARA_CENTER = [34.42, -119.70]


def download_shapefile():
    """
    Grab the Census ZCTA shapefile if we do not already have it unzipped locally.
    It is a big nationwide file so this only runs once, after that the shp is
    cached under data/raw and we skip straight past. Lives in data/raw because
    like the raw Yelp files it is external source data we do not commit.
    """
    if os.path.exists(SHAPEFILE_PATH):
        print(f"Shapefile already present at {SHAPEFILE_PATH}")
        return

    os.makedirs(SHAPEFILE_DIR, exist_ok=True)
    print("Downloading Census ZCTA shapefile (about 66 MB, one time)...")
    response = requests.get(SHAPEFILE_URL, timeout=300)
    response.raise_for_status()
    with open(SHAPEFILE_ZIP, "wb") as f:
        f.write(response.content)

    with zipfile.ZipFile(SHAPEFILE_ZIP) as archive:
        archive.extractall(SHAPEFILE_DIR)
    print(f"  done, extracted to {SHAPEFILE_DIR}")


def aggregate_scores_by_zip():
    """
    Roll the per business scores up to the zip. For each zip we keep the average
    health score (the number the color is based on), how many businesses are
    behind that average, and the median household income, which rides along in
    the tooltip as plain context. Income is descriptive only here, the Phase 8
    notebook already showed it has next to no relationship with the score, so it
    is not driving anything, it is just there to round out the picture.

    postal_code is read as a string on purpose, a zip is an identifier and we
    join it against the shapefile's zip text, not do math on it.
    """
    scores = pd.read_csv(SCORES_PATH, dtype={"postal_code": str})

    by_zip = scores.groupby("postal_code").agg(
        avg_health_score=("health_score", "mean"),
        n_businesses=("business_id", "size"),
        median_income=("median_income", "median"),
    ).reset_index()
    by_zip = by_zip.rename(columns={"postal_code": "zip"})
    by_zip["avg_health_score"] = by_zip["avg_health_score"].round(1)

    total_zips = len(by_zip)
    kept = by_zip[by_zip["n_businesses"] >= MIN_BUSINESSES].copy()
    dropped = total_zips - len(kept)
    print(f"Aggregated to {total_zips} zips, kept {len(kept)} with at least "
          f"{MIN_BUSINESSES} businesses, set aside {dropped} thin ones")
    return kept


def format_tooltip_columns(zip_scores):
    """
    The tooltip shows raw property values as is, so we pre format the numbers into
    the strings we want people to read: score to one decimal, income with a dollar
    sign and thousands commas, or a plain "Not available" for the few zips the
    Census had no income for.
    """
    zip_scores = zip_scores.copy()
    zip_scores["score_display"] = zip_scores["avg_health_score"].map(lambda v: f"{v:.1f}")
    zip_scores["income_display"] = zip_scores["median_income"].map(
        lambda v: "Not available" if pd.isna(v) else f"${v:,.0f}"
    )
    return zip_scores


def load_zip_geometries(wanted_zips):
    """
    Read the shapefile and keep just the zips we are mapping. Reading the whole
    nationwide file and then filtering is fine, it is a one shot load. We rename
    the zip column to a plain "zip" so it lines up with the score table, and
    reproject to WGS84 (lat lon) which is what Folium expects to draw.
    """
    print("Loading zip geometries...")
    geo = gpd.read_file(SHAPEFILE_PATH)
    geo = geo[[SHAPEFILE_ZIP_COL, "geometry"]].rename(columns={SHAPEFILE_ZIP_COL: "zip"})
    geo = geo[geo["zip"].isin(wanted_zips)]
    geo = geo.to_crs(epsg=4326)

    found = set(geo["zip"])
    missing = sorted(set(wanted_zips) - found)
    if missing:
        print(f"  heads up: {len(missing)} zip(s) had no boundary in the shapefile "
              f"and will not be drawn: {missing}")
    print(f"  matched {len(found)} zip boundaries")
    return geo


def compute_buckets(values):
    """
    Work out the five color bucket edges. We cut on quantiles rather than even
    width slices because the zip averages all sit in a fairly narrow band, so
    even width buckets would wash almost everything into the same shade. Quantile
    cuts (the standard choropleth classification) spread the color across the
    range so the spatial differences actually show up. If rounding collapses two
    edges together we fall back to even width so we still get clean breaks.
    """
    quantiles = [i / N_BUCKETS for i in range(N_BUCKETS + 1)]
    edges = [round(values.quantile(q), 1) for q in quantiles]

    if len(set(edges)) != len(edges):
        low, high = values.min(), values.max()
        step = (high - low) / N_BUCKETS
        edges = [round(low + step * i, 1) for i in range(N_BUCKETS + 1)]
    return edges


def add_title(folium_map):
    """Drop a plain title banner on the map so it is clear what it is at a glance."""
    title_html = """
        <div style="position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
                    z-index: 9999; background: white; padding: 8px 16px; border-radius: 6px;
                    box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-family: sans-serif;
                    font-size: 16px; font-weight: 600; color: #333;">
            Santa Barbara Area Business Health Score by Zip Code
        </div>
    """
    folium_map.get_root().html.add_child(folium.Element(title_html))


def build_map(geo):
    """
    Put the choropleth together. The color scale is green for the healthier zips
    down to red for the weaker ones (RdYlGn), split into five buckets. The tooltip
    on each zip gives the zip code, its average health score, how many businesses
    that average is built on, and the median household income for context. We fit
    the initial view to the zips being drawn so it opens framed on the Santa
    Barbara area instead of the whole state.
    """
    folium_map = folium.Map(
        location=SANTA_BARBARA_CENTER,
        zoom_start=11,
        tiles="cartodbpositron",
    )

    bins = compute_buckets(geo["avg_health_score"])

    choropleth = folium.Choropleth(
        geo_data=geo,
        data=geo,
        columns=["zip", "avg_health_score"],
        key_on="feature.properties.zip",
        fill_color="RdYlGn",
        fill_opacity=0.75,
        line_opacity=0.3,
        line_color="white",
        bins=bins,
        legend_name="Average business health score (green = higher)",
        nan_fill_color="lightgray",
        highlight=True,
    ).add_to(folium_map)

    folium.GeoJsonTooltip(
        fields=["zip", "score_display", "n_businesses", "income_display"],
        aliases=["Zip code:", "Avg health score:", "Businesses:", "Median household income:"],
        sticky=True,
    ).add_to(choropleth.geojson)

    add_title(folium_map)

    # open framed on the zips we are actually drawing. total_bounds comes back as
    # west, south, east, north, and Folium wants [[south, west], [north, east]]
    west, south, east, north = geo.total_bounds
    folium_map.fit_bounds([[south, west], [north, east]])
    return folium_map


def main():
    download_shapefile()

    zip_scores = aggregate_scores_by_zip()
    zip_scores = format_tooltip_columns(zip_scores)

    geo = load_zip_geometries(set(zip_scores["zip"]))
    geo = geo.merge(zip_scores, on="zip", how="left")

    folium_map = build_map(geo)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    folium_map.save(MAP_PATH)

    print(f"\nMapped {len(geo)} zips, scores {geo['avg_health_score'].min():.1f} "
          f"to {geo['avg_health_score'].max():.1f}")
    print(f"Wrote {MAP_PATH}")


if __name__ == "__main__":
    main()
