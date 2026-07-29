"""
Phase 2 - takes the raw business.csv from Phase 1 and narrows it down to
the businesses this project actually cares about: CA storefronts in a
handful of retail and food categories, with the location and rating data
we need to build a score later on. Also tags each business with a
simplified category and a zip code income figure from the Census API.
"""

import os

import pandas as pd
import requests
from dotenv import load_dotenv

PROCESSED_DIR = "data/processed"
IN_PATH = os.path.join(PROCESSED_DIR, "business.csv")
OUT_PATH = os.path.join(PROCESSED_DIR, "business_clean.csv")

# categories worth keeping for this project, matched as substrings against
# the raw categories string (case insensitive since Yelp is not fully
# consistent about capitalization)
CATEGORY_KEYWORDS = [
    "Restaurant", "Food", "Cafe", "Coffee", "Bar", "Retail",
    "Shop", "Store", "Bakery", "Deli", "Market",
]

# ACS 5-year estimate vintage to pull median household income from. Bump
# this as new years become available.
CENSUS_YEAR = "2022"


def filter_to_scope(business_df):
    """
    Narrows the full national dataset down to CA businesses in the
    categories this project is built around, and drops anything missing
    the location or rating fields the rest of the pipeline depends on.
    """
    before_shape = business_df.shape

    category_pattern = "|".join(CATEGORY_KEYWORDS)
    in_ca = business_df["state"] == "CA"
    in_scope_category = business_df["categories"].str.contains(
        category_pattern, case=False, na=False
    )

    filtered_df = business_df[in_ca & in_scope_category].copy()
    filtered_df = filtered_df.dropna(subset=["latitude", "longitude", "stars", "review_count"])

    print(f"Filtering to CA + scoped categories... done ({before_shape} -> {filtered_df.shape})")
    return filtered_df


def assign_primary_category(categories):
    """
    Collapses the messy Yelp categories string into one simple label. Order
    matters here, a coffee shop that also has "Bar" somewhere in its category
    list should still land as Coffee Shop, not Bar, so we check in the
    priority order from most specific to least.
    """
    categories_lower = categories.lower()

    if "coffee" in categories_lower or "cafe" in categories_lower:
        return "Coffee Shop"
    if "bar" in categories_lower:
        return "Bar"
    if "bakery" in categories_lower:
        return "Bakery"
    if "restaurant" in categories_lower or "food" in categories_lower or "deli" in categories_lower:
        return "Restaurant"
    if "retail" in categories_lower or "shop" in categories_lower or "store" in categories_lower or "market" in categories_lower:
        return "Retail"
    return "Other"


def fetch_census_income():
    """
    Pulls median household income (variable B19013_001E) for every zip
    code tabulation area in the country from the Census ACS 5-year API.
    It is simpler to grab the whole country in one call and merge on
    postal_code afterward than to fight with the API's geography filters
    to get just California back.
    """
    api_key = os.getenv("CENSUS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "CENSUS_API_KEY is not set. Add it to a .env file in the project "
            "root (CENSUS_API_KEY=your_key_here). Free keys are available at "
            "https://api.census.gov/data/key_signup.html"
        )

    url = (
        f"https://api.census.gov/data/{CENSUS_YEAR}/acs/acs5"
        "?get=B19013_001E"
        "&for=zip%20code%20tabulation%20area:*"
        f"&key={api_key}"
    )

    print(f"Pulling Census median household income ({CENSUS_YEAR} ACS 5-year)...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    header, *data_rows = response.json()
    income_df = pd.DataFrame(data_rows, columns=header)
    income_df = income_df.rename(columns={
        "B19013_001E": "median_income",
        "zip code tabulation area": "postal_code",
    })

    income_df["median_income"] = pd.to_numeric(income_df["median_income"], errors="coerce")
    # the Census Bureau uses -666666666 as a "not available" sentinel value
    income_df.loc[income_df["median_income"] < 0, "median_income"] = pd.NA

    print(f"Pulling Census median household income... done ({len(income_df)} zip codes)")
    return income_df[["postal_code", "median_income"]]


def add_income(business_df):
    """
    Joins median household income onto each business by zip code. Zips
    that do not show up in the Census response (there are a handful of
    Yelp zip codes that are typos or too new to be in the ACS data) just
    get left with a null income instead of getting dropped.
    """
    income_df = fetch_census_income()
    merged_df = business_df.merge(income_df, on="postal_code", how="left")

    unmatched = merged_df["median_income"].isna().sum()
    print(f"Joining income data... done ({unmatched} businesses with no zip match)")
    return merged_df


def main():
    load_dotenv()

    print("Loading business.csv...")
    business_df = pd.read_csv(IN_PATH, dtype={"postal_code": str})
    print(f"Loading business.csv... done ({len(business_df)} rows)")

    clean_df = filter_to_scope(business_df)
    clean_df["primary_category"] = clean_df["categories"].apply(assign_primary_category)
    clean_df = add_income(clean_df)

    clean_df.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH} ({clean_df.shape[0]} rows, {clean_df.shape[1]} columns)")


if __name__ == "__main__":
    main()
