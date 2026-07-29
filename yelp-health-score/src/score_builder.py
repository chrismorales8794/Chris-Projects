"""
Phase 7 - the main output script. Everything the earlier phases produced comes
together here into one Business Health Score per business.

The score is a weighted blend of three things, each pointing at a different kind
of signal:
  - Sentiment (40%): how people are talking about the business lately, from the
    VADER recent_sentiment we built in Phase 5. This is the heaviest weight
    because recent word of mouth is the earliest warning sign, it moves before
    the star rating does.
  - Momentum (35%): are people actually showing up more or less than they were,
    measured off the quarterly checkin counts. A place can still read fine on
    reviews while foot traffic quietly drains away, so this catches that.
  - Category benchmark (25%): how the business stacks up against the typical
    star rating for its category on its own block, the same neighbor baseline
    the Phase 3 business_benchmarks.sql query defines. Lightest weight because
    stars are slow moving and backward looking.

Each component is normalized to 0-100 on its own before we blend them, so no one
raw scale (sentiment runs -1 to 1, momentum is a percent, benchmark is a percent)
drowns out the others. Then we bucket the final number into three plain tiers so
a business owner can see where they land without reading a decimal.

A note on why the benchmark math lives in pandas here instead of running the SQL:
this script is the CSV pipeline's endpoint and does not assume a live MySQL
connection, so it recreates the same category + zip median logic in pandas. The
SQL version in sql/business_benchmarks.sql is the reference for how it works, this
is the runnable copy.
"""

import os

import numpy as np
import pandas as pd

PROCESSED_DIR = "data/processed"
OUTPUTS_DIR = "outputs"

BUSINESS_PATH = os.path.join(PROCESSED_DIR, "business_clean.csv")
SENTIMENT_PATH = os.path.join(PROCESSED_DIR, "business_sentiment.csv")
CLUSTERS_PATH = os.path.join(PROCESSED_DIR, "business_clusters.csv")
CHECKIN_QUARTERLY_PATH = os.path.join(PROCESSED_DIR, "checkin_quarterly.csv")
OUTPUT_PATH = os.path.join(OUTPUTS_DIR, "health_scores.csv")

# component weights, these sum to 1.0 and are the knobs that define the score
SENTIMENT_WEIGHT = 0.40
MOMENTUM_WEIGHT = 0.35
BENCHMARK_WEIGHT = 0.25

# tier cutoffs on the final 0-100 score
AT_RISK_CEILING = 40   # below this is At Risk
STABLE_FLOOR = 65      # above this is Stable, everything in between is Watch


def load_inputs():
    """
    Pulls the four upstream files this phase joins together. business_clean is
    the spine (one row per business we care about) and everything else gets
    merged onto it. business_id is forced to string everywhere so the joins line
    up, and postal_code too since we group on it for the benchmark and a zip is
    an identifier, not a number to do math on.
    """
    business = pd.read_csv(
        BUSINESS_PATH,
        dtype={"business_id": str, "postal_code": str},
    )
    sentiment = pd.read_csv(SENTIMENT_PATH, dtype={"business_id": str})
    clusters = pd.read_csv(CLUSTERS_PATH, dtype={"business_id": str})

    print(f"Loaded {len(business)} businesses, "
          f"{len(sentiment)} sentiment rows, {len(clusters)} cluster rows")
    return business, sentiment, clusters


def normalize_0_100(series):
    """
    Min-max scale a series onto 0-100. If every value is identical there is no
    spread to scale, so we hand back a flat 50 rather than divide by zero. That
    only happens in degenerate cases but it keeps the blend from blowing up.
    """
    low = series.min()
    high = series.max()
    if high == low:
        return pd.Series(50.0, index=series.index)
    return (series - low) / (high - low) * 100.0


def build_sentiment_component(business):
    """
    Sentiment score comes straight off recent_sentiment. About four in ten of
    our businesses have no reviews in the last 12 months, so recent_sentiment is
    null for them. Rather than drop those businesses entirely we fall back to
    their all time avg_sentiment, which every business has. The logic being: if
    we cannot see how they are doing lately, their overall track record is the
    best stand in we have. We print how many hit that fallback so the assumption
    is visible and not buried.
    """
    used_fallback = business["recent_sentiment"].isna() & business["avg_sentiment"].notna()
    sentiment_input = business["recent_sentiment"].fillna(business["avg_sentiment"])

    print(f"  sentiment: {int(used_fallback.sum())} businesses had no recent "
          f"sentiment, fell back to all time avg_sentiment")
    return normalize_0_100(sentiment_input)


def build_momentum_component(business):
    """
    Momentum is the percent change in checkin volume, most recent two quarters
    against the two quarters before that. We read the quarterly checkin file,
    keep only our in scope businesses, and figure out which four quarters are
    the tail end of the data. Like the sentiment windows in Phase 5, we anchor to
    the latest quarter actually present (early 2022) instead of today, otherwise
    every recent bucket would be empty.

    A business with no checkins in these quarters lands at 0 percent change,
    which reads as neutral, no signal either way. A business that went from zero
    checkins to some checkins gets treated as a strong positive rather than an
    undefined divide by zero. Everything is capped to +/-100 before normalizing
    so one business that tripled does not squash the rest of the scale.
    """
    quarterly = pd.read_csv(CHECKIN_QUARTERLY_PATH, dtype={"business_id": str})

    all_quarters = sorted(quarterly["checkin_quarter"].unique())
    recent_quarters = all_quarters[-2:]
    prior_quarters = all_quarters[-4:-2]
    print(f"  momentum windows -> prior: {prior_quarters}, recent: {recent_quarters}")

    in_scope = quarterly[quarterly["business_id"].isin(set(business["business_id"]))]

    recent_sum = (in_scope[in_scope["checkin_quarter"].isin(recent_quarters)]
                  .groupby("business_id")["checkin_count"].sum())
    prior_sum = (in_scope[in_scope["checkin_quarter"].isin(prior_quarters)]
                 .groupby("business_id")["checkin_count"].sum())

    # line the two windows up against the full business list, no checkins in a
    # window means zero, not missing
    momentum = pd.DataFrame(index=business["business_id"])
    momentum["recent"] = recent_sum
    momentum["prior"] = prior_sum
    momentum = momentum.fillna(0)

    pct_change = pd.Series(0.0, index=momentum.index)
    has_prior = momentum["prior"] > 0
    pct_change[has_prior] = (
        (momentum.loc[has_prior, "recent"] - momentum.loc[has_prior, "prior"])
        / momentum.loc[has_prior, "prior"] * 100.0
    )
    grew_from_zero = (momentum["prior"] == 0) & (momentum["recent"] > 0)
    pct_change[grew_from_zero] = 100.0
    pct_change = pct_change.clip(-100, 100)

    # bring it back to business row order so it slots straight into the frame
    pct_change = pct_change.reindex(business["business_id"]).reset_index(drop=True)
    return normalize_0_100(pct_change)


def build_benchmark_component(business):
    """
    Benchmark score asks how a business's stars compare to the median stars for
    its category on its own block (same primary_category and postal_code). This
    mirrors sql/business_benchmarks.sql, just done in pandas. Formula is
    (stars - neighbor median) / neighbor median * 100, clipped to +/-100.

    A business is included in its own group's median, so a place that is the only
    one of its kind on its block comes out at 0, right at its own benchmark, which
    is the honest read when there are no neighbors to compare against.
    """
    median_stars = (business.groupby(["primary_category", "postal_code"])["stars"]
                    .transform("median"))
    benchmark_pct = (business["stars"] - median_stars) / median_stars * 100.0
    benchmark_pct = benchmark_pct.clip(-100, 100)
    return normalize_0_100(benchmark_pct)


def assign_tier(score):
    """Bucket a final score into the three plain language tiers."""
    if score < AT_RISK_CEILING:
        return "At Risk"
    if score > STABLE_FLOOR:
        return "Stable"
    return "Watch"


def build_scores(business, sentiment, clusters):
    """
    Joins the pieces together and does the actual scoring. Sentiment and cluster
    labels merge on in a left join so the business spine stays intact even if
    something is missing downstream. The three components each get normalized to
    0-100, blended by their weights, and rounded off, then bucketed into tiers.
    """
    df = business.merge(sentiment, on="business_id", how="left", suffixes=("", "_sent"))
    df = df.merge(clusters, on="business_id", how="left")

    print("Building score components...")
    df["sentiment_score"] = build_sentiment_component(df).round(2)
    df["momentum_score"] = build_momentum_component(df).round(2)
    df["benchmark_score"] = build_benchmark_component(df).round(2)

    df["health_score"] = (
        df["sentiment_score"] * SENTIMENT_WEIGHT
        + df["momentum_score"] * MOMENTUM_WEIGHT
        + df["benchmark_score"] * BENCHMARK_WEIGHT
    ).round(2)

    df["health_tier"] = df["health_score"].apply(assign_tier)
    return df


def select_output_columns(df):
    """
    Trims the working frame down to the columns the deliverable and the two
    phases after this one actually use. Phase 8 needs name, city, category, score
    and tier for its tables, and Phase 9 needs zip, score and income for the map,
    so all of that stays. The component scores stay too so the final number is
    auditable and not just a black box.
    """
    columns = [
        "business_id",
        "name",
        "city",
        "postal_code",
        "primary_category",
        "latitude",
        "longitude",
        "stars",
        "review_count",
        "median_income",
        "recent_sentiment",
        "sentiment_score",
        "momentum_score",
        "benchmark_score",
        "health_score",
        "health_tier",
        "cluster_id",
        "cluster_name",
    ]
    return df[columns]


def print_summary(df):
    """
    Readout so the run is obviously sensible: how the businesses split across the
    three tiers, and the average score by category to spot any category that is
    systematically stronger or weaker.
    """
    print("\nSummary:")
    print(f"  scored {len(df)} businesses")

    print("\n  businesses by health tier:")
    tier_order = ["At Risk", "Watch", "Stable"]
    tier_counts = df["health_tier"].value_counts()
    for tier in tier_order:
        count = int(tier_counts.get(tier, 0))
        share = count / len(df) * 100
        print(f"    {tier:<8} {count:>5}  ({share:4.1f}%)")

    print("\n  average health score by category:")
    by_category = (df.groupby("primary_category")["health_score"]
                   .agg(["mean", "size"])
                   .sort_values("mean", ascending=False))
    for category, row in by_category.iterrows():
        print(f"    {category:<12} {row['mean']:5.1f}   (n={int(row['size'])})")

    print(f"\n  wrote {OUTPUT_PATH}")


def main():
    business, sentiment, clusters = load_inputs()
    scored = build_scores(business, sentiment, clusters)
    output = select_output_columns(scored)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print_summary(output)


if __name__ == "__main__":
    main()
