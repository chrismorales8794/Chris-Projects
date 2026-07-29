"""
Phase 5 - scores every review for our in-scope businesses with VADER and rolls
the results up to one sentiment profile per business. The idea is that star
ratings only tell you the average, but the words people use tell you which way
things are trending, so we pull a compound sentiment score off each review and
then look at how recent reviews compare to older ones.

Two files come out of this:
  - business_sentiment.csv is the real deliverable, one row per business with the
    aggregated sentiment features Phase 6 (clustering) and Phase 7 (scoring) need.
  - review_sentiment.csv is a helper. It keeps the per review compound score next
    to the review text so the Phase 5 notebook can do word frequency on high vs
    low sentiment reviews without having to re-stream and re-score the full 4.6GB
    review.csv. Same reasoning as the checkin_quarterly.csv helper from Phase 1:
    compute the expensive thing once, save the granular version for downstream use.

Note on "recent": the Yelp Open Dataset stops in early 2022, so anchoring the
12 month windows to today's date would leave every recent bucket empty. Instead
we anchor to the latest review date actually present in the data, the same way
the Phase 3 checkin trend query anchors its date spine to MAX(checkin_quarter)
rather than CURRENT_DATE.
"""

import os

import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

PROCESSED_DIR = "data/processed"
REVIEW_PATH = os.path.join(PROCESSED_DIR, "review.csv")
BUSINESS_PATH = os.path.join(PROCESSED_DIR, "business_clean.csv")
BUSINESS_OUT_PATH = os.path.join(PROCESSED_DIR, "business_sentiment.csv")
REVIEW_OUT_PATH = os.path.join(PROCESSED_DIR, "review_sentiment.csv")

# same chunk size Phase 1 used for reading review.json, review.csv is just as big
CHUNK_SIZE = 50000


def ensure_vader_lexicon():
    """
    VADER needs its lexicon file downloaded once before it can score anything.
    We look for it first and only reach out to the network if it is missing, so
    repeat runs do not depend on being online.
    """
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        print("Downloading VADER lexicon (first run only)...")
        nltk.download("vader_lexicon")


def load_business_ids():
    """
    Reads just the business_id column out of the cleaned business file. This is
    the scope filter: any review whose business is not in this set gets skipped,
    which is what keeps us from scoring the whole national dataset.
    """
    business_df = pd.read_csv(BUSINESS_PATH, usecols=["business_id"], dtype={"business_id": str})
    return set(business_df["business_id"])


def write_matched_reviews(matched_chunk, first_write):
    """
    Appends the scored reviews for one chunk to review_sentiment.csv. First write
    lays down the header, the rest append, same pattern as load_data.py.
    """
    write_mode = "w" if first_write else "a"
    matched_chunk.to_csv(REVIEW_OUT_PATH, index=False, mode=write_mode, header=first_write)


def score_reviews_streaming(business_ids):
    """
    Streams review.csv one chunk at a time so we never hold the whole file in
    memory. For each chunk we keep only the reviews belonging to our scoped
    businesses, run VADER on the text, and save the compound score. The scored
    reviews get written straight out to review_sentiment.csv, and a lightweight
    copy (no text, just id / date / score) is collected for the aggregation step.
    """
    analyzer = SentimentIntensityAnalyzer()

    kept_frames = []
    first_write = True
    total_scanned = 0
    total_matched = 0

    print("Scoring reviews with VADER...")
    reader = pd.read_csv(
        REVIEW_PATH,
        usecols=["business_id", "date", "text"],
        dtype={"business_id": str},
        chunksize=CHUNK_SIZE,
    )

    for i, chunk in enumerate(reader):
        total_scanned += len(chunk)

        matched = chunk[chunk["business_id"].isin(business_ids)].copy()
        if not matched.empty:
            # a handful of reviews come through with an empty or non string text
            # field, treat those as neutral rather than letting VADER choke on them
            matched["sentiment_score"] = [
                analyzer.polarity_scores(text if isinstance(text, str) else "")["compound"]
                for text in matched["text"]
            ]

            write_matched_reviews(
                matched[["business_id", "date", "sentiment_score", "text"]], first_write
            )
            first_write = False

            kept_frames.append(matched[["business_id", "date", "sentiment_score"]])
            total_matched += len(matched)

        # roughly every million rows is a reasonable heartbeat on a file this size
        if (i + 1) % 20 == 0:
            print(f"  scanned {total_scanned:,} reviews, matched {total_matched:,} so far")

    print(f"Scoring reviews with VADER... done "
          f"({total_matched:,} matched of {total_scanned:,} scanned)")

    return pd.concat(kept_frames, ignore_index=True)


def aggregate_to_business(scored_reviews):
    """
    Collapses the per review scores down to one row per business. Along with the
    overall average we compute a recent average (last 12 months) and a trend that
    compares the last 12 months to the 12 months before that, so a business that
    is slipping shows up as a negative trend even if its all time average still
    looks fine.
    """
    scored_reviews = scored_reviews.copy()
    scored_reviews["date"] = pd.to_datetime(scored_reviews["date"], errors="coerce")

    # anchor the windows to the newest review we actually have, see the note at
    # the top of the file for why this is not just pd.Timestamp.now()
    reference_date = scored_reviews["date"].max()
    recent_cutoff = reference_date - pd.DateOffset(months=12)
    prior_cutoff = reference_date - pd.DateOffset(months=24)
    print(f"Anchoring recent window to latest review date: {reference_date.date()}")

    # all time average sentiment plus a count we carry along as a sanity check
    business_agg = scored_reviews.groupby("business_id").agg(
        avg_sentiment=("sentiment_score", "mean"),
        review_count=("sentiment_score", "size"),
    )

    recent = scored_reviews[scored_reviews["date"] > recent_cutoff]
    recent_sentiment = recent.groupby("business_id")["sentiment_score"].mean()

    prior = scored_reviews[
        (scored_reviews["date"] > prior_cutoff) & (scored_reviews["date"] <= recent_cutoff)
    ]
    prior_sentiment = prior.groupby("business_id")["sentiment_score"].mean()

    business_agg["recent_sentiment"] = recent_sentiment
    business_agg["sentiment_trend"] = recent_sentiment - prior_sentiment

    # round the sentiment columns so the CSV stays readable, VADER only really
    # carries four decimals of signal anyway
    for col in ["avg_sentiment", "recent_sentiment", "sentiment_trend"]:
        business_agg[col] = business_agg[col].round(4)

    business_agg = business_agg.reset_index()
    return business_agg[
        ["business_id", "avg_sentiment", "recent_sentiment", "sentiment_trend", "review_count"]
    ]


def print_summary(business_sentiment):
    """Quick readout so it is obvious the run did something sensible."""
    scored = len(business_sentiment)
    with_recent = business_sentiment["recent_sentiment"].notna().sum()
    with_trend = business_sentiment["sentiment_trend"].notna().sum()

    print("\nSummary:")
    print(f"  businesses with sentiment: {scored}")
    print(f"  of those, with a recent (last 12mo) score: {with_recent}")
    print(f"  of those, with a computable trend: {with_trend}")
    print(f"  mean avg_sentiment across businesses: {business_sentiment['avg_sentiment'].mean():.4f}")
    print(f"  wrote {BUSINESS_OUT_PATH}")
    print(f"  wrote {REVIEW_OUT_PATH} (per review scores for the notebook)")


def main():
    ensure_vader_lexicon()

    business_ids = load_business_ids()
    print(f"Loaded {len(business_ids)} scoped businesses to match reviews against")

    scored_reviews = score_reviews_streaming(business_ids)
    business_sentiment = aggregate_to_business(scored_reviews)

    business_sentiment.to_csv(BUSINESS_OUT_PATH, index=False)
    print_summary(business_sentiment)


if __name__ == "__main__":
    main()
