"""
Phase 1 - takes the raw Yelp Open Dataset files and turns them into CSVs
in data/processed so the rest of the project can just work with pandas
instead of parsing JSON lines every time. No filtering or cleaning
happens here, that is Phase 2's job.
"""

import os
import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
CHUNK_SIZE = 50000


def load_business():
    """
    business.json is small enough to just read straight into memory,
    it does not need the chunked treatment the other two files get.
    """
    in_path = os.path.join(RAW_DIR, "business.json")
    out_path = os.path.join(PROCESSED_DIR, "business.csv")

    print("Loading business.json...")
    business_df = pd.read_json(in_path, lines=True)
    business_df.to_csv(out_path, index=False)
    print(f"Loading business.json... done ({len(business_df)} rows)")

    return len(business_df)


def parse_checkin_dates(date_string):
    """
    The date field in checkin.json is one long string with every visit
    timestamp for that business separated by commas. All we actually
    need downstream is how many checkins there were and when the last
    one happened, so that is all we pull out here.
    """
    if not isinstance(date_string, str) or date_string.strip() == "":
        return 0, None

    timestamps = [ts.strip() for ts in date_string.split(",")]
    total_checkins = len(timestamps)
    latest_checkin = max(timestamps)

    return total_checkins, latest_checkin


def parse_checkin_quarters(business_id, date_string):
    """
    Breaks one business's comma separated checkin timestamps into a count of
    checkins per calendar quarter. Returns a list of (business_id,
    quarter_start, checkin_count) tuples, one per quarter that saw activity,
    where quarter_start is the first day of that quarter.

    Phase 1 first threw the individual timestamps away and kept only a total
    and a latest date, but the quarterly checkin trend query in Phase 3 and the
    momentum piece of the health score in Phase 7 both need checkin volume
    sliced by quarter. So we roll the timestamps up to quarters here and keep
    that next to the summary instead of losing it.
    """
    if not isinstance(date_string, str) or date_string.strip() == "":
        return []

    counts = {}
    for timestamp in date_string.split(","):
        timestamp = timestamp.strip()
        if not timestamp:
            continue
        # timestamps come in as "2020-03-13 21:10:56", and all we need to bucket
        # them is the year and month, so we slice those out instead of paying for
        # a full datetime parse across millions of checkins
        year = int(timestamp[0:4])
        month = int(timestamp[5:7])
        quarter_start_month = ((month - 1) // 3) * 3 + 1
        quarter_start = f"{year:04d}-{quarter_start_month:02d}-01"
        counts[quarter_start] = counts.get(quarter_start, 0) + 1

    return [(business_id, quarter_start, count) for quarter_start, count in counts.items()]


def write_chunk(chunk, out_path, chunk_index):
    write_mode = "w" if chunk_index == 0 else "a"
    write_header = chunk_index == 0
    chunk.to_csv(out_path, index=False, mode=write_mode, header=write_header)


def load_review():
    """
    review.json is huge, so this reads it 50000 rows at a time and
    writes each chunk out before pulling in the next one instead of
    trying to hold the whole file in memory.
    """
    in_path = os.path.join(RAW_DIR, "review.json")
    out_path = os.path.join(PROCESSED_DIR, "review.csv")

    print("Loading review.json...")
    total_rows = 0

    for i, chunk in enumerate(pd.read_json(in_path, lines=True, chunksize=CHUNK_SIZE)):
        write_chunk(chunk, out_path, i)
        total_rows += len(chunk)
        print(f"  chunk {i + 1}: wrote {len(chunk)} rows ({total_rows} total so far)")

    print(f"Loading review.json... done ({total_rows} rows)")
    return total_rows


def load_checkin():
    """
    Same chunked approach as review.json. Each chunk gets the date string
    turned into the total_checkins / latest_checkin summary that checkin.csv
    has always held, and on top of that the same timestamps get rolled up into
    a per business per quarter count that lands in checkin_quarterly.csv. The
    raw date column gets dropped from the summary once both are computed.

    We keep both because they answer different questions downstream: the
    summary feeds the clustering features in Phase 6, and the quarterly rollup
    feeds the checkin trend query in Phase 3 and the momentum score in Phase 7.
    """
    in_path = os.path.join(RAW_DIR, "checkin.json")
    out_path = os.path.join(PROCESSED_DIR, "checkin.csv")
    quarterly_out_path = os.path.join(PROCESSED_DIR, "checkin_quarterly.csv")

    print("Loading checkin.json...")
    total_rows = 0
    quarterly_rows_written = 0

    for i, chunk in enumerate(pd.read_json(in_path, lines=True, chunksize=CHUNK_SIZE)):
        parsed_dates = chunk["date"].apply(parse_checkin_dates)
        chunk["total_checkins"], chunk["latest_checkin"] = zip(*parsed_dates)

        quarterly_rows = []
        for business_id, date_string in zip(chunk["business_id"], chunk["date"]):
            quarterly_rows.extend(parse_checkin_quarters(business_id, date_string))
        quarterly_df = pd.DataFrame(
            quarterly_rows, columns=["business_id", "checkin_quarter", "checkin_count"]
        )
        write_chunk(quarterly_df, quarterly_out_path, i)
        quarterly_rows_written += len(quarterly_df)

        summary_chunk = chunk.drop(columns=["date"])
        write_chunk(summary_chunk, out_path, i)
        total_rows += len(summary_chunk)
        print(f"  chunk {i + 1}: wrote {len(summary_chunk)} businesses, "
              f"{len(quarterly_df)} quarterly rows ({total_rows} businesses so far)")

    print(f"Loading checkin.json... done ({total_rows} businesses, "
          f"{quarterly_rows_written} quarterly rows)")
    return total_rows


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    business_rows = load_business()
    review_rows = load_review()
    checkin_rows = load_checkin()

    print("\nSummary:")
    print(f"  business.csv: {business_rows} rows")
    print(f"  review.csv: {review_rows} rows")
    print(f"  checkin.csv: {checkin_rows} rows")


if __name__ == "__main__":
    main()
