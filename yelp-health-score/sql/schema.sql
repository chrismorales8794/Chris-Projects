-- schema.sql
-- Table definitions for the Yelp Business Health Score project.
--
-- This is written for a local MySQL 8 instance. It follows the staging pattern
-- from data_analyst.md: the processed data lands in dedicated staging tables
-- first, and the analysis queries build their calculation layers on top of
-- those instead of touching the source CSVs directly. The three tables here
-- line up with the files the Phase 1 and Phase 2 scripts write:
--
--   businesses       <- data/processed/business_clean.csv     (Phase 2 output)
--   reviews_staging  <- data/processed/review.csv             (Phase 1 output)
--   checkin_staging  <- data/processed/checkin_quarterly.csv  (Phase 1 output)
--
-- Column types match what those scripts actually produce. Each table is
-- dropped and recreated so the schema can be re-applied cleanly while the
-- project is still moving around.
--
-- One thing worth calling out on checkin_staging: Phase 1 first reduced
-- check-ins to a single total and latest date per business, but the quarterly
-- trend query in this phase and the momentum piece of the health score in
-- Phase 7 both need check-in volume broken out by quarter. Following the "go
-- back and fix the earlier phase" rule in CLAUDE.md, Phase 1 now also writes a
-- per business per quarter rollup, and that rollup is what this table holds.
-- The total_checkins / latest_checkin summary still lives in checkin.csv for
-- the clustering features in Phase 6 and is not loaded here.


-- Cleaned, scoped business list. This is the spine everything else joins back
-- to, so business_id is the primary key.
DROP TABLE IF EXISTS businesses;
CREATE TABLE businesses (
    business_id      VARCHAR(22) NOT NULL,  -- Yelp ids are a fixed 22 character string
    name             VARCHAR(255),
    address          VARCHAR(255),
    city             VARCHAR(100),
    state            CHAR(2),               -- always CA after the Phase 2 filter, kept for clarity
    postal_code      VARCHAR(10),           -- read as text in cleaning so it stays a label, not a number
    latitude         DOUBLE,                -- kept as double to match the float precision cleaning writes out
    longitude        DOUBLE,
    stars            DECIMAL(2, 1),         -- business average rating, 1.0 to 5.0 in half steps
    review_count     INT,
    is_open          TINYINT,               -- 0 or 1
    attributes       TEXT,                  -- stringified dict from the raw data, often null
    categories       TEXT,                  -- full comma separated category list
    hours            TEXT,                  -- stringified dict from the raw data, often null
    primary_category VARCHAR(20),           -- simplified label added in Phase 2 (Coffee Shop, Bar, Bakery, ...)
    median_income    INT,                   -- Census median household income for the zip, null where the zip did not match
    PRIMARY KEY (business_id),
    -- the benchmark query groups on this pair, so indexing it keeps that quick
    KEY idx_business_category_zip (primary_category, postal_code)
) DEFAULT CHARSET = utf8mb4;


-- Every review for the businesses above. This is the big table, so it only
-- carries what the sentiment work in Phase 5 actually reads.
DROP TABLE IF EXISTS reviews_staging;
CREATE TABLE reviews_staging (
    review_id   VARCHAR(22) NOT NULL,
    user_id     VARCHAR(22),
    business_id VARCHAR(22),
    stars       TINYINT,     -- review stars are whole numbers 1 to 5, unlike the business average above
    useful      INT,
    funny       INT,
    cool        INT,
    text        TEXT,        -- the review body, utf8mb4 so emoji and accented characters survive
    date        DATETIME,    -- looks like "2018-07-07 22:09:11"
    PRIMARY KEY (review_id),
    KEY idx_reviews_business (business_id)  -- reviews get joined back to businesses on this
) DEFAULT CHARSET = utf8mb4;


-- Check-in volume per business per quarter. See the note at the top of this
-- file for why this is quarterly instead of the old total / latest summary.
DROP TABLE IF EXISTS checkin_staging;
CREATE TABLE checkin_staging (
    business_id     VARCHAR(22) NOT NULL,
    checkin_quarter DATE        NOT NULL,  -- first day of the quarter the check-ins fell in
    checkin_count   INT,                   -- how many check-ins that business had that quarter
    PRIMARY KEY (business_id, checkin_quarter)
) DEFAULT CHARSET = utf8mb4;
