-- business_benchmarks.sql
-- Typical star rating and review count for each kind of business in each zip
-- code. The health score later asks "how does this business compare to its
-- neighbors in the same category," and this query is what defines the neighbor
-- baseline it compares against.
--
-- Why median instead of average: a single viral or brigaded business can carry
-- a wildly high or low star rating with a huge review count, and an average
-- lets that one outlier drag the whole neighborhood baseline with it. The
-- median just asks what the middle business in the group actually looks like,
-- which is a truer picture of normal performance on that block.
--
-- MySQL has no MEDIAN function, so we get it with window functions: number the
-- rows in each group from low to high, count the group size, then pull the
-- middle row (odd group) or average the two middle rows (even group). Stars and
-- review count are ranked separately because the middle business by rating is
-- not necessarily the middle business by review count.

WITH ranked AS (
    SELECT
        primary_category,
        postal_code,
        stars,
        review_count,
        COUNT(*)     OVER (PARTITION BY primary_category, postal_code)                     AS group_size,
        ROW_NUMBER() OVER (PARTITION BY primary_category, postal_code ORDER BY stars)        AS stars_rank,
        ROW_NUMBER() OVER (PARTITION BY primary_category, postal_code ORDER BY review_count) AS reviews_rank
    FROM businesses
    WHERE postal_code IS NOT NULL
),

-- For each group the median sits at the middle rank. FLOOR((n + 1) / 2) and
-- FLOOR((n + 2) / 2) land on the same middle row when n is odd, and on the two
-- straddling rows when n is even, so averaging the matched rows covers both.
median_stars AS (
    SELECT
        primary_category,
        postal_code,
        AVG(stars) AS median_stars
    FROM ranked
    WHERE stars_rank IN (FLOOR((group_size + 1) / 2), FLOOR((group_size + 2) / 2))
    GROUP BY primary_category, postal_code
),

median_reviews AS (
    SELECT
        primary_category,
        postal_code,
        AVG(review_count) AS median_review_count
    FROM ranked
    WHERE reviews_rank IN (FLOOR((group_size + 1) / 2), FLOOR((group_size + 2) / 2))
    GROUP BY primary_category, postal_code
)

SELECT
    s.primary_category                       AS primary_category,
    s.postal_code                            AS postal_code,
    COUNT(b.business_id)                      AS business_count,
    ROUND(s.median_stars, 2)                 AS median_stars,
    ROUND(r.median_review_count, 1)          AS median_review_count
FROM median_stars s
JOIN median_reviews r
    ON r.primary_category = s.primary_category
   AND r.postal_code = s.postal_code
JOIN businesses b
    ON b.primary_category = s.primary_category
   AND b.postal_code = s.postal_code
GROUP BY s.primary_category, s.postal_code, s.median_stars, r.median_review_count
ORDER BY s.primary_category, s.postal_code;
