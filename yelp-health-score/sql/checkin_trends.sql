-- checkin_trends.sql
-- Check-in counts per business per quarter for the last eight quarters. This
-- feeds the momentum side of the health score: is a business getting busier or
-- quieter over the last two years. Eight quarters gives Phase 7 enough history
-- to compare the most recent two quarters against the two before them.
--
-- About the date spine: if we just grouped the check-in rows by quarter, a
-- business that went completely silent in some quarter would have no row at all
-- for it, and a missing row reads very differently from a real zero when you
-- start computing quarter over quarter change. So we build the eight quarters
-- we care about as their own little table (the spine), cross join every
-- business against all eight, and left join the actual counts onto that grid.
-- Wherever a business had no check-ins in a quarter, the left join misses and
-- COALESCE turns it into an honest 0.
--
-- The window is anchored to the most recent quarter present in the check-in
-- data, not to today. The Yelp Open Dataset stops in early 2022, so anchoring
-- to CURRENT_DATE would just hand back eight empty quarters. MAX(checkin_quarter)
-- keeps the window over the period the data actually covers.

WITH latest_quarter AS (
    SELECT MAX(checkin_quarter) AS max_quarter
    FROM checkin_staging
),

-- The eight quarters we report on: the most recent one and the seven before it.
quarter_spine AS (
    SELECT DATE_SUB((SELECT max_quarter FROM latest_quarter), INTERVAL offset_n QUARTER) AS quarter_start
    FROM (
        SELECT 0 AS offset_n UNION ALL SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3
        UNION ALL SELECT 4 UNION ALL SELECT 5 UNION ALL SELECT 6 UNION ALL SELECT 7
    ) AS offsets
),

-- Full grid of every business against every quarter in the spine, so nothing
-- can silently drop out just because it had a quiet stretch.
business_quarter_grid AS (
    SELECT
        b.business_id,
        s.quarter_start
    FROM businesses b
    CROSS JOIN quarter_spine s
)

SELECT
    g.business_id,
    g.quarter_start,
    COALESCE(c.checkin_count, 0) AS checkin_count
FROM business_quarter_grid g
LEFT JOIN checkin_staging c
    ON c.business_id = g.business_id
   AND c.checkin_quarter = g.quarter_start
ORDER BY g.business_id, g.quarter_start;
