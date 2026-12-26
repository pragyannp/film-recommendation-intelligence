-- One row per member: what was known before a date, and whether the member went quiet after it.
-- Quiet means: rated something in the 90 days before the date, and nothing in the 120 days after it.
-- The ratings the contest withheld have a date but no stars. They count as activity, or many members would
-- seem to have left who were still there.
WITH before AS (
  SELECT member, count(*) AS ratings, avg(stars) AS mean_stars, coalesce(stddev_samp(stars), 0) AS spread,
         avg((stars >= 4)::INT) AS loved, min(day) AS first_day, max(day) AS last_day,
         count(*) FILTER (day >= $until - INTERVAL 90 DAY) AS lately
  FROM ratings WHERE day < $until GROUP BY member
), activity AS (
  SELECT member, day FROM ratings UNION ALL SELECT member, day FROM withheld
), after AS (
  SELECT member, count(*) AS ratings_after, max(day) AS last_seen
  FROM activity WHERE day >= $until AND day < $until + INTERVAL 120 DAY GROUP BY member
)
SELECT b.*, date_diff('day', b.first_day, $until) AS age, date_diff('day', b.last_day, $until) AS silence,
       coalesce(a.ratings_after, 0) AS ratings_after, a.last_seen,
       b.lately > 0 AS active, b.lately > 0 AND a.member IS NULL AS went_quiet
FROM before b LEFT JOIN after a USING (member) ORDER BY member;
