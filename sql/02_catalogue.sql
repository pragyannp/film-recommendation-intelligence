-- The long tail: how much of all rating falls on how few films, up to a date.
WITH per_film AS (
  SELECT film, count(*) AS ratings, avg(stars) AS mean_stars, avg((stars >= 4)::INT) AS loved
  FROM ratings WHERE day < $until GROUP BY film
), ranked AS (
  SELECT *, row_number() OVER (ORDER BY ratings DESC, film) AS place,
         sum(ratings) OVER (ORDER BY ratings DESC, film) / sum(ratings) OVER () AS share_so_far
  FROM per_film
)
SELECT film, place, ratings, mean_stars, loved, share_so_far FROM ranked ORDER BY place;
