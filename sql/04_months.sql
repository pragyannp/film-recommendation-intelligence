-- Every month: how much is rated, by how many members, how kindly, and how many films are touched.
SELECT date_trunc('month', day)::DATE AS month, count(*) AS ratings, count(DISTINCT member) AS members,
       count(DISTINCT film) AS films, avg(stars) AS mean_stars, avg((stars >= 4)::INT) AS loved
FROM ratings GROUP BY 1 ORDER BY 1;
