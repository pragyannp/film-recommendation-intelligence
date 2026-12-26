-- What must be true before anything is learnt from the ratings. Every row should say `wrong = 0`.
SELECT 'a member rated the same film twice' AS what, count(*) AS wrong
FROM (SELECT member, film FROM ratings GROUP BY member, film HAVING count(*) > 1)
UNION ALL SELECT 'stars outside 1 to 5', count(*) FROM ratings WHERE stars NOT BETWEEN 1 AND 5
UNION ALL SELECT 'a date outside November 1999 to December 2005', count(*) FROM ratings
          WHERE day NOT BETWEEN DATE '1999-11-11' AND DATE '2005-12-31'
UNION ALL SELECT 'a rating of a film without a title', count(*) FROM ratings r ANTI JOIN films f USING (film)
UNION ALL SELECT 'a film without a title', count(*) FROM films WHERE title = ''
UNION ALL SELECT 'a film that nobody rated', count(*) FROM films f ANTI JOIN ratings r USING (film)
UNION ALL SELECT 'an exam rating that is missing from the data', 1408395 - count(*) FROM ratings WHERE exam;
