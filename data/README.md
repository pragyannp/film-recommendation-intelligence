# The data

**The ratings are not in this repository.** They are the data set of the Netflix Prize: 100,480,507 ratings with stars and dates, given by 480,189 members to 17,770 films between November 1999 and December 2005. The licence allows research and forbids passing the data on, so nothing here contains a rating, a member or a member number. What the repository shows are totals, results, film titles and pictures.

To rebuild the results, download the data yourself (search Kaggle for "Netflix Prize data") and put these files here:

    data/raw/combined_data_1.txt  to  combined_data_4.txt     film by film: member number, stars, date
    data/raw/movie_titles.csv                                 number, year and title of every film
    data/raw/probe.txt                                        the contest's own exam, 1,408,395 of the ratings
    data/raw/qualifying.txt                                   ratings the contest held back: member and date, no stars

`python -m film_intelligence read` needs about a minute for them. It turns the text into compact arrays and a DuckDB table, runs the seven checks of `sql/01_checks.sql`, and writes how many of them failed.

## How I read the files

| Point | What it means here |
|---|---|
| `movie_titles.csv` | 336 titles contain commas and aren't in quotation marks. Only the first two commas separate columns, otherwise these films and their 1,494,556 ratings lose their title |
| Loved | A film with four or five stars, as in the first version of the project |
| Watching | The files say when a film was rated and never when it was watched. Some members rate many films in one evening |
| The end of 2005 | The contest held back a quarter of the ratings of December and an eighth of November. The exam of this project therefore ends in October |
| `qualifying.txt` | It has dates without stars, so it only tells that a member was still there |

## Acknowledgement

The data set was provided by Netflix for the Netflix Prize: J. Bennett and S. Lanning, *The Netflix Prize*, KDD Cup and Workshop, 2007. This project is not connected with or endorsed by Netflix. The data may not be used for commercial purposes without permission from Netflix.
