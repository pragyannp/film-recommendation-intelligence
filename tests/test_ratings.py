import numpy as np

from film_intelligence import ratings, settings


def test_every_rating_arrives(world):
    r = world["r"]
    assert world["read"]["ratings"] == world["ratings"] == len(r.member_film)
    assert world["read"]["members"] == len(world["ids"]) == r.members
    assert world["read"]["exam"] == sum(-(-n // 10) for n in np.diff(r.film_start))


def test_both_orders_tell_the_same(world):
    r = world["r"]
    film = np.repeat(np.arange(r.films), np.diff(r.film_start))
    member = np.repeat(np.arange(r.members), np.diff(r.member_start))
    a = np.lexsort((film, r.film_member))
    b = np.lexsort((r.member_film, member))
    assert (film[a] == r.member_film[b]).all()
    assert (r.film_mark[a] == r.member_mark[b]).all()
    assert (r.film_day[a] == r.member_day[b]).all()


def test_a_member_is_sorted_by_date_and_cut_at_the_day(world):
    r = world["r"]
    day = settings.day("2004-06-01")
    end = ratings.cut(r, day)
    for u in range(0, r.members, 97):
        days = r.member_day[r.member_start[u] : r.member_start[u + 1]]
        assert (np.diff(days) >= 0).all()
        assert end[u] - r.member_start[u] == (days < day).sum()


def test_a_title_keeps_its_commas(world):
    names, years = ratings.titles()
    assert names[1] == "Film 2, with a comma"
    assert years[0] == 0 and years[1] == 1951


def test_loved_by_day_counts_only_four_and_five_stars(world):
    r = world["r"]
    table = ratings.loved_by_day(r)
    assert table.sum() == ((r.film_mark & 7) >= 4).sum()
