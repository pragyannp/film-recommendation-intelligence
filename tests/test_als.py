import numpy as np

from film_intelligence import als


def test_one_step_is_the_exact_least_squares_solution(world):
    r = world["r"]
    m = als.fit(r, 9999, d=4, rounds=1, ridge=0.1)
    u = 5
    a, b = r.member_start[u], r.member_start[u + 1]
    stars = (r.member_mark[a:b] & 7).astype(float)
    q = m.films[r.member_film[a:b]].astype(float)
    x = np.c_[q[:, :-1], np.ones(b - a)]
    exact = np.linalg.solve(x.T @ x + 0.1 * (b - a) * np.eye(5), x.T @ (stars - m.mu - q[:, -1]))
    assert np.allclose(m.members[u], exact, atol=1e-3)


def test_choices_step_counts_the_films_nobody_chose(world):
    r = world["r"]
    m = als.fit(r, 9999, d=4, rounds=1, ridge=0.01, weight_all=0.05)
    u = 11
    a, b = r.member_start[u], r.member_start[u + 1]
    loved = r.member_film[a:b][(r.member_mark[a:b] & 7) >= 4]
    q = m.films.astype(float)
    left = q[loved].T @ q[loved] + 0.05 * q.T @ q + 0.01 * (len(loved) + 0.05 * r.films) * np.eye(4)
    assert np.allclose(m.members[u], np.linalg.solve(left, q[loved].sum(0)), atol=1e-3)


def test_it_never_looks_past_the_day(world):
    r = world["r"]
    m = als.fit(r, int(r.member_day.min()) + 1, d=4, rounds=2)
    first = np.array([r.member_day[a] for a in r.member_start[:-1]]) == r.member_day.min()
    assert (m.members[~first] == 0).all()


def test_the_exam_can_be_left_out_and_is_foretold(world):
    r = world["r"]
    m = als.fit(r, 9999, d=4, rounds=8, ridge=0.05, exam=False)
    said = als.error(r, m, 0, 9999, exam=True)
    stars = (r.member_mark & 7)[(r.member_mark & 8) > 0]
    assert said["ratings"] == world["read"]["exam"]
    assert said["rmse"] < 0.8 * stars.std()
