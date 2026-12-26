import numpy as np
import pytest
from scipy.optimize import linprog

from film_intelligence import choice, exam, price


def small_exam():
    return exam.Exam(0, 1, np.array([0, 1]), np.array([5, 5]), np.array([0, 2, 3]), np.array([3, 7, 1], np.int16))


def test_measures_by_hand():
    m = exam.measure(small_exam(), np.array([[3, 0, 7], [2, 4, 5]], np.int16))
    assert m["found"].tolist() == [2, 0]
    assert m["ap"][0] == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert m["ndcg"][0] == pytest.approx((1 + 0.5) / (1 + 1 / np.log2(3)))


def test_a_film_already_rated_never_comes_back(world):
    r = world["r"]
    e = exam.make(r, ("2004-06-01", "2004-12-01"))
    best = exam.lists(r, e, lambda who: np.tile(np.arange(r.films, 0, -1, dtype=float), (len(who), 1)))
    for row, u in enumerate(e.who):
        seen = r.member_film[r.member_start[u] : r.member_start[u] + e.known[row]]
        assert not np.isin(best[row], seen).any()


def test_gini():
    assert exam.gini(np.ones(100)) == pytest.approx(0, abs=1e-9)
    assert exam.gini(np.r_[np.zeros(99), 1]) == pytest.approx(0.99)


def test_the_choice_model_finds_known_weights():
    rng = np.random.default_rng(4)
    n, offers, true = 6000, 12, np.array([1.2, -0.6])
    x = rng.normal(size=(n * offers, 2))
    u = x @ true + rng.gumbel(size=n * offers)
    loved = np.zeros(n * offers, bool)
    loved[np.arange(n) * offers + u.reshape(n, offers).argmax(1)] = True
    model = choice.fit(np.repeat(np.arange(n), offers), x, loved, ("a", "b"))
    assert np.allclose(model.b / model.scale, true, atol=4 * model.error.max())
    assert (model.error < 0.05).all()


def test_prices_reach_the_best_allocation():
    """On a small market the prices must find what linear programming finds."""
    rng = np.random.default_rng(5)
    members, films, k, limit = 300, 12, 3, 0.4
    p = (rng.random((members, films)) * np.linspace(1, 0.4, films)).astype(np.float32)
    offered = np.tile(np.arange(films), (members, 1))
    q = price.solve(p, offered, limit, films, k, rounds=600).q
    mine = price.lists(p, offered, q, k)
    shown = np.bincount(mine.ravel(), minlength=films)
    rows = np.kron(np.eye(members), np.ones(films))
    cols = np.tile(np.eye(films), members)
    best = linprog(
        -p.ravel(), A_ub=cols, b_ub=np.full(films, limit * members), A_eq=rows, b_eq=np.full(members, k), bounds=(0, 1)
    )
    assert shown.max() <= limit * members * 1.05
    assert np.take_along_axis(p, mine, 1).sum() >= 0.985 * -best.fun


def test_the_estimate_survives_opinions_that_nearly_give_the_answer_away():
    rng = np.random.default_rng(4)
    member = np.repeat(np.arange(200), 40)
    x = np.stack([rng.standard_t(2, len(member)), rng.normal(size=len(member))], 1)
    v = (9 * x[:, 0] + x[:, 1]).reshape(200, 40) + rng.gumbel(size=(200, 40))
    loved = (v == v.max(1, keepdims=True)).ravel()
    m = choice.fit(member, x, loved, ("strong", "weak"))
    assert m.b / m.scale == pytest.approx([9, 1], rel=0.35)
    assert (m.error > 0).all()
