import numpy as np
import pytest

from film_intelligence import network, rules


@pytest.fixture(scope="module")
def pairs(world):
    return rules.count(world["r"], 9999, k=45)


def test_pairs_are_counted_like_by_hand(world, pairs):
    r = world["r"]
    owner = np.repeat(np.arange(r.members), np.diff(r.member_start))
    b = np.zeros((r.members, r.films))
    b[owner, r.member_film] = (r.member_mark & 7) >= 4
    by_hand = (b.T @ b)[np.ix_(pairs.films, pairs.films)]
    assert (np.diag(by_hand) == pairs.loved).all()
    np.fill_diagonal(by_hand, 0)
    assert (by_hand == pairs.both).all()


def test_the_lift_of_a_large_pair_does_not_overflow():
    both = np.array([[0, 90_000], [90_000, 0]], np.int32)
    p = rules.Pairs(np.arange(2), np.arange(2), both, np.array([120_000, 150_000]), 400_000, both.astype(float), both)
    assert p.lift[0, 1] == pytest.approx(90_000 * 400_000 / (120_000 * 150_000))


def test_the_world_of_chance_keeps_activity_and_popularity():
    rng = np.random.default_rng(1)
    b = rng.random((400, 40)) < np.outer(rng.uniform(0.1, 0.9, 400), rng.uniform(0.1, 0.9, 40))
    size, many, p = rules.chance_world(b.sum(1), b.sum(0))
    assert np.allclose(p.sum(1), size, rtol=1e-3)
    assert np.allclose(many @ p, b.sum(0), rtol=1e-3)


def test_without_a_pattern_the_fair_lift_is_one_and_the_lift_is_not():
    rng = np.random.default_rng(2)
    b = rng.random((20_000, 30)) < np.outer(rng.choice([0.05, 0.9], 20_000), np.full(30, 0.9))
    _, many, p = rules.chance_world(b.sum(1), b.sum(0))
    both, expected = b[:, 0] @ b[:, 1].astype(int), (many * p[:, 0] * p[:, 1]).sum()
    assert both / expected == pytest.approx(1, abs=0.03)
    assert both * 20_000 / (b[:, 0].sum() * b[:, 1].sum()) > 1.6


def test_false_discoveries_are_rare_when_nothing_is_there():
    z = np.random.default_rng(3).normal(size=100_000)
    assert (z > rules.false_discoveries(z, 0.001)).sum() <= 1


def test_measures_of_a_rule(pairs):
    t = rules.table(pairs, [f"f{k}" for k in range(60)], at_least=5, lift=1.0).iloc[0]
    n = pairs.members
    a, b = pairs.loved[t.row] / n, pairs.loved[t.column] / n
    assert t.lift == pytest.approx(t.support / (a * b))
    assert t.confidence == pytest.approx(t.support / a)
    assert t.leverage == pytest.approx(t.support - a * b)
    assert t.conviction == pytest.approx((1 - b) / (1 - t.confidence))


def test_communities_find_the_planted_tastes(world, pairs):
    g = network.build(pairs, partners=8, lift=1.1, at_least=5)
    label, q = network.communities(g, smallest=5)
    assert q > 0.4
    taste = world["film"][pairs.films]
    for c in range(label.max() + 1):
        assert np.bincount(taste[label == c]).max() / (label == c).sum() > 0.9
