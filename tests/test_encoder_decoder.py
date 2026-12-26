import numpy as np
import torch

from film_intelligence import encoder_decoder as ed
from film_intelligence import exam, segments, settings
from film_intelligence.ratings import cut, loved_by_day


def test_the_decoder_never_offers_what_was_rated(world):
    r, day = world["r"], settings.day("2005-01-01")
    p = ed.Past.of(r)
    end = cut(r, day)
    x = ed.batch(p, np.array([3, 4]), day, end)
    for k, u in enumerate((3, 4)):
        assert sorted(x.rated[0][x.rated[1] == k].tolist()) == sorted(r.member_film[r.member_start[u] : end[u]])


def test_it_learns_the_planted_tastes_and_the_mixture_finds_them(world):
    r, until = world["r"], settings.day("2005-09-01")
    p = ed.Past.of(r)
    model = ed.train(r, until, p, d=8, wide=32, steps=250, size=128, months=10, beta=0.01)
    end = cut(r, until)
    known = np.flatnonzero(end - r.member_start[:-1] >= 8)
    z = ed.positions(model, p, known, until, end)
    mix = segments.start(z, 3)
    label = mix.shares(z).argmax(1)
    taste = world["member"][known]
    right = sum(np.bincount(taste[label == c], minlength=3).max() for c in range(3)) / len(known)
    assert right > 0.9
    e = exam.make(r, ("2005-09-01", "2005-12-31"))
    popular = np.asarray(loved_by_day(r)[:, until - 90 : until]).sum(1).astype(np.float32)
    mine = exam.summary(e, exam.lists(r, e, ed.scorer(model, r, p, until), k=5))
    theirs = exam.summary(e, exam.lists(r, e, lambda who: np.tile(popular, (len(who), 1)), k=5))
    assert mine["per_1000"] > 1.1 * theirs["per_1000"]


def test_with_one_bell_the_mixture_is_the_ordinary_prior():
    torch.manual_seed(0)
    m, s = torch.randn(4000, 5) * 0.5, torch.full((4000, 5), -1.0)
    one = segments.Mixture(np.ones(1), np.zeros((1, 5)), np.ones((1, 5)))
    drawn = m + torch.randn_like(m) * torch.exp(0.5 * s)
    exact = 0.5 * (m**2 + s.exp() - 1 - s).sum(1)
    assert abs((one(m, s, drawn) - exact).mean().item()) < 0.05
