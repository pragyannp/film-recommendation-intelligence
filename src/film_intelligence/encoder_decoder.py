"""The encoder-decoder: a member's past goes in, a position comes out, and from it the films of the next two months.

Encoder   q(z | past)  = N(m(past), s(past)^2), where the past is what the member loved and what they only rated,
          once over all years and once over the last three months.
Decoder   P(i | z) = exp(V_i) / sum of exp(V_j) over the films the member hasn't rated yet, with
          V_i = w_i'z + b_i + (a + Az)'x_i, where x_i says how much film i is loved these days.
Loss      -sum log P(i | z) over the films loved in the next two months + beta * KL(q(z | past) || p(z)).

The decoder is a multinomial choice model whose tastes are learnt. The prior p(z) is one bell curve at first;
segments.py replaces it by a mixture of them, and each of its bells is a member segment.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.functional import embedding_bag

from . import settings
from .ratings import STARS, Ratings, cut, loved_by_day

NEXT = 60  # days the decoder looks ahead
LATELY = 90  # days that count as the recent past


def film_facts(table: np.ndarray, day: int) -> np.ndarray:
    """What is known about every film on a day: how often it was loved lately and ever, and how new it is."""
    upto = np.asarray(table[:, :day], dtype=np.float32)
    recent = [np.log1p(upto[:, -d:].sum(1) * 30 / d) for d in (14, 30, 90, 365)]
    ever = np.log1p(upto.sum(1))
    seen = upto > 0
    first = np.where(seen.any(1), seen.argmax(1), day)
    x = np.stack([*recent, ever, np.log1p(day - first)], 1)
    return ((x - x.mean(0)) / (x.std(0) + 1e-6)).astype(np.float32)


@dataclass
class Past:
    """All ratings in memory, ready to be handed out as batches."""

    start: np.ndarray
    film: np.ndarray
    good: np.ndarray
    day: np.ndarray
    films: int

    @classmethod
    def of(cls, r: Ratings) -> Past:
        good = (np.asarray(r.member_mark) & STARS) >= settings.LOVED
        return cls(np.asarray(r.member_start), np.asarray(r.member_film), good, np.asarray(r.member_day), r.films)

    def rows(self, first: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The places first[k]:last[k] one after the other, and the k they belong to."""
        n = last - first
        owner = np.repeat(np.arange(len(n)), n)
        return np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(first, n), owner


@dataclass
class Batch:
    """Films and members of the four kinds of past, the films already rated, and what was loved next."""

    size: int
    bags: list[tuple[torch.Tensor, torch.Tensor]]
    rated: tuple[torch.Tensor, torch.Tensor]
    next: tuple[torch.Tensor, torch.Tensor]


def batch(p: Past, who: np.ndarray, day: int, end: np.ndarray, end_next: np.ndarray | None = None) -> Batch:
    at, owner = p.rows(p.start[who], end[who])
    film, good, late = p.film[at].astype(np.int64), p.good[at], p.day[at] >= day - LATELY
    t = torch.from_numpy
    bags = [(t(film[k]), t(owner[k])) for k in (good, ~good, good & late, ~good & late)]
    if end_next is None:
        nxt = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    else:
        at, whose = p.rows(end[who], end_next[who])
        k = p.good[at]
        nxt = (t(p.film[at][k].astype(np.int64)), t(whose[k]))
    return Batch(len(who), bags, (t(film), t(owner)), nxt)


class EncoderDecoder(nn.Module):
    def __init__(self, films: int, facts: int = 6, wide: int = 256, d: int = 64, drop: float = 0.3):
        super().__init__()
        self.films, self.d, self.drop = films, d, drop
        self.tables = nn.ParameterList(nn.Parameter(torch.randn(films, wide) * 0.02) for _ in range(4))
        self.counts = nn.Linear(4, wide)
        self.body = nn.Sequential(nn.Tanh(), nn.Linear(wide, wide), nn.Tanh())
        self.mean, self.spread = nn.Linear(wide, d), nn.Linear(wide, d)
        self.w = nn.Parameter(torch.randn(films, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(films))
        self.a = nn.Linear(d, facts)
        nn.init.zeros_(self.a.weight)
        nn.init.constant_(self.spread.bias, -2.0)

    def encode(self, x: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        total, sizes = 0, []
        for table, (film, owner) in zip(self.tables, x.bags):
            if self.training and self.drop:
                keep = torch.rand(len(film)) > self.drop
                film, owner = film[keep], owner[keep]
            n = torch.bincount(owner, minlength=x.size)
            total = total + embedding_bag(film, table, n.cumsum(0) - n, mode="sum") / (n[:, None] + 1).sqrt()
            sizes.append(torch.log1p(n.float()))
        h = self.body(total + self.counts(torch.stack(sizes, 1)))
        return self.mean(h), self.spread(h)

    def decode(self, z: torch.Tensor, facts: torch.Tensor) -> torch.Tensor:
        return z @ self.w.T + self.b + self.a(z) @ facts.T

    def loss(self, x: Batch, facts: torch.Tensor, beta: float, prior=None) -> tuple[torch.Tensor, float]:
        m, s = self.encode(x)
        z = m + torch.randn_like(m) * torch.exp(0.5 * s)
        v = self.decode(z, facts)
        v = v.index_put((x.rated[1], x.rated[0]), torch.tensor(-1e9))
        logp = torch.log_softmax(v, 1)
        film, owner = x.next
        n = torch.bincount(owner, minlength=x.size).float()
        each = torch.zeros(x.size).index_add_(0, owner, -logp[owner, film])
        weight = 1 / n.clamp(min=1).sqrt()  # a member with 100 films shouldn't count a hundred times
        fit = (each * weight).sum() / (n * weight).sum()
        kl = prior(m, s, z) if prior else 0.5 * (m**2 + s.exp() - 1 - s).sum(1)
        return fit + beta * kl.mean(), float(fit.detach())


def cuts_for(until: int, months: int = 12, every: int = 15) -> list[int]:
    """The days on which the training stands still and looks ahead. None of them looks past `until`."""
    last = until - NEXT
    return [last - every * k for k in range(int(months * 30 / every))]


def train(
    r: Ratings,
    until: int,
    past: Past | None = None,
    d: int = 64,
    wide: int = 256,
    beta: float = 0.02,
    steps: int = 3000,
    size: int = 512,
    rate: float = 2e-3,
    months: int = 12,
    warm: np.ndarray | None = None,
    model: EncoderDecoder | None = None,
    prior=None,
    say=None,
    seed: int = settings.SEED,
) -> EncoderDecoder:
    """Learns from every rating before the day `until`, and from none after it."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    past = past or Past.of(r)
    table = loved_by_day(r)
    looks = []
    for day in cuts_for(until, months):
        end, end_next = cut(r, day), cut(r, day + NEXT)
        some = np.concatenate([[0], np.cumsum(past.good, dtype=np.int64)]) if not looks else some  # noqa: F821
        able = np.flatnonzero((end > past.start[:-1]) & (some[end_next] > some[end]))
        looks.append((day, end, end_next, able, torch.from_numpy(film_facts(table, day))))
    model = model or EncoderDecoder(r.films, looks[0][4].shape[1], wide, d)
    if warm is not None:  # the film vectors of the ALS are a good first guess
        with torch.no_grad():
            first = torch.from_numpy(warm[:, :d] / warm[:, :d].std())
            model.w.copy_(first * 0.1)
            model.tables[0][:, :d] = first * 0.1
            model.tables[2][:, :d] = first * 0.1
    groups = [{"params": part.parameters()} for part in (model, prior) if part is not None]
    optimiser = torch.optim.Adam(groups, lr=rate, fused=True)
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda k: min(1, (k + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k / steps)))
    )
    chance = np.exp(-np.arange(len(looks)) * 15 / 180)  # the closer to today, the more often it is studied
    chance /= chance.sum()

    def make(which: int, seed_: int) -> tuple[Batch, torch.Tensor]:
        day, end, end_next, able, facts = looks[which]
        who = np.random.default_rng(seed_).choice(able, min(size, len(able)), replace=False)
        return batch(past, who, day, end, end_next), facts

    model.train()
    order = rng.choice(len(looks), steps, p=chance)
    mean = 0.0
    with ThreadPoolExecutor(2) as pool:
        waiting = [pool.submit(make, int(w), seed * 1_000_003 + k) for k, w in enumerate(order[:6])]
        for k in range(steps):
            x, facts = waiting.pop(0).result()
            if k + 6 < steps:
                waiting.append(pool.submit(make, int(order[k + 6]), seed * 1_000_003 + k + 6))
            grown = min(1.0, k / (0.3 * steps)) if prior is None else 1.0
            loss, fit = model.loss(x, facts, beta * grown, prior)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            plan.step()
            mean = fit if k == 0 else 0.98 * mean + 0.02 * fit
            if say and (k + 1) % say[0] == 0:
                say[1](k + 1, mean, model)
    model.eval()
    return model


@torch.no_grad()
def positions(
    model: EncoderDecoder, p: Past, who: np.ndarray, day: int, end: np.ndarray, size: int = 2048
) -> np.ndarray:
    """The position of every member in `who`, from what they had rated before a day."""
    model.eval()
    return np.concatenate(
        [model.encode(batch(p, who[k : k + size], day, end))[0].numpy() for k in range(0, len(who), size)]
    )


def scorer(model: EncoderDecoder, r: Ratings, p: Past, day: int):
    """A function that gives the decoder's utility V of every film for a set of members, as of a day."""
    end, facts = cut(r, day), torch.from_numpy(film_facts(loved_by_day(r), day))

    @torch.no_grad()
    def score(who: np.ndarray) -> np.ndarray:
        model.eval()
        return model.decode(model.encode(batch(p, who, day, end))[0], facts).numpy()

    return score
