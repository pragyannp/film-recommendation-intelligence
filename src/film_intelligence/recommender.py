"""Everything together: what each method says about a member and a film, and the list that follows from it.

decoder     what the encoder-decoder expects the member to reach for next
stars       how the member would rate the film, from the ALS
rules       how strongly the films the member loved point to it (association rules, fair lift)
community   whether it lies in a community of the film network the member often visits
segment     how much more the member's segment loves it than everybody does
lately      how much it is loved by everybody these days
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from . import encoder_decoder as ed
from . import segments
from .choice import NAMES, Logit
from .ratings import Ratings, cut, loved_by_day


@dataclass
class Rules:
    """The rules and communities, kept only for the films they speak about."""

    films: np.ndarray  # row -> film
    place: np.ndarray  # film -> row, or -1
    pull: np.ndarray  # log(fair lift) where a rule holds, otherwise 0
    community: np.ndarray  # row -> community, or -1
    size: np.ndarray  # share of all love that falls on each community; the last one stands for "none"

    @classmethod
    def of(cls, pairs, community: np.ndarray, lift: float = 1.5, at_least: int = 50) -> Rules:
        pull = np.log(np.maximum(pairs.fair, 1)).astype(np.float32)
        pull[(pairs.fair < lift) | (pairs.both < at_least)] = 0
        size = np.zeros(community.max() + 2)
        np.add.at(size, community, pairs.loved)
        return cls(pairs.films, pairs.place, pull, community, (size + 1) / (size + 1).sum())


@dataclass
class Recommender:
    """All that was learnt from the ratings before one day."""

    today: int
    films: int
    model: ed.EncoderDecoder
    mixture: segments.Mixture
    facts: np.ndarray  # what is known about the films today
    lately: np.ndarray  # log(1 + times loved in the last 30 days)
    mu: float
    star_films: np.ndarray  # q_i and b_i of the ALS
    ridge: float
    rules: Rules
    lift: np.ndarray  # segment x film, log of how much more a segment loves it
    logit: Logit | None = None
    sure: np.ndarray | None = None  # turns a utility into a probability

    def views(self, x: ed.Batch, member_stars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The six opinions about every film (6 x members x films), and the members' shares in the segments."""
        n = x.size
        out = np.zeros((len(NAMES), n, self.films), np.float32)
        with torch.no_grad():
            z = self.model.encode(x)[0]
            v = self.model.decode(z, torch.from_numpy(self.facts))
            v[x.rated[1], x.rated[0]] = -torch.inf
            out[0] = torch.log_softmax(v, 1).numpy()
        shares = self.mixture.shares(z.numpy())
        out[1] = (
            self.mu + member_stars[:, -1:] + self.star_films[:, -1] + member_stars[:, :-1] @ self.star_films[:, :-1].T
        )
        r = self.rules
        film, owner = (t.numpy() for t in x.bags[0])
        row = r.place[film]
        loved = np.maximum(np.bincount(owner, minlength=n), 1)[:, None]
        film, owner, row = film[row >= 0], owner[row >= 0], row[row >= 0]
        basket = csr_matrix((np.ones(len(row), np.float32), (owner, row)), (n, len(r.films)))
        out[2][:, r.films] = np.asarray(basket @ r.pull) / np.sqrt(loved)
        visits = np.zeros((n, len(r.size)))
        np.add.at(visits, (owner, r.community[row]), 1)
        often = np.log((visits + 5 * r.size) / (visits.sum(1, keepdims=True) + 5) / r.size).astype(np.float32)
        often[:, -1] = 0
        out[3][:, r.films] = often[:, r.community]
        out[4] = shares.astype(np.float32) @ self.lift
        out[5] = self.lately
        return out, shares

    def utility(self, views: np.ndarray, only: tuple[str, ...] | None = None) -> np.ndarray:
        weight = (self.logit.b / self.logit.scale).astype(np.float32)
        if only:
            weight = weight * np.isin(NAMES, only)
        used = np.flatnonzero(weight)
        return np.tensordot(weight[used], views[used], 1)

    def fold_in(self, film: np.ndarray, stars: np.ndarray) -> np.ndarray:
        """The ALS step for one new member, whose ratings weren't there when the films were learnt."""
        q = self.star_films[film]
        x = np.c_[q[:, :-1], np.ones(len(film))].astype(float)
        left = x.T @ x + self.ridge * len(film) * np.eye(x.shape[1])
        return np.linalg.solve(left, x.T @ (stars - self.mu - q[:, -1])).astype(np.float32)

    def newcomer(self, loved: list[int], not_loved: list[int]) -> tuple[ed.Batch, np.ndarray]:
        """Somebody who has just told us about a few films."""
        film = np.array([*loved, *not_loved], np.int64)
        good = np.r_[np.ones(len(loved), bool), np.zeros(len(not_loved), bool)]
        past = ed.Past(np.array([0, len(film)]), film, good, np.full(len(film), self.today - 400), self.films)
        x = ed.batch(past, np.array([0]), self.today, np.array([len(film)]))
        stars = np.where(good, 4.5, 2.0)
        return x, self.fold_in(film, stars)[None] if len(film) else np.zeros((1, self.star_films.shape[1]), np.float32)

    def reasons(self, loved: list[int], not_loved: list[int], films: np.ndarray, last: int = 20) -> np.ndarray:
        """How much each of the last loved films speaks for each recommendation (loved x films).

        The model is asked again without the one loved film, and what the recommendation then loses against all the
        others is the answer. This holds for the model as it is, whichever opinion the loved film acted through.
        """

        def likely(told: list[int]) -> np.ndarray:
            v = self.utility(self.views(*self.newcomer(told, not_loved))[0])[0]
            return v[films] - np.log(np.exp(v - v.max()).sum()) - v.max()

        whole = likely(loved)
        return np.array([whole - likely([f for f in loved if f != one]) for one in loved[-last:]])

    def chance(self, best: np.ndarray, lately_loved: np.ndarray) -> np.ndarray:
        """The probability that a member loves a film within the next two months."""
        a, b, c = self.sure
        return 1 / (1 + np.exp(-(a + b * best + c * np.log1p(lately_loved)[:, None])))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "shape": [self.films, self.facts.shape[1], self.model.tables[0].shape[1], self.model.d],
                "mixture": self.mixture.state_dict(),
            },
            folder / "encoder_decoder.pt",
        )
        r = self.rules
        np.savez(
            folder / "others.npz", facts=self.facts, lately=self.lately, star_films=self.star_films, lift=self.lift,
            films=r.films, place=r.place, pull=r.pull.astype(np.float16), community=r.community, size=r.size,
        )  # fmt: skip
        small = {"today": self.today, "films": self.films, "mu": self.mu, "ridge": self.ridge}
        if self.logit:
            small |= {
                "b": self.logit.b.tolist(),
                "error": self.logit.error.tolist(),
                "scale": self.logit.scale.tolist(),
            }
        if self.sure is not None:
            small["sure"] = list(map(float, self.sure))
        (folder / "small.json").write_text(json.dumps(small, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Recommender:
        kept = torch.load(folder / "encoder_decoder.pt")
        films, facts, wide, d = kept["shape"]
        model = ed.EncoderDecoder(films, facts, wide, d)
        model.load_state_dict(kept["model"])
        model.eval()
        m = kept["mixture"]
        mixture = segments.Mixture(np.exp(m["pi"].numpy()), m["mu"].numpy(), np.exp(m["log_var"].numpy()))
        o, s = np.load(folder / "others.npz"), json.loads((folder / "small.json").read_text(encoding="utf-8"))
        return cls(
            s["today"], films, model, mixture, o["facts"], o["lately"], s["mu"], o["star_films"], s["ridge"],
            Rules(o["films"], o["place"], o["pull"].astype(np.float32), o["community"], o["size"]), o["lift"],
            Logit(NAMES, np.array(s["b"]), np.array(s["error"]), np.array(s["scale"])) if "b" in s else None,
            np.array(s["sure"]) if "sure" in s else None,
        )  # fmt: skip


def film_state(r: Ratings, today: int) -> tuple[np.ndarray, np.ndarray]:
    """What is known about the films on a day, and how much they were loved in the 30 days before it."""
    table = loved_by_day(r)
    recent = np.asarray(table[:, max(today - 30, 0) : today]).sum(1).astype(float)
    return ed.film_facts(table, today), np.log1p(recent).astype(np.float32)


class Desk:
    """A recommender with the members' files at hand, so that it can be asked about members by their number."""

    def __init__(
        self, what: Recommender, r: Ratings, past: ed.Past, member_stars: np.ndarray, today: int | None = None
    ):
        self.what, self.past, self.stars = what, past, member_stars
        self.today = today or what.today
        self.end = cut(r, self.today)
        if self.today != what.today:  # the same model on a later day: newer files, the old weights
            what.facts, what.lately = film_state(r, self.today)

    def views(self, who: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.what.views(ed.batch(self.past, who, self.today, self.end), self.stars[who])

    def lately_loved(self, who: np.ndarray, days: int = 90) -> np.ndarray:
        """How many films a member loved in the last three months: how busy they are."""
        at, owner = self.past.rows(self.past.start[who], self.end[who])
        return np.bincount(
            owner, weights=self.past.good[at] & (self.past.day[at] >= self.today - days), minlength=len(who)
        )
