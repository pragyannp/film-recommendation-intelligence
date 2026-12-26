"""Association rules: which films are loved by the same members, beyond what chance would do.

A member is a basket and the films they loved are its content. Support, confidence, lift, conviction and leverage
are those of the first version. Lift has one weakness here: a member who loves a thousand films puts a thousand
films into one basket, so that almost every pair looks connected. The *fair lift* therefore compares a pair with
a world in which every member loves as many films, and every film has as many admirers, as in the data, and in
which nothing else connects them (the bipartite configuration model):

    p_ui = x_u y_i / (1 + x_u y_i),   E_ij = sum over u of p_ui p_uj,   fair lift = n_ij / E_ij
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import cpp, settings
from .ratings import Ratings, cut


@dataclass
class Pairs:
    """Everything about the pairs of the `k` most loved films."""

    films: np.ndarray  # row -> film
    place: np.ndarray  # film -> row, or -1
    both: np.ndarray  # members who loved both
    loved: np.ndarray  # members who loved one
    members: int
    expected: np.ndarray  # in the world without connections
    z: np.ndarray

    @property
    def lift(self) -> np.ndarray:
        loved = self.loved.astype(float)  # whole numbers of 32 bits would overflow here
        return self.both * float(self.members) / np.maximum(np.outer(loved, loved), 1)

    @property
    def fair(self) -> np.ndarray:
        return self.both / np.maximum(self.expected, 1e-9)


def _p(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(array.ctypes.data)


def chance_world(basket: np.ndarray, loved: np.ndarray, rounds: int = 500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solves the configuration model. Members with equally large baskets share one x, so it stays small.

    Returns the sizes of the baskets, how many members have each, and p (sizes x films).
    """
    size, many = np.unique(basket[basket > 0], return_counts=True)
    x, y = size / np.sqrt(loved.sum()), loved / np.sqrt(loved.sum())
    for _ in range(rounds):
        new_x = size / (y / (1 + np.outer(x, y))).sum(1)
        new_y = loved / ((many * new_x)[:, None] / (1 + np.outer(new_x, y))).sum(0)
        moved = max(np.abs(new_x / x - 1).max(), np.abs(new_y / y - 1).max())
        x, y = new_x, new_y
        if moved < 1e-7:
            break
    xy = np.outer(x, y)
    return size, many, xy / (1 + xy)


def count(r: Ratings, until: int, k: int = 3000) -> Pairs:
    """Counts the pairs among the k films loved most before a day, and what chance would have given."""
    end = cut(r, until)
    good = ((r.film_mark & 7) >= settings.LOVED) & (r.film_day < until)
    per_film = np.add.reduceat(good, r.film_start[:-1], dtype=np.int64)
    films = np.argsort(-per_film, kind="stable")[:k]
    place = np.full(r.films, -1, np.int32)
    place[films] = np.arange(k, dtype=np.int32)
    both, basket = np.zeros((k, k), np.int32), np.zeros(r.members, np.int32)
    cpp.library("pairs").pairs(
        r.members, _p(r.member_start), _p(end), _p(r.member_film), _p(r.member_mark), settings.LOVED, _p(place), k,
        _p(both), _p(basket),
    )  # fmt: skip
    loved = np.diag(both).copy().astype(np.int64)
    np.fill_diagonal(both, 0)
    _, many, p = chance_world(basket, loved)
    p = p.astype(np.float32)
    expected = (p * many[:, None].astype(np.float32)).T @ p
    square = p * p
    spread = expected - (square * many[:, None].astype(np.float32)).T @ square
    np.fill_diagonal(expected, 0)
    z = (both - expected) / np.sqrt(np.maximum(spread, 1e-6))
    np.fill_diagonal(z, 0)
    return Pairs(films, place, both, loved, int((basket > 0).sum()), expected, z)


def false_discoveries(z: np.ndarray, rate: float = 0.001) -> float:
    """The z above which a pair counts, so that at most `rate` of the pairs kept are chance (Benjamini-Hochberg)."""
    p = np.sort(norm.sf(z))
    passed = np.flatnonzero(p <= rate * np.arange(1, len(p) + 1) / len(p))
    return float(norm.isf(p[passed[-1]])) if len(passed) else np.inf


def table(pairs: Pairs, titles: list[str], at_least: int = 50, lift: float = 1.5) -> pd.DataFrame:
    """All rules A -> B with their measures, the strongest first."""
    i, j = np.where((pairs.both >= at_least) & (pairs.lift >= lift))
    n, both = pairs.members, pairs.both[i, j].astype(float)
    a, b = pairs.loved[i] / n, pairs.loved[j] / n
    confidence = both / pairs.loved[i]
    out = pd.DataFrame(
        {
            "if_loved": [titles[f] for f in pairs.films[i]],
            "then": [titles[f] for f in pairs.films[j]],
            "members": both.astype(int),
            "support": both / n,
            "confidence": confidence,
            "lift": pairs.lift[i, j],
            "conviction": (1 - b) / np.maximum(1 - confidence, 1e-9),
            "leverage": both / n - a * b,
            "fair_lift": pairs.fair[i, j],
            "z": pairs.z[i, j],
            "row": i,
            "column": j,
        }
    )
    return out.sort_values("fair_lift", ascending=False, ignore_index=True)
