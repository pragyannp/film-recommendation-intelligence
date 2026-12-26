"""What a place on the list costs: the ten films of every member when no film may be shown too often.

Left alone, the model gives most places to a few films, and a service would run out of their discs. The decision is
therefore an allocation with a limit on every film:

    max  sum over u, i of p_ui x_ui    with ten films per member and at most c members per film

Its dual gives every film a price q_i >= 0, and a member's list is simply the ten films with the highest
p_ui - q_i. A film that nobody fights for costs nothing, and a film that everybody would get has to earn its place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Prices:
    q: np.ndarray  # one price per film, in loved films
    path: list[float]  # how far the busiest film was over its limit in every round


def lists(p: np.ndarray, films: np.ndarray, q: np.ndarray, k: int = 10, block: int = 20_000) -> np.ndarray:
    """The k best films after the prices. p and films hold the candidates of every member, row by row."""
    out = np.empty((len(p), k), films.dtype)
    for a in range(0, len(p), block):
        worth = p[a : a + block] - q[films[a : a + block]]
        best = np.argpartition(-worth, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(worth, best, 1), axis=1, kind="stable")
        out[a : a + block] = np.take_along_axis(films[a : a + block], np.take_along_axis(best, order, 1), 1)
    return out


def solve(p: np.ndarray, films: np.ndarray, limit: float, count: int, k: int = 10, rounds: int = 150) -> Prices:
    """Raises the price of a film that is shown too often and lowers it when places stay free.

    limit is the largest share of the members who may see the same film.
    """
    most = limit * len(p)
    q = np.zeros(count, np.float32)
    step = float(np.median(p.max(1)))
    path = []
    total = np.zeros_like(q)
    kept = 0
    for r in range(rounds):
        shown = np.bincount(lists(p, films, q, k).ravel(), minlength=count)
        path.append(float(shown.max() / most))
        q = np.maximum(q + step / np.sqrt(1 + r) * np.clip(shown / most - 1, -1, 1) * 0.5, 0)
        if r >= rounds * 2 // 3:  # the mean of the last prices swings less than any single one
            total += q
            kept += 1
    return Prices(total / kept, path)
