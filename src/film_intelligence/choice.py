"""One recommendation out of several opinions: a conditional logit.

A member who has a free evening chooses among the films they haven't seen. The utility of film i for member u is

    V_ui = b1 decoder + b2 stars + b3 rules + b4 community + b5 segment + b6 lately
    P(u chooses i) = exp(V_ui) / sum of exp(V_uj) over the films on offer

and the weights b say how much each method adds once the others are known. They are estimated on members and
months that no other part of the model has learnt from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .exam import Exam

NAMES = ("decoder", "stars", "rules", "community", "segment", "lately")


@dataclass
class Logit:
    names: tuple[str, ...]
    b: np.ndarray
    error: np.ndarray  # standard errors, each member counted as one observation
    scale: np.ndarray  # one step of a feature is one standard deviation

    def utility(self, features: np.ndarray) -> np.ndarray:
        return features @ (self.b / self.scale).astype(np.float32)


def offers(exam: Exam, known_lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The films on offer for every member, namely what the methods put forward, and whether each was loved.

    Loved films that no method put forward are left out. Adding them would pair loved films the decoder thinks little
    of with its own favourites, and a good decoder would be punished for being good.
    Returns the member (as a row of the exam), the film, and whether it was loved. Members without a loved film
    among the offers say nothing about the weights and are dropped.
    """
    rows = np.arange(len(exam))[:, None] * 100_000
    key = np.unique(np.concatenate([(rows + films.astype(np.int64)).ravel() for films in known_lists]))
    owner = np.repeat(np.arange(len(exam)), np.diff(exam.truth_start))
    loved = np.isin(key, owner * 100_000 + exam.truth_film)
    member = key // 100_000
    keep = np.bincount(member, weights=loved, minlength=len(exam))[member] > 0
    return member[keep], (key % 100_000)[keep], loved[keep]


def fit(member: np.ndarray, x: np.ndarray, loved: np.ndarray, names: tuple[str, ...], rounds: int = 50) -> Logit:
    """Newton's method. A member's loved films share one vote, so that nobody counts more than anybody else.

    A full step can jump over the top of the likelihood, and it is therefore halved until the likelihood grows.
    """
    scale = x.std(0) + 1e-9
    x = (x / scale).astype(np.float64)
    first = np.flatnonzero(np.r_[True, member[1:] != member[:-1]])
    size = np.diff(np.r_[first, len(member)])
    number = np.repeat(np.arange(len(first)), size)
    vote = loved / np.add.reduceat(loved.astype(float), first)[number]

    def chances(b: np.ndarray) -> tuple[np.ndarray, float]:
        v = x @ b
        v -= np.maximum.reduceat(v, first)[number]
        whole = np.log(np.add.reduceat(np.exp(v), first))[number]
        return np.exp(v - whole), float(vote @ (v - whole))

    def slopes(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.add.reduceat(p[:, None] * x, first)
        return np.add.reduceat(vote[:, None] * x, first) - mean, (x * p[:, None]).T @ x - mean.T @ mean

    b = np.zeros(x.shape[1])
    p, likelihood = chances(b)
    slope, curve = slopes(p)  # one row per member, and the curvature of all of them together
    for _ in range(rounds):
        step = np.linalg.solve(curve + 1e-6 * np.eye(len(b)), slope.sum(0))
        new, higher = chances(b + step)
        while higher < likelihood and np.abs(step).max() > 1e-9:
            step /= 2
            new, higher = chances(b + step)
        b, p, likelihood = b + step, new, higher
        slope, curve = slopes(p)
        if np.abs(step).max() < 1e-7:
            break
    inside = np.linalg.pinv(curve)  # an opinion that never differs has no weight, and no error either
    error = np.sqrt(np.diag(inside @ (slope.T @ slope) @ inside))
    return Logit(names, b, error, scale)
