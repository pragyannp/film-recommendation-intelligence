"""Alternating Least Squares: how would a member rate a film, and would they reach for it at all?

`stars` is the model of the first version, mu + b_u + b_i + p_u'q_i, on all ratings instead of a sample.
`choices` is the same method on the question whether a film is loved, among all films and not only the rated ones.
The sums run in cpp/als.cpp.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np

from . import cpp, settings
from .ratings import Ratings

F, I = ctypes.c_float, ctypes.c_int


def _p(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(array.ctypes.data)


@dataclass
class Factors:
    """One vector for each member and film. With stars, the last number is the bias."""

    members: np.ndarray
    films: np.ndarray
    mu: float = 0.0
    path: list[dict[str, float]] = field(default_factory=list)


def _side(r: Ratings, of_members: bool, d: int, y: np.ndarray, x: np.ndarray, **k: float) -> None:
    c = cpp.library("als")
    start, other, mark, day = (
        (r.member_start, r.member_film, r.member_mark, r.member_day)
        if of_members
        else (r.film_start, r.film_member, r.film_mark, r.film_day)
    )
    c.side(
        ctypes.c_int64(len(x)), ctypes.c_int64(len(y)), d, _p(start), _p(other), int(not of_members), _p(mark), _p(day),
        I(int(k["until"])), I(int(k["exam"])), settings.LOVED, F(k["mu"]), F(k["ridge"]), F(k["weight_all"]),
        F(k["half_life"]), _p(y), _p(x),
    )  # fmt: skip


def fit(
    r: Ratings,
    until: int,
    d: int = 32,
    rounds: int = 15,
    ridge: float = 0.05,
    weight_all: float = 0.0,
    half_life: float = 0.0,
    exam: bool = True,
    judge: tuple[int, int, bool] | None = None,
    seed: int = settings.SEED,
) -> Factors:
    """Learns from every rating before the day `until`.

    exam=False leaves the ratings of the contest's own exam out. judge=(from, until, exam only) writes down the
    error after every round.
    """
    stars = weight_all <= 0
    width = d + 1 if stars else d
    rng = np.random.default_rng(seed)
    q = rng.normal(0, 0.1 if stars else 1 / np.sqrt(d), (r.films, width)).astype(np.float32)
    p = np.zeros((r.members, width), np.float32)
    mu = 0.0
    if stars:
        known = r.member_day < until
        if not exam:
            known &= (r.member_mark & 8) == 0
        mu = float(np.mean(r.member_mark[known] & 7))
        q[:, -1] = 0
    k = {
        "until": until, "exam": exam, "mu": mu, "ridge": ridge, "weight_all": max(weight_all, 0.0),
        "half_life": half_life,
    }  # fmt: skip
    model = Factors(p, q, mu)
    for number in range(1, rounds + 1):
        _side(r, True, width, q, p, **k)
        _side(r, False, width, p, q, **k)
        if judge:
            model.path.append({"round": number, **error(r, model, *judge)})
    _side(r, True, width, q, p, **k)
    return model


def error(r: Ratings, model: Factors, first: int, until: int, exam: bool = False) -> dict[str, float]:
    """RMSE and MAE in stars on the ratings of a period, or on the contest's own exam."""
    out = np.zeros(3)
    cpp.library("als").error(
        ctypes.c_int64(r.members), model.films.shape[1], _p(r.member_start), _p(r.member_film), _p(r.member_mark),
        _p(r.member_day), first, until, int(exam), F(model.mu), _p(model.members), _p(model.films), _p(out),
    )  # fmt: skip
    return {"rmse": float(out[0]), "mae": float(out[1]), "ratings": int(out[2])}
