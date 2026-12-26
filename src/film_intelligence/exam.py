"""The exam: ten films for every member, chosen before a date and judged by what the member loved after it.

A film counts as found if it stands on the list and the member gave it four or five stars in the period. Films a
member had already rated can't be recommended again. The whole catalogue competes, not only the films a member
rated later, which is what made the 87% of the first version so high.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import settings
from .ratings import STARS, Ratings, cut


@dataclass(frozen=True)
class Exam:
    """The members to judge, what they had rated before, and what they loved in the period."""

    first: int
    until: int
    who: np.ndarray  # member numbers
    known: np.ndarray  # ratings before the period, per member in `who`
    truth_start: np.ndarray
    truth_film: np.ndarray  # loved in the period

    def __len__(self) -> int:
        return len(self.who)

    def part(self, size: int, seed: int = settings.SEED) -> Exam:
        """A random part of the members, for quick trials."""
        if size >= len(self):
            return self
        return self.only(np.sort(np.random.default_rng(seed).choice(len(self), size, replace=False)))

    def only(self, rows: np.ndarray) -> Exam:
        lengths = np.diff(self.truth_start)[rows]
        start = np.concatenate([[0], np.cumsum(lengths)])
        films = np.concatenate([self.truth_film[self.truth_start[k] : self.truth_start[k + 1]] for k in rows])
        return Exam(self.first, self.until, self.who[rows], self.known[rows], start, films)


def make(r: Ratings, period: tuple[str, str], at_least: int = settings.ENOUGH_HISTORY) -> Exam:
    first, until = (settings.day(d) for d in period)
    a, b = cut(r, first), cut(r, until)
    known = a - np.asarray(r.member_start[:-1])
    who, starts, films = [], [0], []
    for u in np.flatnonzero((known >= at_least) & (b > a)):
        loved = r.member_film[a[u] : b[u]][(r.member_mark[a[u] : b[u]] & STARS) >= settings.LOVED]
        if len(loved):
            who.append(u)
            films.append(np.asarray(loved))
            starts.append(starts[-1] + len(loved))
    who = np.array(who)
    return Exam(first, until, who, known[who], np.array(starts), np.concatenate(films))


def top(v: np.ndarray, k: int) -> np.ndarray:
    """The k best films of every row, the best first."""
    k = min(k, v.shape[1])
    best = np.argpartition(-v, k - 1, axis=1)[:, :k]
    return np.take_along_axis(best, np.argsort(-np.take_along_axis(v, best, 1), axis=1, kind="stable"), 1)


def lists(r: Ratings, exam: Exam, score: Callable[[np.ndarray], np.ndarray], k: int = 10, block: int = 1024):
    """The k best films for every member of the exam, without the films already rated. score(members) -> members x films."""
    out = np.empty((len(exam), k), np.int16)
    for a in range(0, len(exam), block):
        who = exam.who[a : a + block]
        s = np.array(score(who), dtype=np.float32)
        for row, u in enumerate(who):
            from_ = r.member_start[u]
            s[row, r.member_film[from_ : from_ + exam.known[a + row]]] = -np.inf
        out[a : a + block] = top(s, k)
    return out


def hits(exam: Exam, best: np.ndarray) -> np.ndarray:
    """True where a recommended film was loved in the period."""
    owner = np.repeat(np.arange(len(exam)), np.diff(exam.truth_start))
    truth = np.sort(owner * 100_000 + exam.truth_film)
    asked = np.arange(len(exam))[:, None] * 100_000 + best.astype(np.int64)
    at = np.minimum(np.searchsorted(truth, asked), len(truth) - 1)
    return truth[at] == asked


def measure(exam: Exam, best: np.ndarray) -> pd.DataFrame:
    """One row per member: loved films found, whether there was one, average precision, and the NDCG."""
    found = hits(exam, best)
    k = best.shape[1]
    loved = np.minimum(np.diff(exam.truth_start), k)
    place = np.arange(1, k + 1)
    precision = np.cumsum(found, axis=1) / place
    gain = 1 / np.log2(place + 1)
    return pd.DataFrame(
        {
            "found": found.sum(1),
            "helped": found.any(1),
            "ap": (precision * found).sum(1) / loved,
            "ndcg": (found * gain).sum(1) / np.cumsum(gain)[loved - 1],
        }
    )


def summary(exam: Exam, best: np.ndarray, popular_rank: np.ndarray | None = None, films: int = 17_770) -> dict:
    """The numbers of a table: members helped, loved films per 1,000 places, MAP, NDCG and reach."""
    m = measure(exam, best)
    shown = np.bincount(best.ravel(), minlength=films)
    out = {
        "members": len(exam),
        "helped": float(m["helped"].mean()),
        "per_1000": float(m["found"].mean() / best.shape[1] * 1000),
        "map": float(m["ap"].mean()),
        "ndcg": float(m["ndcg"].mean()),
        "films_shown": int((shown > 0).sum()),
        "gini": gini(shown),
    }
    if popular_rank is not None:
        out["tail"] = float((popular_rank[best] >= 617).mean())  # outside the few films with half of all ratings
    return out


def gini(counts: np.ndarray) -> float:
    """0 when every film is shown equally often, close to 1 when a few films take every place."""
    x = np.sort(np.asarray(counts, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def range_of_difference(a: np.ndarray, b: np.ndarray, times: int = 1000, seed: int = settings.SEED) -> tuple:
    """The mean of a - b over members, with the middle 95% of a thousand redrawn sets of members."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(times)]
    return float(d.mean()), *(float(q) for q in np.quantile(means, [0.025, 0.975]))
