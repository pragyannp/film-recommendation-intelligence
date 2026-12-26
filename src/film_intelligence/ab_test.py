"""The A/B test: planned here on the members' own past, and still waiting for a service to run it.

The exam says how often the model foretells a love. Only a test can say whether a list causes one: half of the
members, drawn at random, keep the popular list (A), and the other half get their own (B). Both groups are judged by
all the films they loved, whether these stood on a list or not. Counting only the films on the list would praise the
model for what a member would have found anyway.

Two things can be learnt before the test begins, since the past contains many two months in which nothing was changed:
how many members it needs, and whether its arithmetic raises a false alarm as seldom as it promises.
"""

from __future__ import annotations

from datetime import timedelta
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import settings
from .ratings import STARS, Ratings, cut

WEEKS = 8
CAP = 100  # films a single member can add to the result: one evening of rating everything shouldn't decide a test


def diary(r: Ratings, start: str = settings.VALIDATION[0], weeks: int = WEEKS) -> tuple[np.ndarray, np.ndarray]:
    """For everybody active before `start`: the films loved in every week after it, and in as many weeks before it.

    Active means a rating in the 90 days before, and at least five in all. The weeks lie in July and August, so that
    the plan doesn't look at the months of the exam.
    """
    day = settings.day(start)
    first, begin, end = (cut(r, d) for d in (day - 90, day, day + 7 * weeks))
    who = np.flatnonzero((begin > first) & (begin - np.asarray(r.member_start[:-1]) >= settings.ENOUGH_HISTORY))
    lengths = (end - first)[who]
    owner = np.repeat(np.arange(len(who)), lengths)
    at = np.repeat(first[who] - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths) + np.arange(lengths.sum())
    when = np.asarray(r.member_day)[at].astype(np.int64) - day
    loved = (np.asarray(r.member_mark)[at] & STARS) >= settings.LOVED
    past = loved & (when < 0) & (when >= -7 * weeks)
    then = loved & (when >= 0)
    after = np.bincount(owner[then] * weeks + when[then] // 7, minlength=len(who) * weeks).reshape(len(who), weeks)
    return after.astype(np.float32), np.bincount(owner[past], minlength=len(who)).astype(np.float32)


def adjust(y: np.ndarray, past: np.ndarray) -> np.ndarray:
    """CUPED: takes out of the result what the member's own past already explains. The mean stays where it is.

    The past was over before the test began, so that no list can have changed it, and the adjustment is fair to both
    groups. Economists know it as the regression of the result on its value before the experiment.
    """
    x = past - past.mean()
    return y - np.tensordot(x, y, axes=(0, 0)) / (x @ x) * (x if y.ndim == 1 else x[:, None])


def members_per_group(deviation: float, effect: float, power: float = 0.8, level: float = 0.05) -> int:
    """How many members each group needs, so that a true effect of this size is found with the given power."""
    z = NormalDist().inv_cdf(1 - level / 2) + NormalDist().inv_cdf(power)
    return int(np.ceil(2 * (z * deviation / effect) ** 2))


def smallest_effect(deviation: float, members: int, power: float = 0.8, level: float = 0.05) -> float:
    """The same question from the other side: the effect that groups of this size can still find."""
    z = NormalDist().inv_cdf(1 - level / 2) + NormalDist().inv_cdf(power)
    return float(z * deviation * np.sqrt(2 / members))


def compare(a: np.ndarray, b: np.ndarray, level: float = 0.05) -> dict[str, float]:
    """The answer of the test: how much more group B loves than group A, with its range and the p value."""
    gain, error = b.mean() - a.mean(), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z = NormalDist()
    wide = z.inv_cdf(1 - level / 2) * error
    return {"gain": float(gain), "low": float(gain - wide), "high": float(gain + wide), "p": 2 * z.cdf(-abs(gain) / error)}


def result(weekly: np.ndarray, past: np.ndarray, cap: float = CAP) -> np.ndarray:
    """What the test looks at, week by week: the films loved so far, capped, without what the past explains."""
    return adjust(np.minimum(np.cumsum(weekly, axis=1, dtype=np.float32), cap), np.minimum(past, cap))


def rehearsal(so_far: np.ndarray, times: int = 10_000, level: float = 0.05, seed: int = settings.SEED) -> np.ndarray:
    """An A/A test, many times over: two halves drawn at random, and no change at all between them.

    Returns two rows with one number for every week: how often the test announces a winner when it is read in this week
    alone, and when it has been read in every week until then and stopped at the first good news.
    """
    total = so_far - so_far.mean(0)
    n = len(total)
    scale = total.std(0) * np.sqrt(n)
    limit = NormalDist().inv_cdf(1 - level / 2)
    rng = np.random.default_rng(seed)
    rings = np.zeros((2, total.shape[1]))
    for a in range(0, times, 50):
        size = min(50, times - a)
        side = np.unpackbits(rng.integers(0, 256, (size, n // 8 + 1), dtype=np.uint8), axis=1)[:, :n]
        ringing = np.abs((2 * side.astype(np.float32) - 1) @ total) / scale > limit
        rings += ringing.sum(0), np.logical_or.accumulate(ringing, axis=1).sum(0)
    return rings / times


def plan(r: Ratings, effects: tuple[float, ...] = (0.01, 0.02, 0.05)) -> dict:
    """Everything a service has to know before the first member is drawn."""
    weekly, past = diary(r)
    so_far = result(weekly, past)
    full = weekly.sum(1)
    capped = np.minimum(full, CAP)
    ways = {"every film": full, "at most 100": capped, "and their own past": so_far[:, -1]}
    rows = [
        {"more loved films": e, **{k: members_per_group(float(y.std(ddof=1)), e * float(y.mean())) for k, y in ways.items()}}
        for e in effects
    ]  # fmt: skip
    smallest = smallest_effect(float(so_far[:, -1].std(ddof=1)), len(full) // 2) / float(capped.mean())
    alone, watched = rehearsal(so_far)
    first = settings.VALIDATION[0]
    return {
        "from": first, "until": str((pd.Timestamp(first) + timedelta(weeks=WEEKS)).date()), "weeks": WEEKS,
        "members": len(full), "loved": float(capped.mean()), "capped": float((full > CAP).mean()),
        "correlation": float(np.corrcoef(capped, np.minimum(past, CAP))[0, 1]), "sizes": rows,
        "smallest_effect_with_everybody": smallest,
        "false_alarms_read_once": alone.tolist(), "false_alarms_read_every_week": watched.tolist(),
    }  # fmt: skip
