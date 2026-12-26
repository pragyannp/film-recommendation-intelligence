"""The evals stop a model that isn't good enough, and the A/B test finds what is there and nothing else."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from film_intelligence import ab_test, evals, settings
from film_intelligence import ratings as store

REPORTS = settings.ROOT / "reports"


def test_the_present_model_passes_and_a_weak_one_does_not(tmp_path):
    for name in ("metrics.json", "exam_by_history.csv", "price_of_a_place.csv", "onboarding.csv"):
        shutil.copy(REPORTS / name, tmp_path / name)
    assert evals.may_be_released(evals.before(tmp_path))
    told = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    told["exam"]["gaps"]["all methods vs without the encoder-decoder"]["helped"] = [0.03, 0.01, 0.05]
    (tmp_path / "metrics.json").write_text(json.dumps(told), encoding="utf-8")
    weak = evals.before(tmp_path)
    assert not evals.may_be_released(weak)
    assert list(weak.loc[~weak["passed"] & (weak["decides"] == "release"), "eval"]) == [
        "The encoder-decoder adds to the other methods"
    ]


def test_failing_for_new_members_alone_does_not_stop_a_release():
    table = pd.DataFrame({"decides": ["release", "members"], "passed": [True, False]})
    assert evals.may_be_released(table)


def test_the_old_model_fails_in_november_and_the_new_one_passes():
    table = evals.after(REPORTS).set_index("eval")["passed"]
    assert table["October, learnt on 1 September"]
    assert not table["November, learnt on 1 September"]
    assert table["November, learnt again on 1 November"]


def _members(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Invented members whose past explains a good part of what they love next."""
    rng = np.random.default_rng(seed)
    pace = rng.gamma(1.5, 0.6, n)
    return rng.poisson(pace[:, None], (n, 8)).astype(np.float32), rng.poisson(8 * pace).astype(np.float32)


def test_the_past_makes_the_result_calmer_and_leaves_its_mean_alone():
    weekly, past = _members(20_000, 1)
    y = weekly.sum(1)
    calm = ab_test.adjust(y, past)
    assert calm.mean() == pytest.approx(y.mean(), abs=1e-3)
    assert calm.var() == pytest.approx(y.var() * (1 - np.corrcoef(y, past)[0, 1] ** 2), rel=1e-3)


def test_so_many_members_find_the_effect_as_often_as_promised():
    rng = np.random.default_rng(2)
    n = ab_test.members_per_group(deviation=3.0, effect=0.3)
    assert n == pytest.approx(2 * (2.8016 * 10) ** 2, rel=1e-3)
    assert ab_test.smallest_effect(3.0, n) == pytest.approx(0.3, rel=1e-3)
    found = [ab_test.compare(rng.normal(5, 3, n), rng.normal(5.3, 3, n))["low"] > 0 for _ in range(600)]
    assert np.mean(found) == pytest.approx(0.8, abs=0.06)


def test_an_unchanged_world_rings_seldom_when_read_once_and_often_when_read_every_week():
    weekly, past = _members(6_000, 3)
    alone, watched = ab_test.rehearsal(ab_test.result(weekly, past), times=1500)
    assert np.allclose(alone, 0.05, atol=0.02)
    assert watched[0] == alone[0]
    assert watched[-1] > 2 * alone[-1]


def test_one_busy_evening_cannot_decide_a_test():
    weekly, past = np.zeros((4, 8), np.float32), np.array([0, 1, 0, 1], np.float32)
    weekly[0, 2] = 5000
    assert ab_test.result(weekly, past, cap=100).max() <= 100


def test_the_diary_counts_only_loved_films_of_active_members(world):
    r = world["r"]
    weekly, past = ab_test.diary(r, start="2005-07-01", weeks=8)
    day = settings.day("2005-07-01")
    loved = (np.asarray(r.member_mark) & store.STARS) >= settings.LOVED
    when = np.asarray(r.member_day)
    owner = np.repeat(np.arange(r.members), np.diff(r.member_start))
    seen = when < day
    active = (np.bincount(owner[seen & (when >= day - 90)], minlength=r.members) > 0) & (
        np.bincount(owner[seen], minlength=r.members) >= settings.ENOUGH_HISTORY
    )
    keep = loved & active[owner]
    assert len(weekly) == active.sum() > 0
    assert weekly.sum() == (keep & (when >= day) & (when < day + 56)).sum() > 0
    assert past.sum() == (keep & (when < day) & (when >= day - 56)).sum() > 0
