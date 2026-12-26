"""The whole way from the text files to a recommendation, on the invented catalogue."""

import json

import numpy as np
import pandas as pd
import pytest

from film_intelligence import monitor, names, pipeline, settings, warehouse
from film_intelligence.recommender import Recommender


@pytest.fixture(scope="module")
def ran(world, tmp_path_factory):
    small = {
        "D": 8, "D_STARS": 4, "STEPS": 150, "JOINT_STEPS": 40, "SEGMENTS": 3, "RULE_FILMS": 45,
        "REPORTS": tmp_path_factory.mktemp("reports"),
    }  # fmt: skip
    before = {k: getattr(settings, k) for k in small}
    for k, v in small.items():
        setattr(settings, k, v)
    warehouse.build()
    for step in ("learn", "weigh", "test", "segments", "price", "renew", "watch"):
        pipeline.run(step)
    pipeline.onboard(at_least=8)
    yield settings.REPORTS
    for k, v in before.items():
        setattr(settings, k, v)


def test_sql_counts_what_the_arrays_count(world, ran):
    r = world["r"]
    table = warehouse.ask("02_catalogue", until="2006-01-01").sort_values("film")
    assert (table["ratings"].to_numpy() == np.diff(r.film_start)).all()
    members = warehouse.ask("03_members", until="2005-09-01")
    assert not (members["went_quiet"] & (members["ratings_after"] > 0)).any()


def test_the_finished_model_beats_the_popularity_list(ran):
    table = pd.read_csv(ran / "exam.csv", index_col=0)
    assert table.loc["all methods", "per_1000"] > 1.1 * table.loc["popularity", "per_1000"]
    assert (table["helped"] <= 1).all()


def test_the_weights_come_from_the_validation_months_only(ran):
    first, second = (
        json.loads((pipeline.folder(d) / "small.json").read_text()) for d in (settings.VALIDATION[0], settings.TEST[0])
    )
    assert first["b"] == second["b"]
    assert first["today"] == settings.day(settings.VALIDATION[0]) < second["today"]


def test_a_limit_is_kept(ran):
    table = pd.read_csv(ran / "price_of_a_place.csv").set_index("limit")
    assert table.loc[1.0, "films_with_a_price"] == 0
    assert table.loc[0.2, "busiest_film"] < table.loc[1.0, "busiest_film"]


def test_the_alarm_rings_when_the_advantage_is_gone(ran):
    months = pd.read_csv(ran / "months.csv")
    assert (months.query("list == 'popularity'")["gain"] == 0).all()
    old = pd.DataFrame({"gain": [0.10, 0.05, 0.01], "gain_low": [0.09, 0.03, 0.0], "gain_high": [0.11, 0.07, 0.02]})
    assert list(monitor.verdict(old, promised=0.1)["verdict"]) == ["trust", "watch closely", "learn again"]


def test_the_service_follows_the_taste(world, ran):
    from fastapi.testclient import TestClient

    from film_intelligence import api

    taste = world["film"]
    loved = [int(f) + 1 for f in np.flatnonzero(taste == 1)[:4]]
    not_loved = [int(f) + 1 for f in np.flatnonzero(taste == 2)[:3]]
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/films", params={"search": "film 12"}).json()[0]["film"] == 12
        said = client.post(
            "/recommend", json={"loved": loved, "not_loved": not_loved, "count": 6, "limit": False}
        ).json()
        got = [f["film"] for f in said["films"]]
        assert not set(got) & set(loved + not_loved)
        assert np.mean([taste[f - 1] == 1 for f in got]) > 0.5
        because = [f["because_of"]["film"] for f in said["films"] if f["because_of"]]
        assert because and set(because) <= set(loved)
        assert client.post("/recommend", json={"loved": [3], "not_loved": [3]}).status_code == 422
        assert client.post("/recommend", json={"loved": [99999]}).status_code == 422
        assert len(client.post("/recommend", json={}).json()["films"]) == settings.SLOTS


def test_a_reason_is_what_the_recommendation_loses_without_a_film(world, ran):
    m = Recommender.load(pipeline.folder(settings.TEST[0]))
    loved = [int(f) for f in np.flatnonzero(world["film"] == 1)[:3]]
    films = np.setdiff1d(np.arange(20), loved)[:5]
    table = m.reasons(loved, [], films)
    v, w = (m.utility(m.views(*m.newcomer(told, []))[0])[0] for told in (loved, loved[1:]))
    share = [np.log(np.exp(x[films]) / np.exp(x[np.isfinite(x)]).sum()) for x in (v, w)]
    assert table.shape == (3, 5)
    assert table[0] == pytest.approx(share[0] - share[1], abs=1e-3)


def test_a_name_follows_its_films_and_not_their_number():
    films = pd.DataFrame(
        {
            "segment": [0, 0, 1, 1, 2], "kind": "typical", "lift": [3.0, 2.0, 2.5, 2.0, 1.5],
            "title": ["Hitch", "Cellular", "Clerks", "Snatch", "Something else"],
        }
    )  # fmt: skip
    assert names.segments(films) == ["New releases", "Modern cult films", "Around Something else"]
    label = np.array([1, 0, 1])
    said = names.communities(np.array([2, 0, 1]), label, ["Pulp Fiction", "Unknown", "Another"])
    assert [c["name"] for c in said] == ["Cult and modern classics", "Around Another"]
