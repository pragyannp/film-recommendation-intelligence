"""The evals: what a model must show before it may choose anybody's ten films, and what it must keep showing after.

They read the tables in reports/ and need neither the ratings nor a trained model, so that they run in a second and
on every change of the code. A failed eval says what happens next:

    release    the new model stays at home, and the present list stays in use
    members    the model may be used, but these members get the list of the most loved films
    month      the model has to learn again

I set the limits after I had seen the results of September and October. For the present model they are therefore a
description, and only for the next one are they an exam.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import monitor, settings

WORTH = 0.05  # a list for every member is more work than one list for all, and has to help 5 members in 100 more
CENTRE = 0.02  # what the encoder-decoder has to add to all the other methods
HONEST = 0.03  # how far the promised chance may lie above the kept one


def before(reports: Path) -> pd.DataFrame:
    """The evals before a release."""
    told = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    gaps = told["exam"]["gaps"]
    popular = told["exam"]["table"]["popularity"]["helped"]
    history = pd.read_csv(reports / "exam_by_history.csv", index_col=0)
    gain = history["all methods"] - history["popularity"]
    price = pd.read_csv(reports / "price_of_a_place.csv").set_index("limit").loc[settings.LIMIT]
    new = pd.read_csv(reports / "onboarding.csv")
    asked = new[(new["asked about"] == "most loved films") & (new["films"] == 40)]["helped"].iloc[0]
    silent = new[new["asked about"] == "nothing"]["helped"].iloc[0]
    promised, kept = told["calibration"][-1]
    rows = [
        ("Helps more members than the popular list", gaps["all methods vs popularity"]["helped"][1], ">=", WORTH, "release"),
        ("The encoder-decoder adds to the other methods", gaps["all methods vs without the encoder-decoder"]["helped"][1], ">=", CENTRE, "release"),
        ("The highest chances are kept", promised - kept, "<=", HONEST, "release"),
        ("Every length of history gains", gain.min(), ">=", 0.0, "release"),
        ("No film crowds out the others", price["busiest_film"], "<=", settings.LIMIT + 0.001, "release"),
        ("The lists still help with that limit", price["helped"] - popular, ">=", WORTH, "release"),
        ("New members gain from forty questions", asked - silent, ">=", 0.0, "members"),
    ]  # fmt: skip
    return _judge(rows)


def after(reports: Path) -> pd.DataFrame:
    """The evals of every month. The model of September stays in use until it fails, then the newly learnt one follows."""
    months = pd.read_csv(reports / "months.csv")
    old = months[months["list"] == "files up to date"].reset_index(drop=True)
    new = months[months["list"] == "learnt again"].reset_index(drop=True)
    promised = old["gain"].iloc[0]
    rows = []
    for name, table in (("learnt on 1 September", old), ("learnt again on 1 November", new)):
        for m in monitor.verdict(table, promised).itertuples():
            month = pd.Timestamp(m.month).strftime("%B")
            rows.append((f"{month}, {name}", m.gain_high, ">=", m.limit, "month"))
    return _judge(rows)


def _judge(rows: list[tuple]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["eval", "value", "rule", "limit", "decides"])
    good = (out["value"] >= out["limit"]).where(out["rule"] == ">=", out["value"] <= out["limit"])
    out["passed"] = good.astype(bool)
    return out


def may_be_released(table: pd.DataFrame) -> bool:
    """False as soon as one eval that decides about the release has failed."""
    return bool(table.loc[table["decides"] == "release", "passed"].all())


def run() -> pd.DataFrame:
    table = pd.concat([before(settings.REPORTS), after(settings.REPORTS)], ignore_index=True)
    table.to_csv(settings.REPORTS / "evals.csv", index=False, lineterminator="\n")
    for row in table.itertuples():
        print(f"{'pass' if row.passed else 'FAIL'}  {row.eval}: {100 * row.value:+.1f} points ({row.rule} {100 * row.limit:.1f})")
    if not may_be_released(table):
        raise SystemExit("The model may not be released.")
    return table
