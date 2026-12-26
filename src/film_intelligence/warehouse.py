"""The ratings as a DuckDB table, and the SQL files in sql/ as functions."""

from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from . import ratings, settings


def build(block: int = 10_000_000) -> None:
    """Writes the table `ratings` (one row per rating) and the table `films`."""
    settings.WAREHOUSE.unlink(missing_ok=True)
    r = ratings.load()
    with connect(write=True) as con:
        con.execute("CREATE TABLE ratings (member INTEGER, film SMALLINT, stars TINYINT, day DATE, exam BOOLEAN)")
        n = len(r.member_film)
        member_of = np.searchsorted(r.member_start, np.arange(0, n, block), side="right") - 1
        for first, member in zip(range(0, n, block), member_of):
            last = min(first + block, n)
            who = np.arange(member, r.members, dtype=np.int32)
            upto = np.searchsorted(r.member_start, last, side="left")
            lengths = np.clip(r.member_start[member + 1 : upto + 1], first, last) - np.clip(
                r.member_start[member:upto], first, last
            )
            part = {  # noqa: F841  (DuckDB reads it by its name)
                "member": np.repeat(who[: upto - member], lengths),
                "film": np.asarray(r.member_film[first:last]),
                "mark": np.asarray(r.member_mark[first:last]),
                "day": np.asarray(r.member_day[first:last]).astype(np.int32),
            }
            con.execute(
                "INSERT INTO ratings SELECT member, film, mark & 7, ?::DATE + day, mark & 8 > 0 FROM part",
                [settings.DAY_ZERO],
            )
        hidden = ratings.withheld()
        kept = {"member": hidden[:, 0], "film": hidden[:, 1], "day": hidden[:, 2]}  # noqa: F841
        con.execute(
            "CREATE TABLE withheld AS SELECT member, film::SMALLINT AS film, ?::DATE + day AS day FROM kept",
            [settings.DAY_ZERO],
        )
        names, years = ratings.titles()
        films = pd.DataFrame({"film": np.arange(len(names)), "title": names, "year": years})  # noqa: F841
        con.execute("CREATE TABLE films AS SELECT film::SMALLINT AS film, title, nullif(year, 0) AS year FROM films")


def connect(write: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(settings.WAREHOUSE), read_only=not write, config={"memory_limit": "1500MB", "threads": 6})


def ask(name: str, **values: object) -> pd.DataFrame:
    """The answer of sql/<name>.sql."""
    text = (settings.SQL / f"{name}.sql").read_text(encoding="utf-8")
    values = {k: date.fromisoformat(v) if isinstance(v, str) else v for k, v in values.items()}
    with connect() as con:
        return con.execute(text, values or None).df()


def check() -> pd.DataFrame:
    """The data checks. Raises if one of them finds a mistake."""
    found = ask("01_checks")
    if (found["wrong"] != 0).any():
        raise ValueError(f"The data checks failed:\n{found.to_string(index=False)}")
    return found
