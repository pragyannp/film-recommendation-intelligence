"""The ratings: read once from the text files, then opened in an instant from the disk.

Customer numbers are dropped here. From this point on a member is only a position between 0 and 480,188,
and nothing that is written into the reports or the website speaks about a single member.
"""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from . import cpp, settings

FILMS = 17_770
IDS = 1 << 22
STARS, EXAM = 0b0111, 0b1000  # how a mark is read: three bits for the stars, one for the contest's own exam


@dataclass(frozen=True)
class Ratings:
    """All ratings, once by film and once by member. `*_start[k]:*_start[k + 1]` are the ratings of k."""

    film_start: np.ndarray
    film_member: np.ndarray
    film_mark: np.ndarray
    film_day: np.ndarray
    member_start: np.ndarray
    member_film: np.ndarray
    member_mark: np.ndarray
    member_day: np.ndarray

    @property
    def films(self) -> int:
        return len(self.film_start) - 1

    @property
    def members(self) -> int:
        return len(self.member_start) - 1


def _p(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(array.ctypes.data)


def _new(name: str, length: int, kind: type) -> np.memmap:
    return np.lib.format.open_memmap(settings.STORE / f"{name}.npy", mode="w+", dtype=kind, shape=(length,))


def read(raw: Path | None = None, films: int = FILMS) -> dict[str, int]:
    """Text files -> arrays. Takes about a minute and is needed once."""
    raw = raw or settings.RAW
    files = sorted(raw.glob("combined_data_*.txt"))
    if not files:
        raise FileNotFoundError(f"No combined_data_*.txt in {raw}. See data/README.md.")
    settings.STORE.mkdir(parents=True, exist_ok=True)
    c = cpp.library("read")
    for name in ("count", "fill", "mark_exam"):
        getattr(c, name).restype = ctypes.c_int64
    names = [os.fsencode(f) for f in files]

    def first(name: bytes):
        per_film, seen = np.zeros(films, np.int64), np.zeros(IDS, np.uint8)
        got = c.count(name, _p(per_film), films, _p(seen))
        if got < 0:
            raise ValueError(f"{os.fsdecode(name)} doesn't look like a file of the Netflix Prize (code {got})")
        return per_film, seen

    with ThreadPoolExecutor(4) as pool:
        looks = list(pool.map(first, names))
    film_start = np.concatenate([[0], np.cumsum(sum(p for p, _ in looks))])
    ids = np.flatnonzero(np.bitwise_or.reduce([s for _, s in looks]))
    member_of = np.full(IDS, -1, np.int32)
    member_of[ids] = np.arange(len(ids), dtype=np.int32)
    n = int(film_start[-1])

    member, mark, day = _new("film_member", n, np.int32), _new("film_mark", n, np.uint8), _new("film_day", n, np.int16)
    zero = settings.DAY_ZERO.toordinal() - 719163  # counted from 1970, as the C++ does

    def second(name: bytes) -> int:
        return c.fill(name, _p(film_start), _p(member_of), zero, _p(member), _p(mark), _p(day))

    with ThreadPoolExecutor(4) as pool:
        written = sum(pool.map(second, names))
    if written != n:
        raise ValueError(f"{written:,} of {n:,} ratings could be read")
    exam = raw / "probe.txt"
    marked = (
        c.mark_exam(os.fsencode(exam), _p(film_start), _p(member_of), len(ids), _p(member), _p(mark))
        if exam.exists()
        else 0
    )

    withheld = _withheld(raw / "qualifying.txt", member_of)
    np.save(settings.STORE / "withheld.npy", withheld)

    per_member = np.bincount(member, minlength=len(ids))
    member_start = np.concatenate([[0], np.cumsum(per_member)]).astype(np.int64)
    out = _new("member_film", n, np.int16), _new("member_mark", n, np.uint8), _new("member_day", n, np.int16)
    c.by_member(films, len(ids), _p(film_start), _p(member), _p(mark), _p(day), _p(member_start), *(_p(a) for a in out))
    np.save(settings.STORE / "film_start.npy", film_start)
    np.save(settings.STORE / "member_start.npy", member_start)
    for array in (member, mark, day, *out):
        array.flush()
    return {"ratings": n, "members": len(ids), "films": films, "exam": int(marked), "withheld": len(withheld)}


def _withheld(path: Path, member_of: np.ndarray) -> np.ndarray:
    """The ratings whose stars the contest kept to itself: member, film and day, without the stars.

    A quarter of what was rated in December 2005 is only here. Without it, many members would seem to have left.
    """
    rows = []
    film = -1
    if path.exists():
        zero = settings.DAY_ZERO.toordinal()
        days: dict[str, int] = {}
        for line in path.read_text(encoding="ascii").split():
            if line[-1] == ":":
                film = int(line[:-1]) - 1
            else:
                number, when = line.split(",")
                if when not in days:
                    days[when] = date.fromisoformat(when).toordinal() - zero
                rows.append((member_of[int(number)], film, days[when]))
    return np.array(rows, np.int32).reshape(-1, 3)


def withheld() -> np.ndarray:
    return np.load(settings.STORE / "withheld.npy")


def load() -> Ratings:
    """The ratings, left on the disk until they are looked at."""
    names = Ratings.__dataclass_fields__
    return Ratings(*(np.load(settings.STORE / f"{name}.npy", mmap_mode="r") for name in names))


def cut(r: Ratings, day: int) -> np.ndarray:
    """For every member, where the ratings before a day end (in the arrays ordered by member)."""
    end = np.empty(r.members, np.int64)
    cpp.library("read").cut(r.members, _p(r.member_start), _p(r.member_day), int(min(day, 32_000)), _p(end))
    return end


def loved_by_day(r: Ratings) -> np.ndarray:
    """How often every film was loved on every day: films x days. Counted once and kept."""
    path = settings.STORE / "loved_by_day.npy"
    if not path.exists():
        days = int(np.max(r.film_day)) + 1
        table = np.zeros((r.films, days), np.uint16)
        for f in range(r.films):
            a, b = r.film_start[f], r.film_start[f + 1]
            good = (r.film_mark[a:b] & STARS) >= settings.LOVED
            table[f] = np.bincount(r.film_day[a:b][good], minlength=days)
        np.save(path, table)
    return np.load(path, mmap_mode="r")


def titles(raw: Path | None = None) -> tuple[list[str], np.ndarray]:
    """Title and year of every film. A title may contain commas, so a line is only cut twice.

    The first version read the file as an ordinary CSV and lost the 336 titles with a comma in them.
    """
    names, years = [""] * FILMS, np.zeros(FILMS, np.int16)
    text = ((raw or settings.RAW) / "movie_titles.csv").read_text(encoding="latin-1")
    for line in text.splitlines():
        number, year, title = line.split(",", 2)
        names[int(number) - 1] = title.strip()
        years[int(number) - 1] = 0 if year == "NULL" else int(year)
    return names, years
