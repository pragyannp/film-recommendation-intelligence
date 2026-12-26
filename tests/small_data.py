"""A small invented catalogue in the file format of the Netflix Prize, with tastes we have planted ourselves.

The real ratings may not be passed on, so every test runs on this one.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

FILMS, MEMBERS, TASTES = 60, 900, 3


def write(folder: Path, seed: int = 3) -> dict[str, np.ndarray]:
    """Writes the files and returns the planted taste of every member and film."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    film_taste = np.arange(FILMS) % TASTES
    member_taste = rng.integers(0, TASTES, MEMBERS)
    fame = 1 / (1 + np.arange(FILMS) // TASTES)
    ids = np.sort(rng.choice(np.arange(6, 2_649_429), MEMBERS, replace=False))
    begin = date(2003, 1, 1)
    rows: list[list[tuple[int, int, str]]] = [[] for _ in range(FILMS)]
    for u in range(MEMBERS):
        chance = fame * np.where(film_taste == member_taste[u], 8.0, 1.0)
        seen = rng.choice(FILMS, rng.integers(12, 26), replace=False, p=chance / chance.sum())
        for f in seen:
            likes = film_taste[f] == member_taste[u]
            stars = int(np.clip(round(rng.normal(4.4 if likes else 2.4, 0.7)), 1, 5))
            day = begin + timedelta(days=int(rng.integers(0, 1094)))
            rows[f].append((int(ids[u]), stars, day.isoformat()))
    halves = np.array_split(np.arange(FILMS), 2)
    for number, films in enumerate(halves, 1):
        lines = []
        for f in films:
            lines.append(f"{f + 1}:")
            lines += [f"{i},{s},{d}" for i, s, d in rows[f]]
        (folder / f"combined_data_{number}.txt").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    titles = [f"{f + 1},{1950 + f % 50 if f else 'NULL'},Film {f + 1}, with a comma" for f in range(FILMS)]
    (folder / "movie_titles.csv").write_text("\n".join(titles) + "\n", encoding="latin-1")
    exam = []
    for f in range(FILMS):
        exam += [f"{f + 1}:"] + [str(i) for i, _, _ in rows[f][::10]]
    (folder / "probe.txt").write_text("\n".join(exam) + "\n", encoding="ascii")
    return {"member": member_taste, "film": film_taste, "ids": ids, "ratings": sum(map(len, rows))}
