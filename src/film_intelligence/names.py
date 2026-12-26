"""Plain names for what the models find. Louvain and the encoder-decoder only number their groups.

I read the films of every group and wrote the names down once. A name is tied to films and never to a number, so that
it still finds its group when the training is repeated and the numbers have changed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# A community carries the first of these names whose film lies in it.
COMMUNITIES = (
    ("Cult and modern classics", "Pulp Fiction"), ("Comedies and romances", "Miss Congeniality"), ("Action", "Die Hard"),
    ("Thrillers and horror", "The Silence of the Lambs"), ("Great dramas", "Rain Man"),
    ("Family films", "Finding Nemo (Widescreen)"), ("Classics and musicals", "The Sound of Music"),
    ("Offbeat comedies and series", "The Big Lebowski"), ("Westerns and war films", "The Good, the Bad and the Ugly"),
    ("Street dramas and comedies", "Training Day"), ("World cinema", "Talk to Her"), ("New Hollywood", "The Godfather"),
    ("Drama series", "The Sopranos: Season 1"), ("Science fiction and fantasy", "Star Wars: Episode IV: A New Hope"),
    ("Queer cinema", "Boys Don't Cry"), ("British comedy", "Monty Python's Life of Brian"),
    ("The X-Files", "The X-Files: Season 1"), ("Martial arts", "Crouching Tiger, Hidden Dragon"),
    ("Japanese animation", "Spirited Away"), ("Christmas films", "It's a Wonderful Life"), ("Woody Allen", "Annie Hall"),
    ("Bond and Indiana Jones", "Goldfinger"), ("Muppets and cartoons", "The Muppet Movie"),
    ("Star Trek", "Star Trek II: The Wrath of Khan"), ("Friends", "Friends: Season 1"),
    ("Documentaries", "Bowling for Columbine"), ("Films of faith", "The Passion of the Christ"),
    ("War and history", "Braveheart"), ("Teenage and college comedies", "American Pie"),
    ("The Lord of the Rings", "Lord of the Rings: The Two Towers"),
)  # fmt: skip

# A segment carries the name whose films it loves most above the others.
SEGMENTS = {
    "Action and science fiction": (
        "Predator: Collector's Edition", "Blade", "The Matrix: Revolutions", "Terminator 3: Rise of the Machines",
        "Alien vs. Predator", "Tomb Raider", "The Punisher", "S.W.A.T.",
    ),
    "Musicals and feel-good films": (
        "My Fair Lady: Special Edition", "While You Were Sleeping", "The Sound of Music", "Mary Poppins",
        "You've Got Mail", "The Princess Diaries (Widescreen)", "Never Been Kissed", "Runaway Bride", "Stepmom",
    ),
    "Thrillers of the nineties": (
        "Double Jeopardy", "Lethal Weapon 4", "The General's Daughter", "Air Force One", "Entrapment", "Con Air",
        "Clear and Present Danger", "Patriot Games",
    ),
    "Auteur cinema": (
        "Rushmore", "Dr. Strangelove", "This Is Spinal Tap", "A Clockwork Orange", "Donnie Darko", "Raging Bull",
        "Adaptation", "Magnolia",
    ),
    "World and independent cinema": (
        "Maria Full of Grace", "The Motorcycle Diaries", "The Station Agent", "Frida", "City of God", "Whale Rider",
        "Amelie",
    ),
    "Modern cult films": (
        "Swingers", "Snatch", "Lock, Stock and Two Smoking Barrels", "Fight Club", "Rounders", "The Big Lebowski",
        "Mallrats", "Clerks", "Dogma",
    ),
    "Old Hollywood": (
        "The Bridge on the River Kwai", "North by Northwest", "Rear Window", "Vertigo", "12 Angry Men", "Patton",
        "On Golden Pond",
    ),
    "New releases": (
        "Are We There Yet?", "Miss Congeniality 2: Armed and Fabulous", "Hostage", "Racing Stripes", "Coach Carter",
        "After the Sunset", "Cellular", "Hitch",
    ),
}  # fmt: skip


def communities(films: np.ndarray, label: np.ndarray, titles: Sequence[str]) -> list[dict]:
    """[{id, name}] for every community. `films` has the most loved film first."""
    where = {titles[f]: int(c) for f, c in zip(films, label)}
    said: dict[int, str] = {}
    for name, anchor in COMMUNITIES:
        c = where.get(anchor, -1)
        if c >= 0:
            said.setdefault(c, name)
    out = []
    for c in range(int(label.max()) + 1):
        first = titles[films[np.flatnonzero(label == c)[0]]]
        out.append({"id": c, "name": said.get(c, f"Around {first}")})
    return out


def communities_of(network: pd.DataFrame) -> list[dict]:
    """The same from reports/film_network.csv."""
    films = network.sort_values("loved", ascending=False, ignore_index=True)
    return communities(np.arange(len(films)), films["community"].to_numpy(), films["title"].tolist())


def segments(films: pd.DataFrame) -> list[str]:
    """One name for each segment, from reports/segment_films.csv. No name is given twice."""
    typical = films[films["kind"] == "typical"]
    count = int(films["segment"].max()) + 1
    score = np.zeros((count, len(SEGMENTS)))
    for k, name in enumerate(SEGMENTS):
        mine = typical[typical["title"].isin(SEGMENTS[name])]
        for s, lift in mine.groupby("segment")["lift"].sum().items():
            score[s, k] = lift
    rows, columns = linear_sum_assignment(-score)
    said = {s: list(SEGMENTS)[k] for s, k in zip(rows, columns) if score[s, k] > 0}
    first = typical.groupby("segment")["title"].first()
    return [said.get(s, f"Around {first[s]}") for s in range(count)]
