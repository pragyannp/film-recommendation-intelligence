"""A new member: which films should be asked about first?

The first version proposed the hubs of the film network as anchors for people without a history. This is tried
here on members whose later choices are known. Only their answers on the films that were asked about are kept, as if
they had joined that day, and the model has to do with these. The test has a limit of its own: these members have
seen the classics already and reach for new films, whereas somebody who has really just joined may not.
"""

from __future__ import annotations

import numpy as np

from .encoder_decoder import Past

KINDS = ("most loved films", "hubs of the network", "a hub from every community", "films drawn at random")


def questions(kind: str, count: int, loved: np.ndarray, rank: np.ndarray, community: np.ndarray, seed: int = 7):
    """`count` rows of the film network to ask about."""
    if kind == "most loved films":
        return np.argsort(-loved, kind="stable")[:count]
    if kind == "hubs of the network":
        return np.argsort(-rank, kind="stable")[:count]
    if kind == "a hub from every community":
        return one_per_community(rank * np.sqrt(loved), community, count)
    if kind == "films drawn at random":
        return np.random.default_rng(seed).choice(len(loved), count, replace=False)
    raise ValueError(kind)


def one_per_community(worth: np.ndarray, community: np.ndarray, count: int) -> np.ndarray:
    """The best film of every community in turn, then the second best, until there are enough."""
    out: list[int] = []
    queues = [
        list(np.flatnonzero(community == c)[np.argsort(-worth[community == c])]) for c in range(community.max() + 1)
    ]
    queues.sort(key=lambda films: -worth[films[0]])
    while len(out) < count:
        for films in queues:
            if films and len(out) < count:
                out.append(films.pop(0))
    return np.array(out)


def only_answers(
    p: Past, who: np.ndarray, end: np.ndarray, asked: np.ndarray, today: int
) -> tuple[Past, np.ndarray, np.ndarray]:
    """The past of the members in `who`, reduced to the films that were asked about and dated today.

    Returns the small past, its ends, and how many of the films each member had an answer for.
    """
    at, owner = p.rows(p.start[who], end[who])
    is_asked = np.zeros(p.films, bool)
    is_asked[asked] = True
    keep = is_asked[p.film[at]]
    at, owner = at[keep], owner[keep]
    answers = np.bincount(owner, minlength=len(who))
    start = np.concatenate([[0], np.cumsum(answers)])
    small = Past(start, p.film[at], p.good[at], np.full(len(at), today - 400, np.int16), p.films)
    return small, start[1:], answers
