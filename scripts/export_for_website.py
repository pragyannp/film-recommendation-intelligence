"""Packs a small copy of the finished model for the website.   python scripts/export_for_website.py <films-data.js>

The copy knows 800 films and recommends in the visitor's own browser: nobody's choice ever leaves their computer.
It holds what was learnt about films and segments, and nothing about any member. The tables of the encoder are
shortened to rank 32 and every number to one byte. The script says how often the copy agrees with the full model.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from film_intelligence import names, network, pipeline, ratings, rules, settings
from film_intelligence.choice import NAMES
from film_intelligence.exam import top
from film_intelligence.recommender import Recommender

FILMS, RANK, PARTNERS = 800, 64, 12
# what the page opens with: an invented visitor
EXAMPLE = ["Amelie", "Lost in Translation", "The Royal Tenenbaums", "Eternal Sunshine of the Spotless Mind", "Being John Malkovich"]


def pack(a: np.ndarray, digits: int = 4) -> dict:
    """One byte per number, and one scale per column."""
    a = np.atleast_2d(np.asarray(a, np.float64))
    scale = np.maximum(np.abs(a).max(0), 1e-9) / 127
    raw = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
    return {"n": a.shape[1], "s": [float(f"{s:.{digits}g}") for s in scale], "b": base64.b64encode(raw.tobytes()).decode()}


def unpack(p: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(p["b"]), np.int8).reshape(-1, p["n"]) * np.array(p["s"])


def small_ints(a: np.ndarray, kind=np.uint16) -> str:
    return base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()


def short(title: str) -> str:
    """The Lord of the Rings: The Two Towers: Extended Edition -> without what only the disc needs."""
    for tail in (": Extended Edition", ": Special Edition", ": Collector's Edition", ": Platinum Edition", ": Bonus Material", " (Widescreen Edition)"):  # fmt: skip
        title = title.replace(tail, "")
    return title


def main(out: Path) -> None:
    here = pipeline.folder(settings.TEST[0])
    m = Recommender.load(here)
    net = np.load(here / "network.npz")
    titles, years = ratings.titles()
    r = m.rules
    loved = net["loved"].astype(float)
    rows = np.argsort(-loved, kind="stable")[:FILMS]
    film = r.films[rows]
    e = m.model
    t = [table.detach().numpy()[film] for table in e.tables[:2]]
    u, s, v = np.linalg.svd(np.vstack(t), full_matrices=False)
    left, right = u[:, :RANK] * s[:RANK], v[:RANK]
    lin = lambda layer: (layer.weight.detach().numpy(), layer.bias.detach().numpy())  # noqa: E731
    (cw, cb), (bw, bb), (mw, mb), (aw, ab) = lin(e.counts), lin(e.body[1]), lin(e.mean), lin(e.a)
    u, s, v = np.linalg.svd(bw)  # the matrix in the middle, as a product of two narrow ones
    b1, b2 = v[: 2 * RANK] * np.sqrt(s[: 2 * RANK])[:, None], u[:, : 2 * RANK] * np.sqrt(s[: 2 * RANK])
    pull = r.pull[np.ix_(rows, rows)].astype(np.float32)
    partner = np.argsort(-pull, axis=1, kind="stable")[:, :PARTNERS]
    strength = np.take_along_axis(pull, partner, 1)
    both, expected = net["both"][np.ix_(rows, rows)], net["expected"][np.ix_(rows, rows)]
    pairs = rules.Pairs(film, r.place, both, loved[rows].astype(np.int64), int(net["members"]), expected, net["z"][np.ix_(rows, rows)])
    confidence = np.take_along_axis(both / loved[rows][:, None], partner, 1)
    lift = np.take_along_axis(pairs.lift, partner, 1)
    price = np.load(here / "prices.npz")
    limits = sorted((k for k in price.files if float(k) < 1), key=float, reverse=True)
    mix = m.mixture
    data = {
        "films": [[short(titles[f]), int(years[f])] for f in film],
        "t0": pack(left[:FILMS]), "t1": pack(left[FILMS:]), "v": pack(right.T),
        "cw": pack(cw.T), "cb": pack(cb), "b1": pack(b1.T), "b2": pack(b2), "bb": pack(bb), "mw": pack(mw), "mb": pack(mb),
        "w": pack(e.w.detach().numpy()[film]), "b": pack(e.b.detach().numpy()[film][:, None]),
        "aw": pack(aw), "ab": pack(ab), "x": pack(m.facts[film]),
        "pi": [round(float(p), 4) for p in np.exp(mix.pi.detach().numpy()) / np.exp(mix.pi.detach().numpy()).sum()],
        "mu": pack(mix.mu.detach().numpy()), "var": pack(mix.log_var.detach().numpy()),
        "q": pack(m.star_films[film]), "mean": round(m.mu, 4), "ridge": m.ridge,
        "partner": small_ints(partner), "pull": pack(strength.reshape(-1, 1)), "conf": pack(confidence.reshape(-1, 1)),
        "lift": pack(np.log(np.maximum(lift, 1)).reshape(-1, 1)),
        "community": small_ints(r.community[rows], np.int8), "size": [round(float(x), 5) for x in r.size],
        "campaign": pack(m.lift[:, film].T), "lately": pack(m.lately[film][:, None]),
        "loved": small_ints(loved[rows] / 1000 * 100, np.uint16), "members": int(net["members"]),
        "weight": [round(float(x), 5) for x in m.logit.b / m.logit.scale], "names": NAMES,
        "sure": [round(float(x), 5) for x in m.sure],
        "limits": [float(k) for k in limits], "price": pack(np.stack([price[k][film] for k in limits], 1)),
        "communities": names.communities(net["films"], net["community"], titles),
    }  # fmt: skip
    data["example"] = EXAMPLE
    data["at"] = small_ints(network.on_a_map(pairs) * 1000, np.int16)
    data["segments"] = segments(m, titles)
    data["flat"] = flat(mix)
    data["rest"] = check(m, film, data)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text(
        "/* films-data.js: what the film recommendation project has learnt about 800 films, written by its\n"
        "   scripts/export_for_website.py. No rating and nothing about any member is in here. */\n"
        f"window.PNP_FILMDATA={text};\n",
        encoding="utf-8", newline="\n",
    )  # fmt: skip
    print(f"{out.name}: {out.stat().st_size / 1024:.0f} KB")


def segments(m: Recommender, titles: list[str]) -> list[dict]:
    table = pd.read_csv(settings.REPORTS / "segments.csv", index_col="segment")
    films = pd.read_csv(settings.REPORTS / "segment_films.csv")
    said = names.segments(films)
    out = []
    for k, row in table.iterrows():
        mine = films[(films.segment == k) & (films.kind == "typical")].head(8)
        out.append(
            {
                "name": said[k], "share": round(row["share"], 4), "pace": round(row.ratings_a_month, 1),
                "stars": round(row.mean_stars, 2), "quiet": round(row.went_quiet, 4), "active": round(row.active, 4), "rated": int(row.median_ratings),
                "typical": [[short(t), round(x, 1)] for t, x in zip(mine.title, mine["lift"])],
            }
        )  # fmt: skip
    return out


def flat(mix) -> dict:
    """The two directions in which the centres of the segments differ most, for the drawing of the positions."""
    mu, var = mix.mu.detach().numpy(), np.exp(mix.log_var.detach().numpy())[0]  # one width for all bells
    pi = np.exp(mix.pi.detach().numpy())
    pi /= pi.sum()
    middle = pi @ mu
    width = np.sqrt(var)
    _, _, v = np.linalg.svd((mu - middle) / width * np.sqrt(pi)[:, None], full_matrices=False)
    to = v[:2] / width
    wide = np.sqrt((to**2) @ var)
    return {
        "to": [[float(f"{x:.4g}") for x in row] for row in to], "middle": [float(f"{x:.4g}") for x in middle],
        "at": np.round((mu - middle) @ to.T, 3).tolist(), "wide": np.round(wide, 3).tolist(),
    }  # fmt: skip


def check(m: Recommender, film: np.ndarray, data: dict, visitors: int = 300) -> float:
    """Lets 300 invented visitors ask both models. Returns the mean difference between the two normalisers."""
    rng = np.random.default_rng(settings.SEED)
    row_of = np.full(m.films, -1)
    row_of[film] = np.arange(len(film))
    d = {k: unpack(v) for k, v in data.items() if isinstance(v, dict) and "b" in v}
    segment_of = np.argmax(m.lift[:, film], 0)
    same, first, gap = [], [], []
    for _ in range(visitors):
        taste = rng.integers(0, len(m.lift))
        likes = rng.choice(np.flatnonzero(segment_of == taste)[:80], rng.integers(2, 7), replace=False)
        other = rng.choice(np.setdiff1d(np.arange(300), likes), rng.integers(0, 3), replace=False)
        views, _ = m.views(*m.newcomer([int(f) for f in film[likes]], [int(f) for f in film[other]]))
        full = m.utility(views)[0]
        small = little(d, data, likes, other)
        keep = np.isfinite(full[film])
        a, b = top(np.where(keep, full[film], -np.inf)[None], 10)[0], top(np.where(keep, small, -np.inf)[None], 10)[0]
        same.append(len(np.intersect1d(a, b)) / 10)
        first.append(a[0] in b[:3])
        gap.append(np.log(np.exp(full[np.isfinite(full)]).sum()) - np.log(np.exp(small[keep]).sum()))
    print(f"the small copy names {np.mean(same):.0%} of the full model's ten films, and its first film in {np.mean(first):.0%}")
    return round(float(np.mean(gap)), 3)


def little(d: dict, data: dict, likes: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The same sums as assets/js/films.js on the website."""
    n = [len(likes), len(other)]
    bag = d["t0"][likes].sum(0) / np.sqrt(n[0] + 1) + d["t1"][other].sum(0) / np.sqrt(n[1] + 1)
    size = np.array([np.log1p(n[0]), np.log1p(n[1]), 0, 0])
    h = np.tanh(d["v"] @ bag + size @ d["cw"] + d["cb"][0])
    h = np.tanh(d["b2"] @ (h @ d["b1"]) + d["bb"][0])
    z = d["mw"] @ h + d["mb"][0]
    v = [d["w"] @ z + d["b"][:, 0] + d["x"] @ (d["aw"] @ z + d["ab"][0])]
    known = np.r_[likes, other]
    q = d["q"][known]
    x = np.c_[q[:, :-1], np.ones(len(known))]
    stars = np.r_[np.full(n[0], 4.5), np.full(n[1], 2.0)]
    p = np.linalg.solve(x.T @ x + data["ridge"] * len(known) * np.eye(x.shape[1]), x.T @ (stars - data["mean"] - q[:, -1]))
    v.append(data["mean"] + p[-1] + d["q"][:, -1] + d["q"][:, :-1] @ p[:-1])
    partner = np.frombuffer(base64.b64decode(data["partner"]), np.uint16).reshape(-1, PARTNERS)
    pull = np.zeros(len(partner))
    for k in likes:
        pull[partner[k]] += d["pull"][k * PARTNERS : (k + 1) * PARTNERS, 0]
    v.append(pull / np.sqrt(max(n[0], 1)))
    community, size = np.frombuffer(base64.b64decode(data["community"]), np.int8), np.array(data["size"])
    visits = np.bincount(community[likes] % len(size), minlength=len(size))
    often = np.log((visits + 5 * size) / (n[0] + 5) / size)
    often[-1] = 0
    v.append(often[community])
    part = np.log(data["pi"]) - 0.5 * (d["var"] + (z - d["mu"]) ** 2 / np.exp(d["var"])).sum(1)
    part = np.exp(part - part.max())
    v.append(d["campaign"] @ (part / part.sum()))
    v.append(d["lately"][:, 0])
    return sum(w * x for w, x in zip(data["weight"], v))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
