"""From the raw files to a decision, one step at a time. Every step leaves its result in artifacts/ and reports/.

read      the text files become compact arrays and a DuckDB table, and seven checks are run on them
learn     everything that can be learnt before a day, once for the validation and once for the exam
weigh     how much each method counts, chosen on July and August 2005
test      September and October 2005: the main exam, run once
segments  the member segments: who they are, what they love, and who goes quiet
onboard   which films a new member should be asked about
price     what a place on the list costs when no film may be shown too often
watch     the same model month after month, until the end of the data
contest   the stars of the ALS on the exam that Netflix set in 2006
"""

from __future__ import annotations

import json
import logging
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import ab_test, als, choice, evals, network, onboarding, price, rules, settings, warehouse
from . import encoder_decoder as ed
from . import exam as ex
from . import ratings as store
from . import segments as sg
from .exam import top
from .recommender import Desk, Recommender, Rules, film_state

log = logging.getLogger(__name__)
SAMPLE = 60_000  # members drawn for the comparisons; the 95% range of a share is then 0.4 points wide on either side
CLASSIC = ("choices", "stars", "rules", "community", "lately")  # everything that needs no encoder-decoder


def folder(day: str) -> Path:
    return settings.ARTIFACTS / day


def note(name: str, value: object) -> None:
    """Writes a result into reports/metrics.json, from which every text and picture takes its numbers."""
    path = settings.REPORTS / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    kept[name] = value
    text = json.dumps(kept, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def read() -> None:
    note("data", store.read())
    warehouse.build()
    found = warehouse.check()
    note("checks", {"run": len(found), "wrong": int(found["wrong"].sum())})


def learn(day: str) -> None:
    """All models, from the ratings before `day` and none after it."""
    r, today, began = store.load(), settings.day(day), time.time()
    say = lambda text: log.info("%s  %s (%.0f s)", day, text, time.time() - began)  # noqa: E731
    here = folder(day)
    here.mkdir(parents=True, exist_ok=True)
    stars = als.fit(r, today, settings.D_STARS, rounds=8, ridge=settings.RIDGE)
    np.save(here / "member_stars.npy", stars.members)
    say("ALS on the stars")
    wants = als.fit(r, today, settings.D, rounds=5, ridge=0.003, weight_all=0.1, half_life=180)
    np.savez(here / "choices.npz", members=wants.members, films=wants.films)
    say("ALS on the choices")
    pairs = rules.count(r, today, settings.RULE_FILMS)
    graph = network.build(pairs)
    community, modularity = network.communities(graph)
    np.savez(
        here / "network.npz", films=pairs.films, both=pairs.both, expected=pairs.expected.astype(np.float32),
        z=pairs.z.astype(np.float32), loved=pairs.loved, members=pairs.members, community=community,
        rank=network.hubs(graph), modularity=modularity,
        links=np.array([(a, b, w) for a, b, w in graph.edges(data="weight")], np.float32),
    )  # fmt: skip
    say(f"rules and network, {community.max() + 1} communities, modularity {modularity:.2f}")
    past = ed.Past.of(r)
    path: list[dict[str, float]] = []
    keep = (100, lambda step, fit, _: path.append({"step": step, "loss": fit}))
    model = ed.train(r, today, past, d=settings.D, beta=settings.BETA, steps=settings.STEPS, warm=wants.films, say=keep)
    say("encoder-decoder")
    end = store.cut(r, today)
    known = np.flatnonzero(end - past.start[:-1] >= settings.ENOUGH_HISTORY)
    z = ed.positions(model, past, known, today, end)
    np.save(here / "positions_before.npy", z)
    mixture = sg.start(z, settings.SEGMENTS)
    ed.train(r, today, past, beta=settings.BETA, steps=settings.JOINT_STEPS, rate=5e-4, model=model, prior=mixture)
    z = ed.positions(model, past, known, today, end)
    shares = mixture.shares(z)
    np.savez(here / "members.npz", known=known, z=z, segment=shares.argmax(1), sure=shares.max(1))
    say("encoder-decoder and segments together")
    lists = sg.campaign(past, end, today, known, shares.argmax(1), days=60)
    everybody = sg.campaign(past, end, today, known, np.zeros(len(known), int), days=60)
    # how much more a segment loves a film than everybody does; a film nobody loved lately says nothing about it
    leaning = np.log(np.divide(lists, everybody, out=np.ones_like(lists), where=everybody > 0)).astype(np.float32)
    facts, lately = film_state(r, today)
    Recommender(
        today, r.films, model, mixture, facts, lately, stars.mu, stars.films, settings.RIDGE,
        Rules.of(pairs, community), leaning,
    ).save(here)  # fmt: skip
    pd.DataFrame(path).to_csv(here / "training.csv", index=False)
    say("saved")


def desk(day: str, today: str | None = None, r=None, past=None) -> Desk:
    r = r or store.load()
    past = past or ed.Past.of(r)
    stars = np.load(folder(day) / "member_stars.npy", mmap_mode="r")
    return Desk(Recommender.load(folder(day)), r, past, stars, settings.day(today) if today else None)


class Opinions:
    """The views of the recommender and, for the comparison, those of the ALS on choices."""

    def __init__(self, day: str, d: Desk):
        self.d = d
        kept = np.load(folder(day) / "choices.npz")
        self.members, self.films = kept["members"], kept["films"]

    def of(self, who: np.ndarray) -> dict[str, np.ndarray]:
        views, _ = self.d.views(who)
        out = dict(zip(choice.NAMES, views))
        wants = self.members[who] @ self.films.T
        wants[~np.isfinite(views[0])] = -np.inf  # films already rated
        return out | {"choices": wants}


# Which methods take part in which model, and which of them put films forward.
MODELS = {
    "without the encoder-decoder": (CLASSIC, {"choices": 60, "lately": 60, "rules": 40}),
    "encoder-decoder": (("decoder",), {"decoder": 100}),
    "encoder-decoder and ALS": (("decoder", "stars"), {"decoder": 100}),
    "all methods": (choice.NAMES, {"decoder": 80, "lately": 20, "rules": 20, "choices": 40}),
}


def _closed(v: np.ndarray, open_: np.ndarray) -> np.ndarray:
    return np.where(open_, v, -np.inf)


def weigh(block: int = 256) -> None:
    """Estimates the choice model on one half of the validation members, and turns utilities into chances on the other."""
    day = settings.VALIDATION[0]
    r = store.load()
    d = desk(day, r=r)
    asked = ex.make(r, settings.VALIDATION).part(24_000)
    half = len(asked) // 2
    learn_, prove = asked.only(np.arange(half)), asked.only(np.arange(half, len(asked)))
    opinions = Opinions(day, d)
    rows: dict[str, list] = {name: [] for name in MODELS}
    for a in range(0, half, block):
        part = learn_.only(np.arange(a, min(a + block, half)))
        say = opinions.of(part.who)
        open_ = np.isfinite(say["decoder"])
        for name, (names, sources) in MODELS.items():
            member, film, loved = choice.offers(part, [top(_closed(say[s], open_), k) for s, k in sources.items()])
            ok = open_[member, film]
            member, film, loved = member[ok], film[ok], loved[ok]
            rows[name].append((member + a, np.stack([say[n][member, film] for n in names], 1), loved))
    kept = {}
    for name, (names, _) in MODELS.items():
        member, x, loved = (np.concatenate(v) for v in zip(*rows[name]))
        m = choice.fit(member, x, loved, names)
        kept[name] = {"names": names, "b": m.b.tolist(), "error": m.error.tolist(), "scale": m.scale.tolist()}
        if name == "all methods":
            d.what.logit = m
    (settings.ARTIFACTS / "weights.json").write_text(json.dumps(kept, indent=1), encoding="utf-8")
    note(
        "weights",
        {
            n: {k: [round(b, 3), round(e, 3)] for k, b, e in zip(v["names"], v["b"], v["error"])}
            for n, v in kept.items()
        },
    )
    d.what.sure = _chances(d, prove, block)
    d.what.save(folder(day))


def _best(v: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k best films, and how likely each is chosen among all films the member hasn't rated."""
    films = top(v, k)
    high = v.max(1, keepdims=True)
    whole = high + np.log(np.exp(v - high).sum(1, keepdims=True))
    return films, np.take_along_axis(v, films, 1) - whole


def _chances(d: Desk, prove: ex.Exam, block: int) -> np.ndarray:
    """Logistic regression from the utility and the member's pace to `loved within two months`."""
    xs, ys = [], []
    for a in range(0, len(prove), block):
        part = prove.only(np.arange(a, min(a + block, len(prove))))
        films, v = _best(d.what.utility(d.views(part.who)[0]), 60)
        pace = np.log1p(d.lately_loved(part.who))[:, None]
        xs.append(np.stack([np.ones_like(v), v, np.broadcast_to(pace, v.shape)], 2).reshape(-1, 3))
        ys.append(ex.hits(part, films).ravel())
    x, y = np.concatenate(xs).astype(float), np.concatenate(ys).astype(float)
    known = np.isfinite(x[:, 1])  # a member who has rated almost everything has fewer than 60 films left
    x, y = x[known], y[known]
    b = np.zeros(3)
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(3), x.T @ (y - p))
    return b


def _with_weights(day: str) -> dict:
    """Puts the weights found on the validation months into the models of the exam."""
    first = json.loads((folder(settings.VALIDATION[0]) / "small.json").read_text(encoding="utf-8"))
    path = folder(day) / "small.json"
    small = json.loads(path.read_text(encoding="utf-8"))
    small |= {k: first[k] for k in ("b", "error", "scale", "sure")}
    path.write_text(json.dumps(small, indent=1), encoding="utf-8")
    return json.loads((settings.ARTIFACTS / "weights.json").read_text(encoding="utf-8"))


def _catalogue_place(r, today: int) -> np.ndarray:
    """The place of every film when they are ordered by how often they were rated before the day."""
    film = np.repeat(np.arange(r.films), np.diff(r.film_start))
    return np.argsort(np.argsort(-np.bincount(film[np.asarray(r.film_day) < today], minlength=r.films), kind="stable"))


def test(sample: int = SAMPLE, block: int = 256) -> pd.DataFrame:
    """Every model on the same members of September and October. Also keeps the candidates for the price step."""
    day = settings.TEST[0]
    weights = _with_weights(day)
    r = store.load()
    d = desk(day, r=r)
    whole = ex.make(r, settings.TEST)
    asked = whole.part(sample)
    opinions = Opinions(day, d)
    kept = np.load(folder(day) / "members.npz")
    segment = np.zeros(r.members, np.int16)
    segment[kept["known"]] = kept["segment"]
    campaign = d.what.lift + np.log(
        sg.campaign(d.past, d.end, d.today, kept["known"], np.zeros(len(kept["known"]), int), 30)
    )
    lists: dict[str, list] = {
        n: [] for n in ("popularity", "ratings alone (first version)", "one list per segment", *MODELS)
    }
    films, chances = [], []
    for a in range(0, len(asked), block):
        who = asked.who[a : a + block]
        say = opinions.of(who)
        open_ = np.isfinite(say["decoder"])
        lists["popularity"].append(top(_closed(say["lately"], open_), 10))
        lists["ratings alone (first version)"].append(top(_closed(say["stars"], open_), 10))
        lists["one list per segment"].append(top(_closed(campaign[segment[who]], open_), 10))
        for name, (names, _) in MODELS.items():
            w = np.array(weights[name]["b"]) / np.array(weights[name]["scale"])
            v = sum(np.float32(b) * say[n] for n, b in zip(names, w))
            lists[name].append(top(_closed(v, open_), 10))
            if name == "all methods":
                f, best = _best(_closed(v, open_), 200)
                films.append(f.astype(np.int16))
                chances.append(d.what.chance(best, d.lately_loved(who)).astype(np.float32))
    place = _catalogue_place(r, d.today)
    done = {n: np.concatenate(v).astype(np.int16) for n, v in lists.items()}
    table = pd.DataFrame({n: ex.summary(asked, b, place) for n, b in done.items()}).T
    table.index.name = "model"
    table.to_csv(settings.REPORTS / "exam.csv")
    m = {n: ex.measure(asked, b) for n, b in done.items()}
    gaps = {}
    for a, b in (
        ("all methods", "popularity"), ("all methods", "without the encoder-decoder"),
        ("encoder-decoder and ALS", "encoder-decoder"), ("one list per segment", "popularity"),
    ):  # fmt: skip
        gaps[f"{a} vs {b}"] = {
            "helped": ex.range_of_difference(m[a]["helped"], m[b]["helped"]),
            "per_1000": [x * 100 for x in ex.range_of_difference(m[a]["found"], m[b]["found"])],
        }
    note("exam", {"members": len(whole), "drawn": len(asked), "table": table.to_dict("index"), "gaps": gaps})
    # does the advantage hold for quiet and for busy members?
    groups = pd.cut(asked.known, [4, 20, 50, 100, 300, 1000, 20_000])
    shown = ("popularity", "without the encoder-decoder", "all methods")
    by = pd.DataFrame({n: m[n]["helped"].groupby(groups, observed=True).mean() for n in shown})
    by.insert(0, "members", m["popularity"].groupby(groups, observed=True).size())
    by.index = [f"{int(i.left) + 1} to {int(i.right)}" for i in by.index]
    by.to_csv(settings.REPORTS / "exam_by_history.csv", index_label="ratings before")
    np.savez(
        folder(day) / "exam.npz", who=asked.who, films=np.concatenate(films), chances=np.concatenate(chances),
        place=place, **{f"list_{k}": v for k, v in enumerate(done.values())},
    )  # fmt: skip
    p, y = np.concatenate(chances)[:, :60].ravel(), ex.hits(asked, np.concatenate(films)[:, :60]).ravel()
    edges = np.quantile(p, np.linspace(0, 1, 11))
    part = np.clip(np.searchsorted(edges, p, "right") - 1, 0, 9)
    note("calibration", [[float(p[part == k].mean()), float(y[part == k].mean())] for k in range(10)])
    return table


def read_exam(r) -> tuple[ex.Exam, np.lib.npyio.NpzFile]:
    """The members of the exam and what the test step kept about them."""
    kept = np.load(folder(settings.TEST[0]) / "exam.npz")
    whole = ex.make(r, settings.TEST)
    return whole.only(np.searchsorted(whole.who, kept["who"])), kept


def segments() -> None:
    """Compares ways to segment (validation months), then describes the segments (on 1 September 2005)."""
    r = store.load()
    past = ed.Past.of(r)
    day = settings.VALIDATION[0]
    today = settings.day(day)
    end = store.cut(r, today)
    kept = np.load(folder(day) / "members.npz")
    known, z, joint = kept["known"], kept["z"], kept["segment"].astype(int)
    before = np.load(folder(day) / "positions_before.npy")
    facts = warehouse.ask("03_members", until=day).set_index("member").loc[known]
    # the first version counted the ratings twice, as ratings and as films, so the number weighs double here too
    behaviour = sg.standard(facts[["ratings", "mean_stars", "spread", "loved", "ratings"]].to_numpy())
    vectors = np.load(folder(day) / "choices.npz")["members"][known]
    vectors = sg.standard(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6))
    asked = ex.make(r, settings.VALIDATION).part(SAMPLE)
    row = np.full(r.members, -1)
    row[known] = np.arange(len(known))

    def judge(label: np.ndarray) -> dict[str, float]:
        lists = sg.campaign(past, end, today, known, label)
        said = ex.summary(asked, ex.lists(r, asked, lambda who: lists[label[row[who]]]))
        return {k: said[k] for k in ("helped", "per_1000", "films_shown")}

    k = settings.SEGMENTS
    out = {"one list for everybody": judge(np.zeros(len(known), int))}
    out["K-Means on behaviour (first version)"] = judge(sg.k_means(behaviour, k)) | {
        "agreement": sg.agreement(sg.learner, behaviour, k)
    }
    out["K-Means on the ALS vectors"] = judge(sg.k_means(vectors, k)) | {
        "agreement": sg.agreement(sg.learner, vectors, k)
    }
    out["K-Means on the encoder's positions"] = judge(sg.k_means(before, k)) | {
        "agreement": sg.agreement(sg.learner, before, k)
    }
    curve = [{"segments": 1, **out["one list for everybody"]}]
    for number in sorted({2, 4, 6, 8, 10, 12, 16, 24, k}):
        curve.append(
            {"segments": number, **judge(sg.k_means(z, number)), "agreement": sg.agreement(sg.learner, z, number, 3)}
        )
    pd.DataFrame(curve).to_csv(settings.REPORTS / "how_many_segments.csv", index=False)
    same = next(c for c in curve if c["segments"] == k)
    out["K-Means on the positions of the joint model"] = {c: v for c, v in same.items() if c != "segments"}
    out["learnt with the encoder-decoder"] = judge(joint) | {"agreement": sg.agreement(sg.learner, z, k)}
    pd.DataFrame(out).T.to_csv(settings.REPORTS / "segmentations.csv", index_label="way")
    note("dense_groups", sg.dense_groups(z))
    log.info("ways to segment compared")
    _describe(r, past)


def _describe(r, past) -> None:
    day = settings.TEST[0]
    kept = np.load(folder(day) / "members.npz")
    net = np.load(folder(day) / "network.npz")
    known, label = kept["known"], kept["segment"].astype(int)
    facts = warehouse.ask("03_members", until=day).set_index("member").loc[known].assign(segment=label)
    today = settings.day(day)
    end = store.cut(r, today)
    table = facts.groupby("segment").agg(
        members=("ratings", "size"), median_ratings=("ratings", "median"), mean_stars=("mean_stars", "mean"),
        ratings_a_month=("lately", lambda v: v.mean() / 3), active=("active", "mean"), age_days=("age", "median"),
    )  # fmt: skip
    table["share"] = table["members"] / table["members"].sum()
    active = facts[facts["active"]]
    table["went_quiet"] = active.groupby("segment")["went_quiet"].mean()
    table["share_of_ratings"] = facts.groupby("segment")["lately"].sum() / facts["lately"].sum()
    table.to_csv(settings.REPORTS / "segments.csv")
    # does a segment say something about leaving that activity doesn't already say?
    note("quiet", _quiet_test(active))
    # do members stay where they are? the same model, asked two months earlier
    what = Recommender.load(folder(day))
    early = settings.day(settings.VALIDATION[0])
    then = store.cut(r, early)
    both = known[then[known] - past.start[known] >= settings.ENOUGH_HISTORY]
    before = what.mixture.shares(ed.positions(what.model, past, both, early, then)).argmax(1)
    note("stay", {"members": len(both), "same_segment": float((before == label[np.searchsorted(known, both)]).mean())})
    # what they love: films and communities, compared with everybody
    k = settings.SEGMENTS
    lists = sg.campaign(past, end, today, known, label, days=365, hold=2000)
    everybody = sg.campaign(past, end, today, known, np.zeros(len(known), int), days=365)[0]
    names, years = store.titles()
    rows = []
    famous = everybody * 1.0 > np.quantile(everybody, 0.97)
    for s in range(k):
        lift = np.where(famous, lists[s] / everybody, 0)
        for f in np.argsort(-lift)[:12]:
            rows.append(
                {"segment": s, "kind": "typical", "film": f, "title": names[f], "year": years[f], "lift": lift[f]}
            )
        for f in np.argsort(-lists[s])[:12]:
            rows.append(
                {
                    "segment": s,
                    "kind": "loved most",
                    "film": f,
                    "title": names[f],
                    "year": years[f],
                    "lift": lists[s][f] / everybody[f],
                }
            )
    pd.DataFrame(rows).to_csv(settings.REPORTS / "segment_films.csv", index=False)
    community = np.full(r.films, -1)
    community[net["films"]] = net["community"]
    c = community.max() + 1
    raw = sg.campaign(past, end, today, known, label, days=20_000, hold=0)
    all_ = sg.campaign(past, end, today, known, np.zeros(len(known), int), days=20_000, hold=0)[0]
    heat = np.array([[raw[s][community == g].sum() / all_[community == g].sum() for g in range(c)] for s in range(k)])
    pd.DataFrame(heat).to_csv(settings.REPORTS / "segments_by_community.csv", index_label="segment")
    order = np.argsort(-net["loved"])
    place = np.argsort(np.argsort(-net["rank"]))
    films = pd.DataFrame(
        {
            "film": net["films"], "title": [names[f] for f in net["films"]], "year": years[net["films"]],
            "loved": net["loved"], "community": net["community"], "pagerank": net["rank"], "hub_place": place + 1,
        }
    )  # fmt: skip
    films.iloc[order].to_csv(settings.REPORTS / "film_network.csv", index=False)


def _quiet_test(active: pd.DataFrame) -> dict[str, float]:
    """A logistic regression of going quiet on pace, age and history, with and without the segments (likelihood ratio)."""
    from scipy.stats import chi2

    y = active["went_quiet"].to_numpy(float)
    base = sg.standard(np.log1p(active[["lately", "ratings", "age", "silence"]].to_numpy(float)))
    base = np.c_[np.ones(len(y)), base, base**2]
    dummies = np.eye(settings.SEGMENTS)[active["segment"]][:, 1:]

    def fit(x: np.ndarray) -> tuple[float, np.ndarray]:
        b = np.zeros(x.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-x @ b))
            b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-8 * np.eye(len(b)), x.T @ (y - p))
        p = np.clip(1 / (1 + np.exp(-x @ b)), 1e-12, 1 - 1e-12)
        return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum()), p

    (without, p0), (with_, p1) = fit(base), fit(np.c_[base, dummies])
    gain = 2 * (with_ - without)

    def auc(p: np.ndarray) -> float:
        rank = pd.Series(p).rank().to_numpy()
        n = y.sum()
        return float((rank[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))

    return {
        "members": len(y), "quiet": float(y.mean()), "chi2": gain, "degrees": settings.SEGMENTS - 1,
        "p": float(chi2.sf(gain, settings.SEGMENTS - 1)), "auc_without": auc(p0), "auc_with": auc(p1),
    }  # fmt: skip


# A few answers are too little for the encoder, which has learnt from real pasts, so these four opinions decide.
ANSWERED = ("stars", "rules", "community", "lately")
PUT_FORWARD = {"lately": 60, "rules": 20, "community": 20}


def _with_answers(d: Desk, asked: ex.Exam, small: ed.Past, end: np.ndarray, block: int):
    """Block by block: the exam, the opinions when only the answers are known, which films may be shown, and what the
    whole model would say."""
    what = d.what
    for a in range(0, len(asked), block):
        part = asked.only(np.arange(a, min(a + block, len(asked))))
        rows = np.arange(a, a + len(part))
        stars = np.zeros((len(part), what.star_films.shape[1]), np.float32)
        for i, u in enumerate(rows):
            at = slice(small.start[u], end[u])
            if end[u] > small.start[u]:
                stars[i] = what.fold_in(small.film[at], np.where(small.good[at], 4.5, 2.0))
        views, _ = what.views(ed.batch(small, rows, d.today, end), stars)
        say = dict(zip(choice.NAMES, views))
        say["community"] = say["community"] + 1e-3 * say["lately"]  # within a community the best known films come first
        open_ = np.ones(views.shape[1:], bool)
        for i, u in enumerate(part.who):  # films they had really seen before can't be a success, so they are left out
            open_[i, d.past.film[d.past.start[u] : d.end[u]]] = False
        best = [top(_closed(say[k], open_), n) for k, n in PUT_FORWARD.items()]
        yield part, say, best, open_, _closed(what.utility(views), open_)


def _answer_weights(d: Desk, asked: ex.Exam, small: ed.Past, end: np.ndarray, block: int) -> choice.Logit:
    """The choice model for members of whom nothing but a few answers is known."""
    rows, done = [], 0
    for part, say, best, open_, _ in _with_answers(d, asked, small, end, block):
        member, film, loved = choice.offers(part, best)
        ok = open_[member, film]
        member, film, loved = member[ok], film[ok], loved[ok]
        rows.append((member + done, np.stack([say[n][member, film] for n in ANSWERED], 1), loved))
        done += len(part)
    member, x, loved = (np.concatenate(v) for v in zip(*rows))
    return choice.fit(member, x, loved, ANSWERED)


def onboard(at_least: int = 50, block: int = 256) -> None:
    """Members are treated as if they had joined that day and only answered a few questions.

    Their weights are estimated on July and August, once for every way of asking, and tried on the exam months. The
    whole model with its usual weights stands beside them. It was tried first and did worse than the popularity list,
    which is why these members got weights of their own. So this test has seen the exam months twice.
    """
    r = store.load()
    past = ed.Past.of(r)
    first, last = settings.VALIDATION[0], settings.TEST[0]
    ways = [(k, n) for k in onboarding.KINDS for n in (5, 10, 20, 40)]
    weights: dict[tuple[str, int], choice.Logit] = {}
    rows = []
    for day, months, sample in ((first, settings.VALIDATION, 6_000), (last, settings.TEST, 12_000)):
        d, net = desk(day, r=r, past=past), np.load(folder(day) / "network.npz")
        asked = ex.make(r, months, at_least=at_least).part(sample)
        for way in ways:
            row = onboarding.questions(*way, net["loved"], net["rank"], net["community"])
            small, end, answers = onboarding.only_answers(past, asked.who, d.end, net["films"][row], d.today)
            if day == first:
                weights[way] = _answer_weights(d, asked, small, end, block)
                continue
            found, usual = [], []
            for _, say, best, open_, whole in _with_answers(d, asked, small, end, block):
                v = weights[way].utility(np.stack([say[n] for n in ANSWERED], -1))
                offered = np.zeros(open_.shape, bool)
                for films in best:
                    np.put_along_axis(offered, films.astype(np.int64), True, 1)
                found.append(top(_closed(v, open_ & offered), settings.SLOTS))
                usual.append(top(whole, settings.SLOTS))
            said = ex.summary(asked, np.concatenate(found))
            before = ex.summary(asked, np.concatenate(usual))["helped"]
            rows.append((*way, float(np.mean(answers)), said["helped"], said["per_1000"], before))
            log.info("%s %d: %.3f, with the usual weights %.3f", *way, said["helped"], before)
    for name, k in (("nothing", None), ("the whole history", 0)):
        found = []
        for a in range(0, len(asked), block):
            views, _ = d.views(asked.who[a : a + block])
            v = d.what.utility(views) if k == 0 else _closed(views[5], np.isfinite(views[0]))
            found.append(top(v, settings.SLOTS))
        said = ex.summary(asked, np.concatenate(found))
        rows.append((name, 0, float(asked.known.mean()) if k == 0 else 0.0, said["helped"], said["per_1000"], np.nan))
    table = pd.DataFrame(rows, columns=["asked about", "films", "answers", "helped", "per_1000", "usual"])
    table.to_csv(settings.REPORTS / "onboarding.csv", index=False)
    note("answer_weights", {f"{k}, {n}": dict(zip(ANSWERED, w.b.round(3).tolist())) for (k, n), w in weights.items()})


def price_(limits: tuple[float, ...] = (0.2, 0.1, 0.05, 0.03, 0.02)) -> None:
    """The lists under a limit on every film, judged by what the members really loved."""
    r = store.load()
    asked, kept = read_exam(r)
    p, films, place = kept["chances"], kept["films"], kept["place"]
    rows, prices = [], {}
    free = price.lists(p, films, np.zeros(r.films, np.float32))
    for limit in (1.0, *limits):
        q = np.zeros(r.films, np.float32) if limit == 1.0 else price.solve(p, films, limit, r.films).q
        mine = price.lists(p, films, q) if limit < 1.0 else free
        shown = np.bincount(mine.ravel(), minlength=r.films) / len(mine)
        rows.append(
            {
                "limit": limit,
                "busiest_film": shown.max(),
                "films_with_a_price": int((q > 0).sum()),
                **ex.summary(asked, mine, place),
            }
        )
        prices[f"{limit:g}"] = q
        log.info("limit %s done", limit)
    popular = np.bincount(np.load(folder(settings.TEST[0]) / "exam.npz")["list_0"].ravel(), minlength=r.films) / len(
        asked
    )
    table = pd.DataFrame(rows)
    table.to_csv(settings.REPORTS / "price_of_a_place.csv", index=False)
    note("popularity_busiest", float(popular.max()))
    names, _ = store.titles()
    q = prices[f"{settings.LIMIT:g}"]
    dear = np.argsort(-q)[:40]
    shown_free = np.bincount(free.ravel(), minlength=r.films) / len(free)
    pd.DataFrame(
        {"film": dear, "title": [names[f] for f in dear], "price": q[dear], "shown_without_limit": shown_free[dear]}
    ).to_csv(settings.REPORTS / "dearest_films.csv", index=False)
    np.savez(folder(settings.TEST[0]) / "prices.npz", **prices)


def renew() -> None:
    """All models once more, two months later. The weights of the opinions stay as they were."""
    learn(settings.RENEWED)
    _with_weights(settings.RENEWED)


def watch(sample: int = 15_000, block: int = 256) -> None:
    """The model of 1 September, asked again at the start of every month: with new files, and with the old ones.

    From the day of the new training on, the model that has learnt again stands beside it.
    """
    day = settings.TEST[0]
    r = store.load()
    past = ed.Past.of(r)
    months = ("2005-09-01", "2005-10-01", "2005-11-01", "2005-12-01", "2006-01-01")
    rows = []
    for first, last in pairwise(months):
        asked = ex.make(r, (first, last)).part(sample)
        desks = {"files up to date": desk(day, first, r, past), "files of 1 September": desk(day, None, r, past)}
        if first >= settings.RENEWED:
            desks["learnt again"] = desk(settings.RENEWED, first, r, past)
        lists = {name: [] for name in ("popularity", *desks)}
        for a in range(0, len(asked), block):
            who = asked.who[a : a + block]
            open_ = None
            for name, d in desks.items():
                views = d.views(who)[0]
                if open_ is None:  # the first desk knows every film the members have rated until today
                    open_ = np.isfinite(views[0])
                    lists["popularity"].append(top(_closed(views[5], open_), 10))
                lists[name].append(top(_closed(d.what.utility(views), open_), 10))
        judged = {name: ex.measure(asked, np.concatenate(best)) for name, best in lists.items()}
        for name, m in judged.items():
            gain = ex.range_of_difference(m["helped"], judged["popularity"]["helped"])
            rows.append(
                {
                    "month": first[:7], "list": name, "members": len(asked), "helped": m["helped"].mean(),
                    "per_1000": m["found"].mean() * 100, "gain": gain[0], "gain_low": gain[1], "gain_high": gain[2],
                }
            )  # fmt: skip
        log.info("%s done", first[:7])
    pd.DataFrame(rows).to_csv(settings.REPORTS / "months.csv", index=False)


def first_guess(sample: int = 24_000, block: int = 256) -> None:
    """What ALS gives the encoder-decoder: trained with its film vectors as a first guess, and without (July, August)."""
    day = settings.VALIDATION[0]
    r, today = store.load(), settings.day(day)
    past, end = ed.Past.of(r), store.cut(r, today)
    asked = ex.make(r, settings.VALIDATION).part(sample)
    facts = torch.from_numpy(film_state(r, today)[0])
    out = {}
    for name, warm in (("without", None), ("with", np.load(folder(day) / "choices.npz")["films"])):
        model = ed.train(r, today, past, d=settings.D, beta=settings.BETA, steps=settings.STEPS, warm=warm)
        model.eval()
        lists = []
        for a in range(0, len(asked), block):
            x = ed.batch(past, asked.who[a : a + block], today, end)
            with torch.no_grad():
                v = model.decode(model.encode(x)[0], facts)
                v[x.rated[1], x.rated[0]] = -torch.inf
            lists.append(top(v.numpy(), settings.SLOTS))
        out[name] = ex.summary(asked, np.concatenate(lists))
        log.info("%s the first guess of ALS: %s", name, out[name])
    note("first_guess", out)


def contest() -> None:
    """The stars model on probe.txt: learnt without these ratings, as the contest demanded."""
    r = store.load()
    forever = int(r.member_day.max()) + 1
    out = {}
    for d in (settings.D_STARS, 64):
        m = als.fit(r, forever, d, rounds=12, ridge=settings.RIDGE, exam=False, judge=(0, forever, True))
        out[str(d)] = m.path
        log.info("contest, %d numbers per film: %.4f", d, m.path[-1]["rmse"])
    mean = np.asarray(r.film_mark & store.STARS, float)
    usual = (r.film_mark & store.EXAM) == 0
    film = np.repeat(np.arange(r.films), np.diff(r.film_start))
    total, n = np.bincount(film[usual], mean[usual], r.films), np.bincount(film[usual], minlength=r.films)
    guess = (total + mean[usual].mean() * 5) / (n + 5)
    miss = mean[~usual] - guess[film[~usual]]
    note("contest", {"film_mean_rmse": float(np.sqrt((miss**2).mean())), "als": out})


def plan() -> None:
    """The size of the A/B test, and a rehearsal of it on members for whom nothing was changed."""
    note("ab_test", ab_test.plan(store.load()))


STEPS = {
    "read": read,
    "learn": lambda: [learn(day) for day in (settings.VALIDATION[0], settings.TEST[0])],
    "weigh": weigh, "test": test, "segments": segments, "onboard": onboard, "price": price_, "renew": renew,
    "watch": watch,
    "guess": first_guess, "contest": contest, "plan": plan, "evals": evals.run,
}  # fmt: skip


def run(step: str) -> None:
    torch.manual_seed(settings.SEED)
    log.info("%s begins", step)
    began = time.time()
    STEPS[step]()
    log.info("%s took %.0f s", step, time.time() - began)
