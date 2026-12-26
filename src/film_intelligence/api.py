"""The recommender as a web service.   python -m film_intelligence serve   then open http://127.0.0.1:8000/docs

GET  /films       part of a title           ->  films and their numbers
POST /recommend   a few films, liked or not ->  segment, ten films, and the reason for each
GET  /rules       a film                    ->  its strongest association rules
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, pipeline, ratings, settings
from .choice import NAMES
from .exam import top
from .recommender import Recommender

log = logging.getLogger("film_intelligence.api")
EXPLAINED = 20  # loved films that are tried as reasons
Film = Annotated[int, Field(ge=1, le=17_770, description="The number of a film in the data")]


class Taste(BaseModel):
    """What somebody tells us about themselves. Nothing of it is stored."""

    model_config = ConfigDict(extra="forbid")
    loved: Annotated[list[Film], Field(max_length=200, examples=[[2452, 11521]])] = []
    not_loved: Annotated[list[Film], Field(max_length=200)] = []
    count: int = Field(settings.SLOTS, ge=1, le=50)
    limit: bool = Field(True, description="Use the prices, so that no film is on more than one list in twenty")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state
    here = pipeline.folder(settings.TEST[0])
    s.model = Recommender.load(here)
    s.titles, s.years = ratings.titles()
    prices = here / "prices.npz"
    s.price = np.load(prices)[f"{settings.LIMIT:g}"] if prices.exists() else np.zeros(s.model.films, np.float32)
    yield


app = FastAPI(
    title="Film recommendation intelligence", version=__version__, lifespan=lifespan,
    description="Which ten films should this person see, and why.",
)  # fmt: skip


@app.middleware("http")
async def write_down(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    took = 1000 * (time.perf_counter() - started)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, took)
    return response


def _film(s, row: int) -> dict:
    return {"film": int(row) + 1, "title": s.titles[row], "year": int(s.years[row]) or None}


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "version": __version__, "films": request.app.state.model.films}


@app.get("/films")
def films(request: Request, search: Annotated[str, Query(min_length=2, max_length=60)]) -> list[dict]:
    """Find a film by a part of its title, the best known first."""
    s = request.app.state
    found = [k for k, t in enumerate(s.titles) if search.lower() in t.lower()]
    return [_film(s, k) for k in sorted(found, key=lambda k: -s.model.lately[k])[:25]]


@app.post("/recommend")
def recommend(taste: Taste, request: Request) -> dict:
    """Ten films for somebody who has just told us about a few others."""
    s = request.app.state
    m: Recommender = s.model
    if both := set(taste.loved) & set(taste.not_loved):
        raise HTTPException(422, f"Loved and not loved at the same time: {sorted(both)}")
    told = [f - 1 for f in dict.fromkeys(taste.loved)], [f - 1 for f in dict.fromkeys(taste.not_loved)]
    views, shares = m.views(*m.newcomer(*told))
    v = m.utility(views)
    high = v.max()
    v -= high + np.log(np.exp(v - high).sum())
    chance = m.chance(v, np.array([len(told[0])]))
    worth = chance - s.price if taste.limit else chance
    worth[~np.isfinite(v)] = -np.inf
    best = top(worth, taste.count)[0]
    weight = m.logit.b / m.logit.scale
    usual = np.array([np.mean(x[0][np.isfinite(x[0])]) for x in views])
    few = told[0][-EXPLAINED:]  # each of these costs one more question to the model
    speaks = m.reasons(*told, best, EXPLAINED) if few else np.zeros((1, len(best)))
    answer = []
    for k, f in enumerate(best):
        adds = {n: round(float(w * (x[0, f] - u)), 2) for n, w, x, u in zip(NAMES, weight, views, usual, strict=True)}
        most = int(speaks[:, k].argmax())
        because = _film(s, few[most]) | {"adds": round(float(speaks[most, k]), 2)} if speaks[most, k] > 0 else None
        answer.append(_film(s, f) | {"chance": round(float(chance[0, f]), 3), "adds": adds, "because_of": because})
    return {"segment": int(shares[0].argmax()), "share": round(float(shares[0].max()), 2), "films": answer}


@app.get("/rules")
def rules(request: Request, film: Annotated[int, Query(ge=1, le=17_770)]) -> list[dict]:
    """The films most often loved together with this one, compared with chance."""
    s = request.app.state
    r = s.model.rules
    if r.place[film - 1] < 0:
        raise HTTPException(404, "Too few members have loved this film for a rule.")
    pull = r.pull[r.place[film - 1]]
    return [
        _film(s, r.films[k]) | {"fair_lift": round(float(np.exp(pull[k])), 2)}
        for k in np.argsort(-pull)[:15]
        if pull[k] > 0
    ]
