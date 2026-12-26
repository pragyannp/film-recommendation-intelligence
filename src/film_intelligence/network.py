"""The network of films: who is loved together with whom, its communities, and its hubs.

The first version joined every film to every other one, 11,175 of 11,175 possible links, so that Louvain had
nothing to separate (modularity 0.02). Here a film keeps only its strongest partners, and only where the fair
lift says that the pair is loved together clearly more often than chance would have it.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from . import settings
from .rules import Pairs


def build(
    pairs: Pairs, partners: int = 10, lift: float = 1.5, at_least: int = 50, films: int | None = None
) -> nx.Graph:
    """Nodes are the rows of `pairs`, and a link weighs log(fair lift)."""
    n = films or len(pairs.films)
    fair = pairs.fair[:n, :n].copy()
    fair[pairs.both[:n, :n] < at_least] = 0
    best = np.argsort(-fair, axis=1, kind="stable")[:, :partners]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n):
        g.add_weighted_edges_from((i, int(j), float(np.log(fair[i, j]))) for j in best[i] if fair[i, j] >= lift)
    return g


def communities(
    g: nx.Graph, tries: int = 10, smallest: int = 12, seed: int = settings.SEED
) -> tuple[np.ndarray, float]:
    """The best of several runs of Louvain. Films in a community smaller than `smallest` get -1."""
    runs = [nx.community.louvain_communities(g, weight="weight", seed=seed + t) for t in range(tries)]
    best = max(runs, key=lambda c: nx.community.modularity(g, c, weight="weight"))
    label = np.full(g.number_of_nodes(), -1, np.int16)
    for number, films in enumerate(sorted((c for c in best if len(c) >= smallest), key=len, reverse=True)):
        label[list(films)] = number
    return label, float(nx.community.modularity(g, best, weight="weight"))


def by_chance(g: nx.Graph, times: int = 5, seed: int = settings.SEED) -> float:
    """The modularity Louvain finds when every film keeps its number of links but the partners are drawn anew."""
    found = []
    for t in range(times):
        random = nx.Graph(nx.configuration_model([d for _, d in g.degree], seed=seed + t))
        random.remove_edges_from(list(nx.selfloop_edges(random)))
        found.append(nx.community.modularity(random, nx.community.louvain_communities(random, seed=seed + t)))
    return float(np.mean(found))


def hubs(g: nx.Graph) -> np.ndarray:
    """PageRank: how often somebody who follows the links at random comes past a film."""
    rank = nx.pagerank(g, alpha=0.85, weight="weight")
    return np.array([rank[k] for k in range(g.number_of_nodes())])


def betweenness(g: nx.Graph, sample: int = 300, seed: int = settings.SEED) -> np.ndarray:
    """How often a film lies on the shortest way between two others: the bridges between tastes."""
    far = {(a, b): 1 / w for a, b, w in g.edges(data="weight")}
    nx.set_edge_attributes(g, far, "far")
    b = nx.betweenness_centrality(g, k=min(sample, g.number_of_nodes()), weight="far", seed=seed)
    return np.array([b[k] for k in range(g.number_of_nodes())])


def on_a_map(pairs) -> np.ndarray:
    """Where the films lie on a map, from 0 to 1: t-SNE on the fair lift, so that films loved by the same members come
    together."""
    from sklearn.manifold import TSNE

    near = np.log(np.maximum(pairs.fair, 0.05))
    near[pairs.both < 50] = np.log(0.05)
    far = near.max() - near
    np.fill_diagonal(far, 0)
    model = TSNE(perplexity=22, metric="precomputed", init="random", random_state=settings.SEED, max_iter=1500)
    xy = model.fit_transform(far.astype(np.float32))
    order = np.argsort(np.argsort(xy, axis=0), axis=0) / (len(xy) - 1)  # half way to an even spread, which saves room
    low, high = np.quantile(xy, 0.005, axis=0), np.quantile(xy, 0.995, axis=0)
    return 0.55 * np.clip((xy - low) / (high - low), 0, 1) + 0.45 * order
