"""Member segments: clustering that is learnt together with the encoder-decoder.

An ordinary encoder-decoder expects its positions to lie under one bell curve. Here the curve is replaced by a
mixture of K of them, so that the positions and the segments are learnt from the same loss
(variational deep embedding, Jiang et al. 2017):

    p(z) = sum over k of pi_k N(z; mu_k, sigma^2)
    share of segment k in member u = pi_k N(z_u; mu_k, sigma^2) / sum over j of pi_j N(z_u; mu_j, sigma^2)

All bells share one width in every direction. With widths of their own, some of them only collected the members we
know little about, whatever these like.

It is compared with K-Means on the five behaviour features of the first version, with K-Means and a Gaussian
mixture on ready-made positions, and with HDBSCAN, which only calls something a segment if it is denser than its
surroundings.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from torch import nn

from . import settings
from .encoder_decoder import Past


class Mixture(nn.Module):
    """The prior p(z) with one bell per segment."""

    def __init__(self, weights: np.ndarray, means: np.ndarray, variances: np.ndarray):
        super().__init__()
        as_ = lambda a: nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))  # noqa: E731
        self.pi, self.mu, self.log_var = as_(np.log(weights)), as_(means), as_(np.log(variances))

    def parts(self, z: torch.Tensor) -> torch.Tensor:
        """log(pi_k N(z; mu_k, sigma_k^2)) for every member and segment."""
        far = (z[:, None] - self.mu) ** 2 / self.log_var.exp()
        return torch.log_softmax(self.pi, 0) - 0.5 * (math.log(2 * math.pi) + self.log_var + far).sum(2)

    def forward(self, m: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """How far the encoder's bell for a member is from the mixture (the KL term, at the drawn z)."""
        own = -0.5 * (math.log(2 * math.pi) + s + (z - m) ** 2 / s.exp()).sum(1)
        return own - torch.logsumexp(self.parts(z), 1)

    @torch.no_grad()
    def shares(self, z: np.ndarray, block: int = 50_000) -> np.ndarray:
        """How much of every member belongs to every segment. The rows add up to one."""
        parts = [
            torch.softmax(self.parts(torch.from_numpy(z[a : a + block])), 1).numpy() for a in range(0, len(z), block)
        ]
        return np.concatenate(parts)


def bells(z: np.ndarray, k: int, seed: int = settings.SEED, sample: int = 60_000) -> GaussianMixture:
    """A Gaussian mixture on ready-made positions. It is also where the joint training starts from."""
    rng = np.random.default_rng(seed)
    some = z[rng.choice(len(z), min(sample, len(z)), replace=False)]
    return GaussianMixture(k, covariance_type="diag", random_state=seed, max_iter=200, n_init=2, reg_covar=1e-4).fit(
        some
    )


def start(z: np.ndarray, k: int, seed: int = settings.SEED) -> Mixture:
    """Where the joint training begins: the centres of K-Means, and one common width for all bells.

    With a width of its own, a bell prefers to collect the members we know little about, whatever they like.
    """
    label = k_means(z, k, seed)
    many = np.bincount(label, minlength=k)
    means = np.stack([z[label == c].mean(0) for c in range(k)])
    return Mixture(many / many.sum(), means, ((z - means[label]) ** 2).mean(0, keepdims=True))


def k_means(x: np.ndarray, k: int, seed: int = settings.SEED) -> np.ndarray:
    return MiniBatchKMeans(k, random_state=seed, batch_size=8192, n_init=5, max_iter=200).fit_predict(x)


def learner(x: np.ndarray, k: int, seed: int):
    """K-Means as a function that can label anybody, for the comparison of two halves."""
    return MiniBatchKMeans(k, random_state=seed, batch_size=8192, n_init=5, max_iter=200).fit(x).predict


def standard(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean(0)) / (x.std(0) + 1e-9)).astype(np.float32)


def dense_groups(z: np.ndarray, sample: int = 15_000, seed: int = settings.SEED) -> dict[str, float]:
    """HDBSCAN on a sample: how many dense groups there are, and how many members lie in none of them."""
    rng = np.random.default_rng(seed)
    some = z[rng.choice(len(z), min(sample, len(z)), replace=False)]
    label = HDBSCAN(min_cluster_size=max(50, len(some) // 100), min_samples=10, copy=True).fit_predict(some)
    return {"groups": int(label.max() + 1), "outside": float((label < 0).mean())}


def agreement(label_of, z: np.ndarray, k: int, times: int = 5, seed: int = settings.SEED) -> float:
    """Whether another half of the members would give the same segments: the mean adjusted Rand index.

    label_of(part, k, seed) learns the segments on a part and returns a function that labels any positions.
    """
    rng = np.random.default_rng(seed)
    judge = z[rng.choice(len(z), min(20_000, len(z)), replace=False)]
    scores = []
    for n in range(times):
        order = rng.permutation(len(z))
        a, b = (label_of(z[half], k, seed + n) for half in np.array_split(order, 2))
        scores.append(adjusted_rand_score(a(judge), b(judge)))
    return float(np.mean(scores))


def campaign(
    p: Past, end: np.ndarray, today: int, members: np.ndarray, label: np.ndarray, days: int = 30, hold: float = 50
) -> np.ndarray:
    """One list for each segment, which is all a campaign can use: how often its members loved a film lately.

    A small segment is pulled towards the taste of everybody, as if `hold` further films had been loved in it.
    """
    k = int(label.max()) + 1
    at, owner = p.rows(p.start[members], end[members])
    keep = p.good[at] & (p.day[at] >= today - days)
    count = np.bincount(label[owner[keep]] * p.films + p.film[at[keep]].astype(np.int64), minlength=k * p.films)
    count = count.reshape(k, p.films).astype(float)
    everybody = count.sum(0) / count.sum()
    return ((count + hold * everybody) / (count.sum(1, keepdims=True) + hold)).astype(np.float32)
