"""Acquisition functions for finding regime boundaries, and batch selection.

All scores take posterior samples of class probabilities ``P`` with shape
(n_samples, n_points, n_classes) - the common output of every surrogate.

* ``bald``    – mutual information between the label and the model (epistemic only):
                H[E_s p_s] - E_s H[p_s]. Ignores places where seeds genuinely disagree,
                so the budget is not wasted re-sampling irreducible noise. Default.
* ``entropy`` – predictive entropy H[E_s p_s] (epistemic + aleatoric).
* ``margin``  – 1 - (p_top1 - p_top2) of the mean prediction; large right on a boundary.
* ``random``  – uniform baseline (for comparisons).

Exploration term (``explore_weight`` > 0, see :func:`add_exploration`): the score used for selection
becomes  score / max(score) + w * d / max(d),  d = distance (unit space) to the nearest labeled point.
Ensemble uncertainty (TabICL, RF) does not grow away from the data, so without it a region behind a
single known class is never visited; the term adds the "far from data = uncertain" part a GP has.

Batch strategies (``[acquisition].batch_strategy``):

* ``diverse`` – greedy picks with a distance penalty so a batch spreads along the boundary (default).
* ``top_k``   – pure-uncertainty baseline: the q highest scores, no diversity.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

_EPS = 1e-12


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def entropy(P: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    return _entropy(P.mean(axis=0))


def bald(P: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    return np.maximum(_entropy(P.mean(axis=0)) - _entropy(P).mean(axis=0), 0.0)


def margin(P: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    m = np.sort(P.mean(axis=0), axis=-1)
    return 1.0 - (m[:, -1] - m[:, -2]) if m.shape[-1] > 1 else np.zeros(m.shape[0])


def random_scores(P: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    return rng.random(P.shape[1])


ACQUISITIONS: dict[str, Callable[..., np.ndarray]] = {
    "bald": bald,
    "entropy": entropy,
    "margin": margin,
    "random": random_scores,
}


def get_acquisition(name: str) -> Callable[..., np.ndarray]:
    if name not in ACQUISITIONS:
        raise ValueError(f"unknown acquisition {name!r}; choose one of {sorted(ACQUISITIONS)}")
    return ACQUISITIONS[name]


def distance_to_labeled(X_unit: np.ndarray, labeled_unit: np.ndarray) -> np.ndarray:
    """Distance of every candidate to its nearest labeled point (unit space); inf without labeled points."""
    X_unit, labeled_unit = np.asarray(X_unit, float), np.asarray(labeled_unit, float)
    if len(labeled_unit) == 0:
        return np.full(len(X_unit), np.inf)
    out = np.empty(len(X_unit))
    for start in range(0, len(X_unit), 4096):                     # chunked: pools can be large
        diff = X_unit[start:start + 4096, None, :] - labeled_unit[None, :, :]
        out[start:start + 4096] = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    return out


def add_exploration(scores: np.ndarray, distance: np.ndarray, weight: float,
                    available: np.ndarray | None = None) -> np.ndarray:
    """Selection score  score / max(score) + weight * distance / max(distance)  (max over available).

    Both parts are scaled to [0, 1] over the available candidates, so ``weight`` is the trade-off:
    0 = acquisition only, 1 = uncertainty and distance count equally, large = mostly space filling.
    """
    scores = np.asarray(scores, float)
    if weight <= 0:
        return scores
    mask = np.isfinite(scores) & np.isfinite(distance)
    if available is not None:
        mask &= np.asarray(available, bool)
    if not mask.any():
        return scores
    s_max, d_max = float(scores[mask].max()), float(distance[mask].max())
    s = scores / s_max if s_max > 0 else np.zeros_like(scores)
    d = distance / d_max if d_max > 0 else np.zeros_like(scores)
    return np.where(np.isfinite(d), s + weight * d, s)


BATCH_STRATEGIES = ("diverse", "top_k")


def select_top_k(scores: np.ndarray, q: int, available: np.ndarray | None = None) -> list[int]:
    """Pure-uncertainty baseline: the q highest scores, no diversity at all."""
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores) if available is None else (np.asarray(available, bool) & np.isfinite(scores))
    if not valid.any() or q <= 0:
        return []
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(-scores[idx], kind="stable")]
    return [int(i) for i in order[:q]]


def choose_batch(strategy: str, scores: np.ndarray, X_unit: np.ndarray, q: int, radius: float,
                 available: np.ndarray | None = None) -> list[int]:
    """``"diverse"``: greedy with distance penalty (default). ``"top_k"``: plain top-q baseline."""
    if strategy == "top_k":
        return select_top_k(scores, q, available)
    if strategy == "diverse":
        return select_batch(scores, X_unit, q, radius, available)
    raise ValueError(f"unknown batch_strategy {strategy!r}; choose one of {BATCH_STRATEGIES}")


def select_batch(scores: np.ndarray, X_unit: np.ndarray, q: int, radius: float,
                 available: np.ndarray | None = None) -> list[int]:
    """Greedy batch selection with a soft distance penalty.

    After picking the best candidate, every score is multiplied by
    ``1 - exp(-(d / radius)^2)`` (d = distance in unit space), so the next picks spread out
    along the boundary instead of clustering at its single most uncertain spot.
    ``radius = 0`` gives plain top-q.
    """
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores) if available is None else (np.asarray(available, bool) & np.isfinite(scores))
    if not valid.any() or q <= 0:
        return []
    # multiplicative penalties need positive scores; only shift when some are negative, so the
    # lowest-scoring candidate keeps a real (non-zero) score
    s = scores - min(float(scores[valid].min()), 0.0) + _EPS
    chosen: list[int] = []
    for _ in range(min(q, int(valid.sum()))):
        i = int(np.argmax(np.where(valid, s, -np.inf)))
        chosen.append(i)
        valid[i] = False
        if radius > 0:
            d2 = ((X_unit - X_unit[i]) ** 2).sum(axis=1)
            s = s * (1.0 - np.exp(-d2 / radius**2))
    return chosen


# ---------------------------------------------------------------- regression AL (pnm_al/regression.py)
REGRESSION_ACQUISITIONS = ("gradient_uncertainty", "uncertainty")


def gradient_uncertainty(sd: np.ndarray, grad_mean: np.ndarray, grad_var: np.ndarray) -> np.ndarray:
    """sd * sqrt(E|gradient|^2): large where y changes fast (or may do so) and is not known well yet."""
    return np.asarray(sd) * np.sqrt((np.asarray(grad_mean) ** 2).sum(axis=1) + np.asarray(grad_var).sum(axis=1))


def select_with_quota(scores: np.ndarray, sd: np.ndarray, coords: np.ndarray, q: int, radius: float,
                      available: np.ndarray, n_uncertainty: int = 0, region: np.ndarray | None = None,
                      n_region: int = 0) -> list[tuple[int, str]]:
    """Greedy batch as in :func:`select_batch` (distance in ``coords``), with reserved places.

    Free places go to the highest score first. If fewer than ``n_region`` of those lie in ``region``, the
    next places go to the best scores inside it; the last ``n_uncertainty`` places go to the largest ``sd``.
    Returns (index, reason) pairs, reason = "score" | "region" | "uncertainty".
    """
    if n_uncertainty + n_region > q:
        raise ValueError(f"the reserved places ({n_uncertainty} + {n_region}) exceed the batch size {q}")
    region = np.zeros(len(scores), bool) if region is None else np.asarray(region, bool)
    valid = np.asarray(available, bool) & np.isfinite(scores)
    damping = np.ones(len(scores))
    chosen: list[tuple[int, str]] = []
    while len(chosen) < q and valid.any():
        left = q - len(chosen)
        missing = max(0, n_region - sum(bool(region[i]) for i, _ in chosen))
        if left <= n_uncertainty:
            values, mask, reason = sd, valid, "uncertainty"
        elif left <= n_uncertainty + missing and (valid & region).any():
            values, mask, reason = scores, valid & region, "region"
        else:
            values, mask, reason = scores, valid, "score"
        i = int(np.argmax(np.where(mask, (values + _EPS) * damping, -np.inf)))
        chosen.append((i, reason))
        valid[i] = False
        if radius > 0:
            damping = damping * (1.0 - np.exp(-((coords - coords[i]) ** 2).sum(axis=1) / radius**2))
    return chosen
