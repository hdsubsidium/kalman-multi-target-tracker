"""Data association: Mahalanobis gating plus a global nearest-neighbour assignment.

For every track/measurement pair the squared Mahalanobis distance is::

    d^2 = nu^T S^-1 nu,   nu = z - H x^-,
    S  = H P^- H^T + R.

Under the linear-Gaussian model and a correct track, ``d^2`` is chi-square
distributed with two degrees of freedom, so a gate at probability ``p`` is
``chi2.ppf(p, df=2)`` (about 9.21 at ``p = 0.99``).  Pairs outside the gate are
declared impossible and given a large finite cost; the remaining rectangular
assignment problem is solved exactly with the Hungarian algorithm
(``scipy.optimize.linear_sum_assignment``).  This is the *global* nearest
neighbour rule: the sum of costs is minimised, not each track independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

#: Finite cost used for gated-out pairs.  Finite (rather than ``inf``) keeps the
#: assignment problem well conditioned; those pairs are dropped afterwards.
GATED_COST = 1.0e9


@lru_cache(maxsize=32)
def gate_threshold(probability: float = 0.99, dof: int = 2) -> float:
    """Chi-square gate for a given probability and degrees of freedom."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be in (0, 1)")
    if dof <= 0:
        raise ValueError("dof must be positive")
    return float(chi2.ppf(probability, df=dof))


@dataclass(frozen=True)
class AssociationResult:
    matches: tuple[tuple[int, int], ...]
    unassigned_tracks: tuple[int, ...]
    unassigned_measurements: tuple[int, ...]
    d2: np.ndarray
    cost: np.ndarray
    threshold: float


def squared_mahalanobis(
    tracks: list,
    measurements: np.ndarray,
    meas_cov: np.ndarray,
) -> np.ndarray:
    """Return the ``(n_tracks, n_measurements)`` matrix of squared distances."""
    measurements = np.asarray(measurements, dtype=float).reshape(-1, 2)
    if not tracks or len(measurements) == 0:
        return np.zeros((len(tracks), len(measurements)))

    d2 = np.empty((len(tracks), len(measurements)), dtype=float)
    for row, track in enumerate(tracks):
        for col, z in enumerate(measurements):
            d2[row, col] = track.mahalanobis_sq(z, meas_cov)
    return d2


def associate(
    tracks: list,
    measurements: np.ndarray,
    meas_cov: np.ndarray,
    gate_prob: float = 0.99,
) -> AssociationResult:
    """Gate and assign measurements to predicted tracks.

    Parameters
    ----------
    tracks:
        Objects exposing ``mahalanobis_sq(z, R)`` (normally
        :class:`kalman_mtt.filter.KalmanFilter`).
    measurements:
        ``(M, 2)`` array of Cartesian positions.
    meas_cov:
        ``2x2`` measurement noise covariance.
    gate_prob:
        Probability mass of the chi-square gate.

    Returns
    -------
    AssociationResult
        Matched ``(track_index, measurement_index)`` pairs, the leftovers on
        both sides, and the raw distance/cost matrices for diagnostics.
    """
    measurements = np.asarray(measurements, dtype=float).reshape(-1, 2)
    threshold = gate_threshold(float(gate_prob))
    d2 = squared_mahalanobis(tracks, measurements, meas_cov)

    if d2.size == 0:
        return AssociationResult(
            matches=(),
            unassigned_tracks=tuple(range(len(tracks))),
            unassigned_measurements=tuple(range(len(measurements))),
            d2=d2,
            cost=np.zeros_like(d2),
            threshold=threshold,
        )

    cost = np.where(d2 <= threshold, d2, GATED_COST)
    rows, cols = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for row, col in zip(rows, cols):
        if cost[row, col] < GATED_COST:
            matches.append((int(row), int(col)))
            matched_rows.add(int(row))
            matched_cols.add(int(col))

    return AssociationResult(
        matches=tuple(matches),
        unassigned_tracks=tuple(i for i in range(len(tracks)) if i not in matched_rows),
        unassigned_measurements=tuple(i for i in range(len(measurements)) if i not in matched_cols),
        d2=d2,
        cost=cost,
        threshold=threshold,
    )
