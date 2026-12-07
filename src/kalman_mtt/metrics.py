"""Scoring: position/velocity RMSE and track purity.

Position RMSE is computed per frame with a gated optimal (Hungarian) matching
between confirmed track estimates and ground-truth targets.  Pairs farther
apart than ``match_radius`` are forbidden *before* the assignment, so the
solver first maximises the number of valid pairs and only then minimises their
total distance.  A spurious track far from every target therefore lowers
precision (see the false-track ratio) instead of displacing a valid match.

Track purity is measurement-centric: for each confirmed track it is the share
of its associated measurements that came from the track's dominant true
target.  Clutter associations count in the denominator only.  The reported
value is weighted by track length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .track import StepResult, Track


@dataclass
class TrackingMetrics:
    rmse_position: float
    rmse_velocity: float
    mean_purity: float
    mean_confirmed_tracks: float
    mean_targets: float
    false_track_ratio: float
    n_track_ids: int
    n_false_tracks: int
    n_matched_samples: int
    per_step_rmse: list[float] = field(default_factory=list, repr=False)
    per_step_tracks: list[int] = field(default_factory=list, repr=False)

    def as_dict(self, include_series: bool = False) -> dict:
        data = {
            "rmse_position_m": _finite_or_none(self.rmse_position),
            "rmse_velocity_mps": _finite_or_none(self.rmse_velocity),
            "mean_track_purity": float(self.mean_purity),
            "mean_confirmed_tracks": float(self.mean_confirmed_tracks),
            "mean_true_targets": float(self.mean_targets),
            "false_track_ratio": float(self.false_track_ratio),
            "n_track_ids": int(self.n_track_ids),
            "n_false_tracks": int(self.n_false_tracks),
            "n_matched_samples": int(self.n_matched_samples),
        }
        if include_series:
            data["per_step_rmse_m"] = [_finite_or_none(v) for v in self.per_step_rmse]
            data["per_step_confirmed_tracks"] = [int(v) for v in self.per_step_tracks]
        return data

    def summary(self) -> str:
        return "\n".join(
            [
                f"Position RMSE        {_fmt(self.rmse_position)} m",
                f"Velocity RMSE        {_fmt(self.rmse_velocity)} m/s",
                f"Mean track purity    {self.mean_purity:.3f}",
                f"Confirmed tracks     {self.mean_confirmed_tracks:.2f} "
                f"(truth {self.mean_targets:.2f})",
                f"False track ratio    {self.false_track_ratio:.3f}",
                f"Confirmed track IDs  {self.n_track_ids}",
                f"Matched positions    {self.n_matched_samples}",
            ]
        )


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _fmt(value: float) -> str:
    return f"{value:.2f}" if np.isfinite(value) else "n/a"


def _gated_assignment(
    distances: np.ndarray, match_radius: float
) -> list[tuple[int, int]]:
    """Match estimates to targets within ``match_radius``.

    The raw Hungarian solution can pair a very close estimate with a forbidden
    (too distant) target and thereby consume a target that another estimate
    could have matched.  Valid pairs get a large negative bonus so the solver
    maximises their number before minimising total distance, forbidden pairs
    get a penalty larger than any total bonus, and dummy rows/columns let every
    real node stay unmatched at zero cost.
    """
    n_rows, n_cols = distances.shape
    size = n_rows + n_cols
    valid = distances <= match_radius

    # Scale the bonus by the largest *valid* distance only.  Forbidden pairs
    # can be arbitrarily far apart (a spurious estimate may sit at 1e18 m);
    # using the full matrix maximum makes the bonus so large that
    # ``distance - bonus`` rounds every valid cost to the same float, so the
    # solver can no longer rank valid matches by distance.  ``(size + 1)``
    # copies of the largest valid distance always fit under one bonus, hence
    # gaining one more valid pair beats any distance saved by giving it up.
    max_valid = float(distances[valid].max()) if valid.any() else 0.0
    bonus = (max_valid + 1.0) * (size + 1)
    forbidden = (size + 1) * bonus

    cost = np.zeros((size, size))
    cost[:n_rows, :n_cols] = forbidden
    # Only touch valid cells: subtracting the bonus from a 1e18 forbidden
    # distance would burn float precision for a value that is overwritten.
    cost[:n_rows, :n_cols][valid] = distances[valid] - bonus

    rows, cols = linear_sum_assignment(cost)
    return [
        (int(row), int(col))
        for row, col in zip(rows, cols)
        if row < n_rows and col < n_cols and valid[row, col]
    ]


def compute_metrics(
    history: Sequence[StepResult],
    truth: np.ndarray,
    velocities: np.ndarray,
    tracks: Iterable[Track],
    match_radius: float = 50.0,
) -> TrackingMetrics:
    """Score a completed run against ground truth.

    ``truth`` and ``velocities`` have shape ``(n_steps, n_targets, 2)`` and must
    be aligned with ``history``.  ``tracks`` should include retired tracks as
    well (``TrackManager.all_tracks``) so that short-lived false tracks are
    penalised rather than forgotten.
    """
    truth = np.asarray(truth, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    if truth.shape != velocities.shape or truth.ndim != 3 or truth.shape[2] != 2:
        raise ValueError("truth and velocities must both be (n_steps, n_targets, 2)")
    if len(history) != truth.shape[0]:
        raise ValueError("history and truth must have the same number of steps")
    if match_radius <= 0:
        raise ValueError("match_radius must be positive")

    sq_pos_errors: list[float] = []
    sq_vel_errors: list[float] = []
    per_step_rmse: list[float] = []
    per_step_tracks: list[int] = []

    for step, result in enumerate(history):
        snapshots = result.confirmed
        per_step_tracks.append(len(snapshots))
        n_true = truth.shape[1]

        if not snapshots or n_true == 0:
            per_step_rmse.append(float("nan"))
            continue

        estimates = np.vstack([s.position for s in snapshots])
        targets = truth[step]
        distances = np.linalg.norm(estimates[:, None, :] - targets[None, :, :], axis=2)
        pairs = _gated_assignment(distances, match_radius)

        step_sq: list[float] = []
        for row, col in pairs:
            delta = estimates[row] - targets[col]
            step_sq.append(float(delta @ delta))
            v_delta = snapshots[row].velocity - velocities[step, col]
            sq_vel_errors.append(float(v_delta @ v_delta))
        sq_pos_errors.extend(step_sq)
        per_step_rmse.append(float(np.sqrt(np.mean(step_sq))) if step_sq else float("nan"))

    rmse_position = float(np.sqrt(np.mean(sq_pos_errors))) if sq_pos_errors else float("nan")
    rmse_velocity = float(np.sqrt(np.mean(sq_vel_errors))) if sq_vel_errors else float("nan")

    confirmed_tracks = [t for t in tracks if t.was_confirmed]
    weighted = 0.0
    weight = 0
    n_false = 0
    for track in confirmed_tracks:
        n = len(track.assigned_sources)
        if n == 0:
            continue
        weighted += track.purity * n
        weight += n
        if track.purity < 0.5:
            n_false += 1

    mean_purity = weighted / weight if weight else 0.0
    n_ids = len(confirmed_tracks)
    false_ratio = n_false / n_ids if n_ids else 0.0

    return TrackingMetrics(
        rmse_position=rmse_position,
        rmse_velocity=rmse_velocity,
        mean_purity=float(mean_purity),
        mean_confirmed_tracks=float(np.mean(per_step_tracks)) if per_step_tracks else 0.0,
        mean_targets=float(truth.shape[1]),
        false_track_ratio=float(false_ratio),
        n_track_ids=n_ids,
        n_false_tracks=n_false,
        n_matched_samples=len(sq_pos_errors),
        per_step_rmse=per_step_rmse,
        per_step_tracks=per_step_tracks,
    )
