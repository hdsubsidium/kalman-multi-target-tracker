import json

import numpy as np
import pytest

from kalman_mtt.filter import KalmanFilter
from kalman_mtt.metrics import TrackingMetrics, _gated_assignment, compute_metrics
from kalman_mtt.track import StepResult, Track, TrackSnapshot, TrackState


def snapshot(track_id: int, position, velocity) -> TrackSnapshot:
    return TrackSnapshot(
        track_id=track_id,
        position=np.asarray(position, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
        age=1,
    )


def scoring_track(track_id: int, sources: list[int]) -> Track:
    kf = KalmanFilter.from_position(np.zeros(2), np.eye(2))
    track = Track(track_id, kf, 0.0, np.eye(2), initial_source=None)
    track.assigned_sources = list(sources)
    track.was_confirmed = True
    track.state = TrackState.CONFIRMED
    return track


def test_perfect_tracking_scores_zero_rmse_and_full_purity():
    truth = np.array(
        [
            [[0.0, 0.0], [10.0, 0.0]],
            [[1.0, 0.0], [10.0, 2.0]],
        ]
    )
    velocity = np.array(
        [
            [[1.0, 0.0], [0.0, 2.0]],
            [[1.0, 0.0], [0.0, 2.0]],
        ]
    )
    history = [
        StepResult(
            time=0.0,
            confirmed=(snapshot(1, [0.0, 0.0], [1.0, 0.0]), snapshot(2, [10.0, 0.0], [0.0, 2.0])),
            assignments=(),
            n_measurements=2,
        ),
        StepResult(
            time=1.0,
            confirmed=(snapshot(1, [1.0, 0.0], [1.0, 0.0]), snapshot(2, [10.0, 2.0], [0.0, 2.0])),
            assignments=(),
            n_measurements=2,
        ),
    ]
    tracks = [scoring_track(1, [0, 0]), scoring_track(2, [1, 1])]

    metrics = compute_metrics(history, truth, velocity, tracks)

    assert metrics.rmse_position == pytest.approx(0.0, abs=1e-12)
    assert metrics.rmse_velocity == pytest.approx(0.0, abs=1e-12)
    assert metrics.mean_purity == pytest.approx(1.0)
    assert metrics.mean_confirmed_tracks == 2.0
    assert metrics.n_false_tracks == 0
    assert metrics.n_matched_samples == 4


def test_rmse_is_euclidean_distance():
    truth = np.zeros((1, 1, 2))
    velocity = np.zeros((1, 1, 2))
    history = [
        StepResult(
            time=0.0,
            confirmed=(snapshot(1, [3.0, 4.0], [0.0, 0.0]),),
            assignments=(),
            n_measurements=1,
        )
    ]

    metrics = compute_metrics(history, truth, velocity, [scoring_track(1, [0])])

    assert metrics.rmse_position == pytest.approx(5.0)
    assert metrics.rmse_velocity == pytest.approx(0.0)


def test_velocity_error_is_scored_independently():
    truth = np.zeros((1, 1, 2))
    velocity = np.array([[[0.0, 0.0]]])
    history = [
        StepResult(0.0, (snapshot(1, [0.0, 0.0], [0.0, 3.0]),), (), 1)
    ]

    metrics = compute_metrics(history, truth, velocity, [scoring_track(1, [0])])

    assert metrics.rmse_position == pytest.approx(0.0)
    assert metrics.rmse_velocity == pytest.approx(3.0)


def test_track_beyond_match_radius_is_not_scored():
    truth = np.zeros((1, 1, 2))
    velocity = np.zeros((1, 1, 2))
    history = [
        StepResult(0.0, (snapshot(1, [500.0, 0.0], [0.0, 0.0]),), (), 1)
    ]

    metrics = compute_metrics(history, truth, velocity, [scoring_track(1, [0])], match_radius=50.0)

    assert np.isnan(metrics.rmse_position)
    assert metrics.n_matched_samples == 0
    assert np.isnan(metrics.per_step_rmse[0])


def test_gated_assignment_maximises_valid_matches_before_distance():
    """Gating must happen before the assignment, not after it.

    The four points form a quadrilateral whose pairwise distances are 1, 50,
    50 and 51 m.  Minimising the raw total distance pairs the 1 m and the 51 m
    edges (total 52 m), but the 51 m edge is outside a 50 m match radius, so
    that "optimal" assignment keeps only one valid pair.  Pairing the two 50 m
    edges is 48 m more expensive yet yields two valid matches; a gated
    assignment must prefer it.
    """
    c = 23.0 / 49.0
    s = 12.0 * np.sqrt(13.0) / 49.0
    est_a = np.array([0.0, 0.0])
    est_b = np.array([1.0 + 50.0 * c, 50.0 * s])
    target_1 = np.array([1.0, 0.0])
    target_2 = np.array([50.0, 0.0])

    truth = np.stack([target_1, target_2])[None, :, :]
    velocity = np.zeros_like(truth)
    history = [
        StepResult(
            0.0,
            (
                snapshot(1, est_a, [0.0, 0.0]),
                snapshot(2, est_b, [0.0, 0.0]),
            ),
            (),
            2,
        )
    ]

    metrics = compute_metrics(
        history,
        truth,
        velocity,
        [scoring_track(1, [0]), scoring_track(2, [1])],
        match_radius=50.0,
    )

    assert metrics.n_matched_samples == 2
    assert metrics.per_step_rmse[0] == pytest.approx(50.0)
    assert metrics.rmse_position == pytest.approx(50.0)


def test_gated_assignment_ignores_huge_forbidden_distances():
    """Forbidden distances must not scale the bonus that ranks valid matches.

    A pairwise distance of 1e18 (an estimate far outside the gate) used to set
    ``bonus`` from ``distances.max()``.  Subtracting that bonus from every
    valid cost erased the 1 m / 9 m distinction in float64, so the solver
    minimised a flat matrix and returned the diagonal (total 22 m) instead of
    the true minimum-cost valid assignment (total 8 m).
    """
    distances = np.array(
        [
            [9.0, 1.0, 1e18],
            [2.0, 8.0, 3.0],
            [7.0, 6.0, 5.0],
        ]
    )

    pairs = _gated_assignment(distances, match_radius=50.0)

    assert sorted(pairs) == [(0, 1), (1, 0), (2, 2)]
    assert sum(distances[r, c] for r, c in pairs) == pytest.approx(8.0)


def test_spurious_far_estimate_does_not_erase_valid_match_distances():
    """A 1e18 m outlier must not corrupt the matching of the real estimates.

    The three close estimates have a unique minimum-cost gated assignment with
    squared position errors 9, 1 and 9, so the per-step RMSE is sqrt(19/3).
    Scaling the bonus by the 1e18 outlier used to flatten all valid costs and
    score the diagonal instead (RMSE ~6.8).
    """
    targets = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    truth = targets[None, :, :]
    velocity = np.zeros_like(truth)
    estimates = np.array([[9.0, 0.0], [3.0, 0.0], [17.0, 0.0], [1e18, 0.0]])
    history = [
        StepResult(
            0.0,
            tuple(
                snapshot(i + 1, estimate, [0.0, 0.0])
                for i, estimate in enumerate(estimates)
            ),
            (),
            4,
        )
    ]

    metrics = compute_metrics(
        history,
        truth,
        velocity,
        [scoring_track(i + 1, [0]) for i in range(4)],
        match_radius=50.0,
    )

    assert metrics.n_matched_samples == 3
    assert metrics.per_step_rmse[0] == pytest.approx(np.sqrt(19.0 / 3.0))
    assert metrics.rmse_position == pytest.approx(np.sqrt(19.0 / 3.0))


def test_purity_is_weighted_by_track_length():
    truth = np.zeros((1, 1, 2))
    velocity = np.zeros((1, 1, 2))
    history = [
        StepResult(0.0, (snapshot(1, [0.0, 0.0], [0.0, 0.0]),), (), 1)
    ]
    tracks = [
        scoring_track(1, [0, 0, 0]),  # purity 1.0, weight 3
        scoring_track(2, [0, -1]),    # purity 0.5, weight 2
    ]

    metrics = compute_metrics(history, truth, velocity, tracks)

    assert metrics.mean_purity == pytest.approx((3 * 1.0 + 2 * 0.5) / 5)
    assert metrics.n_track_ids == 2
    assert metrics.n_false_tracks == 0  # 0.5 is not below the false threshold


def test_false_track_ratio_counts_low_purity_tracks():
    truth = np.zeros((1, 1, 2))
    velocity = np.zeros((1, 1, 2))
    history = [StepResult(0.0, (), (), 1)]
    tracks = [
        scoring_track(1, [0, 0]),
        scoring_track(2, [0, -1, -1, -1]),  # purity 0.25 -> false
    ]

    metrics = compute_metrics(history, truth, velocity, tracks)

    assert metrics.false_track_ratio == pytest.approx(0.5)
    assert metrics.n_false_tracks == 1


def test_metrics_validate_inputs():
    truth = np.zeros((2, 1, 2))
    velocity = np.zeros((2, 1, 2))

    with pytest.raises(ValueError):
        compute_metrics([], truth, velocity, [])

    with pytest.raises(ValueError):
        compute_metrics([StepResult(0.0, (), (), 0)], truth, velocity[:1], [])

    with pytest.raises(ValueError):
        compute_metrics(
            [StepResult(0.0, (), (), 0)], truth[:1], velocity[:1], [], match_radius=0.0
        )


def test_as_dict_is_json_serialisable():
    metrics = TrackingMetrics(
        rmse_position=3.5,
        rmse_velocity=1.2,
        mean_purity=0.97,
        mean_confirmed_tracks=4.0,
        mean_targets=4.0,
        false_track_ratio=0.0,
        n_track_ids=4,
        n_false_tracks=0,
        n_matched_samples=100,
        per_step_rmse=[3.0, float("nan")],
        per_step_tracks=[4, 4],
    )

    payload = metrics.as_dict(include_series=True)
    encoded = json.dumps(payload)

    assert payload["per_step_rmse_m"] == [3.0, None]
    assert "3.5" in encoded
    assert "Position RMSE" in metrics.summary()
