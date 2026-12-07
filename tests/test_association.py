import numpy as np
import pytest

from kalman_mtt.association import (
    GATED_COST,
    associate,
    gate_threshold,
    squared_mahalanobis,
)
from kalman_mtt.filter import KalmanFilter


def track_at(x: float, position_var: float = 400.0) -> KalmanFilter:
    return KalmanFilter(
        state=np.array([x, 0.0, 0.0, 0.0]),
        covariance=np.diag([position_var, position_var, 100.0, 100.0]),
        process_var=0.0,
    )


def test_gate_threshold_matches_chi_square_quantiles():
    assert gate_threshold(0.95, 2) == pytest.approx(5.9915, abs=1e-3)
    assert gate_threshold(0.99, 2) == pytest.approx(9.2103, abs=1e-3)
    assert gate_threshold(0.999, 2) == pytest.approx(13.8155, abs=1e-3)
    assert gate_threshold(0.9) < gate_threshold(0.99)


def test_gate_threshold_rejects_invalid_probability():
    with pytest.raises(ValueError):
        gate_threshold(1.0)
    with pytest.raises(ValueError):
        gate_threshold(0.5, 0)


def test_measurement_outside_gate_is_rejected():
    track = track_at(0.0, position_var=1.0)
    # S = 2I, so d^2 = 100 / 2 = 50, far above the 0.99 gate.
    result = associate([track], np.array([[10.0, 0.0]]), np.eye(2))

    assert result.matches == ()
    assert result.unassigned_tracks == (0,)
    assert result.unassigned_measurements == (0,)
    assert result.d2[0, 0] > result.threshold
    assert result.cost[0, 0] == GATED_COST


def test_assignment_is_global_not_greedy():
    # Track B is much closer to measurement 0, but taking it would force track
    # A onto measurement 1.  The optimal sum assigns both to their neighbours.
    tracks = [track_at(0.0), track_at(10.0)]
    measurements = np.array([[9.0, 0.0], [11.0, 0.0]])

    result = associate(tracks, measurements, np.eye(2) * 100.0)

    assert sorted(result.matches) == [(0, 0), (1, 1)]
    assert result.unassigned_tracks == ()
    assert result.unassigned_measurements == ()


def test_one_track_two_measurements_takes_the_nearer():
    track = track_at(0.0, position_var=1.0)
    result = associate([track], np.array([[2.0, 0.0], [3.5, 0.0]]), np.eye(2))

    assert result.matches == ((0, 0),)
    assert result.unassigned_measurements == (1,)
    assert result.d2[0, 0] < result.d2[0, 1]


def test_gated_pairs_are_never_matched():
    tracks = [track_at(0.0, position_var=1.0), track_at(100.0, position_var=1.0)]
    result = associate(tracks, np.array([[0.0, 0.0], [100.0, 0.0]]), np.eye(2))

    assert sorted(result.matches) == [(0, 0), (1, 1)]
    assert result.cost[0, 1] == GATED_COST


def test_empty_inputs_are_handled():
    no_tracks = associate([], np.array([[1.0, 2.0]]), np.eye(2))
    assert no_tracks.matches == ()
    assert no_tracks.unassigned_measurements == (0,)

    no_measurements = associate([track_at(0.0)], np.zeros((0, 2)), np.eye(2))
    assert no_measurements.matches == ()
    assert no_measurements.unassigned_tracks == (0,)
    assert no_measurements.unassigned_measurements == ()

    neither = associate([], np.zeros((0, 2)), np.eye(2))
    assert neither.matches == ()


def test_squared_mahalanobis_shape_and_symmetry():
    tracks = [track_at(0.0), track_at(50.0)]
    measurements = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    d2 = squared_mahalanobis(tracks, measurements, np.eye(2) * 4.0)

    assert d2.shape == (2, 3)
    assert np.all(d2 >= 0.0)
    # Distances are translation invariant: shift tracks and measurements together.
    shifted = squared_mahalanobis(
        [track_at(10.0), track_at(60.0)], measurements + np.array([10.0, 0.0]), np.eye(2) * 4.0
    )
    np.testing.assert_allclose(d2, shifted, atol=1e-9)
