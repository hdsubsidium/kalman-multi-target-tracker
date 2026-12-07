import numpy as np
import pytest

from kalman_mtt.filter import KalmanFilter
from kalman_mtt.track import Track, TrackManager, TrackState


def make_track(initial_source: int | None = 0) -> Track:
    kf = KalmanFilter.from_position(
        np.zeros(2), np.eye(2), velocity_var=100.0, process_var=0.1
    )
    return Track(
        track_id=1,
        kalman=kf,
        birth_time=0.0,
        meas_cov=np.eye(2),
        confirm_hits=3,
        confirm_window=5,
        max_misses=2,
        initial_source=initial_source,
    )


def test_birth_measurement_counts_as_first_hit():
    track = make_track()
    assert track.hits == 1
    assert track.age == 1
    assert track.state is TrackState.TENTATIVE


def test_m_of_n_confirmation():
    track = make_track()
    track.update(np.array([1.0, 0.0]), 0, 1.0)
    track.evaluate()
    assert track.state is TrackState.TENTATIVE  # 2 hits < M = 3

    track.update(np.array([2.0, 0.0]), 0, 2.0)
    track.evaluate()
    assert track.state is TrackState.CONFIRMED
    assert track.was_confirmed


def test_tentative_track_is_deleted_after_n_scans_without_evidence():
    track = make_track()
    for _ in range(3):
        track.miss()
        track.evaluate()
        assert track.state is TrackState.TENTATIVE

    track.miss()  # window now holds [hit, miss, miss, miss, miss]
    track.evaluate()
    assert track.state is TrackState.DELETED


def test_confirmed_track_coasts_then_is_deleted():
    track = make_track()
    track.update(np.array([1.0, 0.0]), 0, 1.0)
    track.update(np.array([2.0, 0.0]), 0, 2.0)
    track.evaluate()
    assert track.state is TrackState.CONFIRMED

    track.miss()
    track.evaluate()
    track.miss()
    assert track.state is TrackState.CONFIRMED  # still within max_misses

    track.evaluate()
    assert track.state is TrackState.DELETED  # coast == max_misses


def test_purity_and_dominant_source():
    track = make_track(initial_source=None)
    for source in (0, 0, 1, -1):
        track.update(np.zeros(2), source, 0.0)

    assert track.purity == pytest.approx(2 / 4)
    assert track.dominant_source == 0


def test_pure_clutter_track_has_zero_purity():
    track = make_track(initial_source=None)
    track.update(np.zeros(2), -1, 0.0)
    track.update(np.zeros(2), -1, 0.0)

    assert track.purity == 0.0
    assert track.dominant_source == -1


def test_manager_confirms_moving_target_and_reports_positions():
    manager = TrackManager(
        meas_cov=np.eye(2),
        process_var=0.1,
        confirm_hits=3,
        confirm_window=5,
        max_misses=2,
    )
    confirmed_counts = []
    for step in range(5):
        result = manager.step(
            measurements=np.array([[10.0 * step, 0.0]]),
            sources=np.array([0]),
            time=float(step),
            dt=1.0,
        )
        confirmed_counts.append(len(result.confirmed))

    assert confirmed_counts[:2] == [0, 0]
    assert confirmed_counts[2] == 1
    position = result.confirmed[0].position
    assert position[0] == pytest.approx(40.0, abs=1.0)


def test_manager_retires_tentative_track_without_measurements():
    manager = TrackManager(
        meas_cov=np.eye(2),
        process_var=0.1,
        confirm_hits=3,
        confirm_window=3,
        max_misses=2,
    )
    manager.step(np.array([[0.0, 0.0]]), np.array([0]), 0.0, 1.0)

    for step in range(1, 3):
        manager.step(np.zeros((0, 2)), np.zeros(0, dtype=int), float(step), 1.0)

    assert manager.tracks == []
    assert len(manager.retired) == 1
    assert manager.retired[0].state is TrackState.DELETED


def test_manager_deletes_confirmed_track_after_coasting():
    manager = TrackManager(
        meas_cov=np.eye(2),
        process_var=0.1,
        confirm_hits=2,
        confirm_window=3,
        max_misses=2,
    )
    manager.step(np.array([[0.0, 0.0]]), np.array([0]), 0.0, 1.0)
    manager.step(np.array([[1.0, 0.0]]), np.array([0]), 1.0, 1.0)
    assert len(manager.confirmed_tracks) == 1

    manager.step(np.zeros((0, 2)), np.zeros(0, dtype=int), 2.0, 1.0)
    assert len(manager.confirmed_tracks) == 1

    manager.step(np.zeros((0, 2)), np.zeros(0, dtype=int), 3.0, 1.0)
    assert manager.confirmed_tracks == []


def test_manager_does_not_track_clutter_without_targets():
    manager = TrackManager(
        meas_cov=np.eye(2) * 1e-4,
        process_var=0.0,
        init_velocity_var=0.0,
        max_tracks=100,
    )
    rng = np.random.default_rng(0)
    for step in range(6):
        clutter = rng.uniform(0, 2000, size=(20, 2))
        manager.step(clutter, np.full(20, -1), float(step), 1.0)

    assert manager.confirmed_tracks == []


def test_expiring_track_frees_capacity_for_a_new_detection():
    """A track deleted in this scan must not block a birth in the same scan."""
    manager = TrackManager(
        meas_cov=np.eye(2) * 1e-4,
        process_var=0.1,
        confirm_hits=2,
        confirm_window=2,
        max_misses=1,
        init_velocity_var=0.0,
        max_tracks=1,
    )
    manager.step(np.array([[0.0, 0.0]]), np.array([0]), 0.0, 1.0)
    manager.step(np.array([[0.1, 0.0]]), np.array([0]), 1.0, 1.0)
    assert len(manager.confirmed_tracks) == 1

    # The only track coasts on this scan and expires; the lone measurement is
    # far outside its gate and should seed a replacement track.
    manager.step(np.array([[500.0, 500.0]]), np.array([1]), 2.0, 1.0)

    assert len(manager.retired) == 1
    assert len(manager.tracks) == 1
    assert manager.tracks[0].birth_time == pytest.approx(2.0)
    assert manager.tracks[0].id != manager.retired[0].id


def test_max_tracks_cap_is_respected():
    manager = TrackManager(
        meas_cov=np.eye(2),
        max_tracks=2,
        init_velocity_var=0.0,
    )
    clutter = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]])

    manager.step(clutter, np.full(4, -1), 0.0, 1.0)

    assert len(manager.tracks) == 2


def test_invalid_lifecycle_parameters_raise():
    with pytest.raises(ValueError):
        TrackManager(meas_cov=np.eye(2), confirm_hits=5, confirm_window=3)
    with pytest.raises(ValueError):
        TrackManager(meas_cov=np.eye(2), max_misses=0)
    with pytest.raises(ValueError):
        TrackManager(meas_cov=np.eye(3))
    with pytest.raises(ValueError):
        TrackManager(meas_cov=np.eye(2), process_var=-0.5)
    with pytest.raises(ValueError):
        TrackManager(meas_cov=np.eye(2), init_velocity_var=-10.0)
    manager = TrackManager(meas_cov=np.eye(2))
    with pytest.raises(ValueError):
        manager.step(np.zeros((0, 2)), np.zeros(0, dtype=int), 0.0, 0.0)
