import numpy as np
import pytest

from kalman_mtt.simulation import (
    SCENARIOS,
    ScenarioConfig,
    TargetSpec,
    crossing_targets,
    scenario_from_name,
    simulate,
    truth_positions,
)


def small_config(**overrides) -> ScenarioConfig:
    params = {
        "duration": 10.0,
        "dt": 1.0,
        "meas_sigma": 5.0,
        "p_detect": 1.0,
        "clutter_rate": 0.0,
        "seed": 11,
        "scenario_name": "test",
    }
    params.update(overrides)
    return ScenarioConfig(targets=crossing_targets(), **params)


def test_empty_target_set_is_supported():
    """A scene with no targets is valid: empty truth, empty scans."""
    config = ScenarioConfig(
        targets=(),
        duration=3.0,
        dt=1.0,
        p_detect=1.0,
        clutter_rate=0.0,
        seed=5,
    )

    sim = simulate(config)

    assert sim.truth.shape == (4, 0, 2)
    assert sim.velocities.shape == (4, 0, 2)
    assert sim.n_targets == 0
    assert all(scan.measurements.shape == (0, 2) for scan in sim.scans)
    assert all(scan.sources.shape == (0,) for scan in sim.scans)
    np.testing.assert_allclose(truth_positions((), sim.times), sim.truth)


def test_truth_is_exactly_constant_velocity():
    sim = simulate(small_config())
    starts = np.array([t.start for t in crossing_targets()])
    velocities = np.array([t.velocity for t in crossing_targets()])

    np.testing.assert_allclose(sim.truth, starts + sim.times[:, None, None] * velocities)
    np.testing.assert_allclose(
        sim.velocities,
        np.broadcast_to(velocities, sim.truth.shape),
    )
    np.testing.assert_allclose(truth_positions(crossing_targets(), sim.times), sim.truth)


def test_simulation_is_deterministic_for_a_seed():
    first = simulate(small_config(seed=3, clutter_rate=5.0))
    second = simulate(small_config(seed=3, clutter_rate=5.0))
    third = simulate(small_config(seed=4, clutter_rate=5.0))

    for a, b in zip(first.scans, second.scans):
        np.testing.assert_allclose(a.measurements, b.measurements)
        np.testing.assert_array_equal(a.sources, b.sources)

    assert any(
        len(a.measurements) != len(c.measurements)
        or not np.allclose(a.measurements, c.measurements)
        for a, c in zip(first.scans, third.scans)
    )


def test_scan_shapes_and_source_labels():
    sim = simulate(small_config(clutter_rate=7.0, p_detect=0.8))

    for scan in sim.scans:
        assert scan.measurements.shape[1] == 2
        assert len(scan.measurements) == len(scan.sources)
        assert np.all(scan.sources >= -1)
        assert np.all(scan.sources < sim.n_targets)


def test_detections_lie_near_their_source_target():
    sigma = 5.0
    sim = simulate(small_config(meas_sigma=sigma, clutter_rate=0.0))

    for step, scan in enumerate(sim.scans):
        for measurement, source in zip(scan.measurements, scan.sources):
            assert source >= 0  # no clutter in this configuration
            error = np.linalg.norm(measurement - sim.truth[step, source])
            assert error < 6.0 * sigma


def test_clutter_rate_and_detection_rate_are_statistically_plausible():
    sim = simulate(
        ScenarioConfig(
            targets=crossing_targets(),
            duration=60.0,
            dt=1.0,
            meas_sigma=10.0,
            p_detect=0.85,
            clutter_rate=20.0,
            seed=7,
        )
    )
    n_detections = sum(int(np.sum(scan.sources >= 0)) for scan in sim.scans)
    n_clutter = sum(int(np.sum(scan.sources < 0)) for scan in sim.scans)
    n_frames = len(sim.scans)
    n_targets = sim.n_targets

    assert 15.0 < n_clutter / n_frames < 25.0
    assert 0.78 < n_detections / (n_frames * n_targets) < 0.92


def test_empty_clutter_configuration_has_exact_target_counts():
    sim = simulate(small_config(p_detect=1.0, clutter_rate=0.0))

    assert all(len(scan.measurements) == sim.n_targets for scan in sim.scans)
    assert all(np.all(scan.sources >= 0) for scan in sim.scans)


def test_invalid_configurations_raise():
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), duration=0.0)
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), dt=0.0)
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), p_detect=1.5)
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), clutter_rate=-1.0)
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), meas_sigma=-1.0)
    with pytest.raises(ValueError):
        ScenarioConfig(targets=crossing_targets(), region=(10.0, 0.0, 0.0, 10.0))
    with pytest.raises(ValueError):
        TargetSpec((0.0, 0.0, 0.0), (1.0, 1.0))


def test_scenario_registry():
    assert set(SCENARIOS) == {"crossing", "dense"}
    assert scenario_from_name("dense") == SCENARIOS["dense"]()
    with pytest.raises(ValueError):
        scenario_from_name("nope")
