"""Synthetic radar-like scenario: constant-velocity targets, misses and clutter.

The sensor observes Cartesian target position directly.  Each target is
detected independently with probability ``p_detect``; every scan additionally
contains Poisson-distributed false alarms (clutter) spread uniformly over the
surveillance region.  Measurements are returned in random order, as a real
sensor would.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TargetSpec:
    """Ground-truth initial condition of one target."""

    start: tuple[float, float]
    velocity: tuple[float, float]
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.start) != 2 or len(self.velocity) != 2:
            raise ValueError("start and velocity must be 2D")


@dataclass(frozen=True)
class Scan:
    """One sensor frame.

    ``sources[i]`` is the ground-truth target index that produced
    ``measurements[i]``, or ``-1`` for clutter.  It is used only for scoring
    and never by the tracker.
    """

    time: float
    measurements: np.ndarray
    sources: np.ndarray


@dataclass
class Simulation:
    times: np.ndarray
    truth: np.ndarray  # (n_steps, n_targets, 2) positions
    velocities: np.ndarray  # (n_steps, n_targets, 2)
    scans: list[Scan]
    region: tuple[float, float, float, float]
    dt: float
    meas_sigma: float
    scenario_name: str = "custom"
    metadata: dict = field(default_factory=dict)

    @property
    def n_targets(self) -> int:
        return int(self.truth.shape[1])

    @property
    def meas_cov(self) -> np.ndarray:
        return np.eye(2) * self.meas_sigma**2


DEFAULT_REGION = (0.0, 2000.0, 0.0, 2000.0)


def crossing_targets() -> tuple[TargetSpec, ...]:
    """Four targets, two of which cross near the middle of the scene."""
    return (
        TargetSpec((120.0, 260.0), (18.0, 6.0), "north-east"),
        TargetSpec((120.0, 760.0), (18.0, -6.0), "south-east"),
        TargetSpec((520.0, 80.0), (5.0, 18.0), "north-bound"),
        TargetSpec((1760.0, 1840.0), (-15.0, -12.0), "south-west"),
    )


def dense_targets() -> tuple[TargetSpec, ...]:
    """Six targets with a tighter crossing pattern and a slow overtake."""
    return (
        TargetSpec((100.0, 200.0), (20.0, 8.0), "t1"),
        TargetSpec((100.0, 700.0), (20.0, -8.0), "t2"),
        TargetSpec((300.0, 200.0), (20.0, 8.0), "t3"),
        TargetSpec((400.0, 1500.0), (0.0, -14.0), "t4"),
        TargetSpec((1500.0, 300.0), (-10.0, 16.0), "t5"),
        TargetSpec((1800.0, 1200.0), (-14.0, 0.0), "t6"),
    )


SCENARIOS = {
    "crossing": crossing_targets,
    "dense": dense_targets,
}


@dataclass(frozen=True)
class ScenarioConfig:
    targets: tuple[TargetSpec, ...] = field(default_factory=crossing_targets)
    duration: float = 60.0
    dt: float = 1.0
    meas_sigma: float = 10.0
    p_detect: float = 0.85
    clutter_rate: float = 20.0
    region: tuple[float, float, float, float] = DEFAULT_REGION
    seed: int = 7
    scenario_name: str = "custom"

    def __post_init__(self) -> None:
        xmin, xmax, ymin, ymax = self.region
        if not (xmax > xmin and ymax > ymin):
            raise ValueError("region must be (xmin, xmax, ymin, ymax) with xmax > xmin, ymax > ymin")
        if self.dt <= 0 or self.duration <= 0:
            raise ValueError("duration and dt must be positive")
        if self.meas_sigma < 0:
            raise ValueError("meas_sigma must be non-negative")
        if not 0.0 <= self.p_detect <= 1.0:
            raise ValueError("p_detect must be in [0, 1]")
        if self.clutter_rate < 0:
            raise ValueError("clutter_rate must be non-negative")


def truth_positions(
    targets: tuple[TargetSpec, ...],
    times: np.ndarray,
) -> np.ndarray:
    """Return ``(len(times), n_targets, 2)`` noise-free target positions."""
    if targets:
        starts = np.array([t.start for t in targets], dtype=float).reshape(-1, 2)
        velocities = np.array([t.velocity for t in targets], dtype=float).reshape(-1, 2)
    else:
        starts = np.zeros((0, 2), dtype=float)
        velocities = np.zeros((0, 2), dtype=float)
    return starts[None, :, :] + times[:, None, None] * velocities[None, :, :]


def simulate(config: ScenarioConfig) -> Simulation:
    """Run the ground-truth generator and return all sensor scans."""
    rng = np.random.default_rng(config.seed)
    n_steps = int(round(config.duration / config.dt)) + 1
    times = np.arange(n_steps, dtype=float) * config.dt

    truth = truth_positions(config.targets, times)
    if config.targets:
        velocities = np.array(
            [t.velocity for t in config.targets], dtype=float
        ).reshape(-1, 2)
    else:
        velocities = np.zeros((0, 2), dtype=float)
    velocity_history = np.broadcast_to(velocities[None, :, :], truth.shape).copy()

    xmin, xmax, ymin, ymax = config.region
    scans: list[Scan] = []

    for step, time in enumerate(times):
        detections: list[np.ndarray] = []
        sources: list[int] = []

        for target_idx in range(len(config.targets)):
            if rng.random() >= config.p_detect:
                continue
            noise = rng.normal(0.0, config.meas_sigma, size=2)
            detections.append(truth[step, target_idx] + noise)
            sources.append(target_idx)

        n_clutter = int(rng.poisson(config.clutter_rate))
        if n_clutter:
            clutter = np.column_stack(
                [
                    rng.uniform(xmin, xmax, n_clutter),
                    rng.uniform(ymin, ymax, n_clutter),
                ]
            )
            # Sensor output is unordered; shuffling prevents accidental coupling
            # between a target's detection and its index in the scan.
            detections.extend(clutter)
            sources.extend([-1] * n_clutter)

        if detections:
            measurements = np.vstack(detections)
            source_arr = np.asarray(sources, dtype=int)
            order = rng.permutation(len(measurements))
            measurements = measurements[order]
            source_arr = source_arr[order]
        else:
            measurements = np.zeros((0, 2))
            source_arr = np.zeros((0,), dtype=int)

        scans.append(Scan(time=float(time), measurements=measurements, sources=source_arr))

    return Simulation(
        times=times,
        truth=truth,
        velocities=velocity_history,
        scans=scans,
        region=config.region,
        dt=config.dt,
        meas_sigma=config.meas_sigma,
        scenario_name=config.scenario_name,
        metadata={
            "p_detect": config.p_detect,
            "clutter_rate": config.clutter_rate,
            "seed": config.seed,
        },
    )


def scenario_from_name(name: str) -> tuple[TargetSpec, ...]:
    try:
        return SCENARIOS[name]()
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}") from exc
