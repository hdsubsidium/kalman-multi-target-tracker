"""Convenience pipeline: simulate a scenario, track it, and score the result."""

from __future__ import annotations

from dataclasses import dataclass

from .metrics import TrackingMetrics, compute_metrics
from .simulation import ScenarioConfig, Simulation, simulate
from .track import StepResult, TrackManager


@dataclass
class RunResult:
    simulation: Simulation
    history: list[StepResult]
    manager: TrackManager
    metrics: TrackingMetrics


def run_tracking(simulation: Simulation, manager: TrackManager) -> list[StepResult]:
    """Feed every scan of a simulation through the manager."""
    history: list[StepResult] = []
    for scan in simulation.scans:
        history.append(
            manager.step(
                measurements=scan.measurements,
                sources=scan.sources,
                time=scan.time,
                dt=simulation.dt,
            )
        )
    return history


def run_scenario(
    config: ScenarioConfig,
    process_var: float = 0.1,
    gate_prob: float = 0.99,
    confirm_hits: int = 4,
    confirm_window: int = 6,
    max_misses: int = 4,
    init_velocity_var: float = 144.0,
    match_radius: float = 50.0,
) -> RunResult:
    """Simulate, track and evaluate one scenario end to end."""
    simulation = simulate(config)
    manager = TrackManager(
        meas_cov=simulation.meas_cov,
        process_var=process_var,
        gate_prob=gate_prob,
        confirm_hits=confirm_hits,
        confirm_window=confirm_window,
        max_misses=max_misses,
        init_velocity_var=init_velocity_var,
    )
    history = run_tracking(simulation, manager)
    metrics = compute_metrics(
        history,
        simulation.truth,
        simulation.velocities,
        manager.all_tracks,
        match_radius=match_radius,
    )
    return RunResult(simulation, history, manager, metrics)
