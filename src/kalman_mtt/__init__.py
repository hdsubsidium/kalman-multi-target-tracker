"""Educational 2D multi-target tracker.

A compact, readable implementation of the classical tracking chain:

* constant-velocity linear Kalman filter per track,
* Mahalanobis gating and global nearest-neighbour association (Hungarian),
* M-of-N track confirmation, coasting and deletion,
* RMSE and track-purity scoring against ground truth.
"""

from .association import AssociationResult, associate, gate_threshold
from .filter import KalmanFilter, constant_velocity_matrices
from .metrics import TrackingMetrics, compute_metrics
from .runner import RunResult, run_scenario, run_tracking
from .simulation import (
    DEFAULT_REGION,
    SCENARIOS,
    Scan,
    ScenarioConfig,
    Simulation,
    TargetSpec,
    crossing_targets,
    dense_targets,
    scenario_from_name,
    simulate,
)
from .track import StepResult, Track, TrackManager, TrackSnapshot, TrackState

__all__ = [
    "AssociationResult",
    "DEFAULT_REGION",
    "KalmanFilter",
    "RunResult",
    "SCENARIOS",
    "Scan",
    "ScenarioConfig",
    "Simulation",
    "StepResult",
    "TargetSpec",
    "Track",
    "TrackManager",
    "TrackSnapshot",
    "TrackState",
    "TrackingMetrics",
    "associate",
    "compute_metrics",
    "constant_velocity_matrices",
    "crossing_targets",
    "dense_targets",
    "gate_threshold",
    "run_scenario",
    "run_tracking",
    "scenario_from_name",
    "simulate",
]

__version__ = "0.1.0"
