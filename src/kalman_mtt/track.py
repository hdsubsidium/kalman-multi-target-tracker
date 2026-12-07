"""Track lifecycle: initiation, M-of-N confirmation, coasting and deletion.

A track is born from any measurement left unassigned by the global nearest
neighbour step.  New tracks are *tentative*: they are not reported and cannot
be matched into until they collect enough evidence.  Confirmation uses an
M-of-N sliding window: at least ``M`` hits in the last ``N`` scans.  A
confirmed track coasts through missed detections and is deleted after
``max_misses`` consecutive misses.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .association import associate
from .filter import KalmanFilter


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DELETED = "deleted"


class Track:
    """One target hypothesis with its own Kalman filter and hit history."""

    def __init__(
        self,
        track_id: int,
        kalman: KalmanFilter,
        birth_time: float,
        meas_cov: np.ndarray,
        confirm_hits: int = 3,
        confirm_window: int = 5,
        max_misses: int = 3,
        initial_source: int | None = None,
    ) -> None:
        if confirm_hits <= 0 or confirm_window <= 0 or confirm_hits > confirm_window:
            raise ValueError("need 1 <= confirm_hits <= confirm_window")
        if max_misses <= 0:
            raise ValueError("max_misses must be positive")

        self.id = int(track_id)
        self.kf = kalman
        self.birth_time = float(birth_time)
        self.meas_cov = np.asarray(meas_cov, dtype=float)
        self.confirm_hits = int(confirm_hits)
        self.confirm_window = int(confirm_window)
        self.max_misses = int(max_misses)

        self.state = TrackState.TENTATIVE
        self.hit_history: deque[bool] = deque(maxlen=self.confirm_window)
        self.assigned_sources: list[int] = []
        self.hits = 0
        self.misses = 0
        self.coast = 0
        self.was_confirmed = False
        self.last_update_time = float(birth_time)

        # A track born from a measurement already has one hit of evidence.
        if initial_source is not None:
            self.hit_history.append(True)
            self.assigned_sources.append(int(initial_source))
            self.hits = 1

    # ------------------------------------------------------------------ state
    def predict(self, dt: float) -> None:
        if self.state is TrackState.DELETED:
            return
        self.kf.predict(dt)

    def update(self, measurement: np.ndarray, source: int, time: float) -> float:
        """Fuse a measurement, record the hit, and return its Mahalanobis d^2."""
        d2 = self.kf.update(measurement, self.meas_cov)
        self.hit_history.append(True)
        self.assigned_sources.append(int(source))
        self.hits += 1
        self.coast = 0
        self.last_update_time = float(time)
        return d2

    def miss(self) -> None:
        self.hit_history.append(False)
        self.misses += 1
        self.coast += 1

    def evaluate(self) -> TrackState:
        """Apply confirmation/deletion rules and return the new state."""
        if self.state is TrackState.DELETED:
            return self.state

        if self.state is TrackState.TENTATIVE:
            hits_in_window = sum(self.hit_history)
            if hits_in_window >= self.confirm_hits:
                self.state = TrackState.CONFIRMED
                self.was_confirmed = True
            elif (
                len(self.hit_history) >= self.confirm_window
                and hits_in_window < self.confirm_hits
            ):
                self.state = TrackState.DELETED
        elif self.state is TrackState.CONFIRMED and self.coast >= self.max_misses:
            self.state = TrackState.DELETED

        return self.state

    # -------------------------------------------------------------- read-only
    @property
    def position(self) -> np.ndarray:
        return self.kf.position

    def mahalanobis_sq(self, measurement: np.ndarray, meas_cov: np.ndarray) -> float:
        """Delegate to the filter so tracks can be used directly for gating."""
        return self.kf.mahalanobis_sq(measurement, meas_cov)

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.velocity

    @property
    def age(self) -> int:
        return self.hits + self.misses

    @property
    def purity(self) -> float:
        """Fraction of this track's measurements from its dominant target.

        Clutter associations stay in the denominator but never in the
        numerator, so a track that follows false alarms scores near zero.
        """
        if not self.assigned_sources:
            return 0.0
        counts = Counter(s for s in self.assigned_sources if s >= 0)
        if not counts:
            return 0.0
        return max(counts.values()) / len(self.assigned_sources)

    @property
    def dominant_source(self) -> int:
        counts = Counter(s for s in self.assigned_sources if s >= 0)
        return counts.most_common(1)[0][0] if counts else -1


@dataclass(frozen=True)
class TrackSnapshot:
    track_id: int
    position: np.ndarray
    velocity: np.ndarray
    age: int


@dataclass(frozen=True)
class StepResult:
    time: float
    confirmed: tuple[TrackSnapshot, ...]
    assignments: tuple[tuple[int, int], ...]
    n_measurements: int


class TrackManager:
    """Predict, associate, update and prune a bank of tracks."""

    def __init__(
        self,
        meas_cov: np.ndarray,
        process_var: float = 0.1,
        gate_prob: float = 0.99,
        confirm_hits: int = 4,
        confirm_window: int = 6,
        max_misses: int = 4,
        init_velocity_var: float = 144.0,
        max_tracks: int = 250,
    ) -> None:
        meas_cov = np.asarray(meas_cov, dtype=float)
        if meas_cov.shape != (2, 2):
            raise ValueError("meas_cov must be 2x2")
        if not 1 <= confirm_hits <= confirm_window:
            raise ValueError("need 1 <= confirm_hits <= confirm_window")
        if max_misses <= 0:
            raise ValueError("max_misses must be positive")
        if not 0.0 < gate_prob < 1.0:
            raise ValueError("gate_prob must be in (0, 1)")
        if max_tracks <= 0:
            raise ValueError("max_tracks must be positive")
        if process_var < 0:
            raise ValueError("process_var must be non-negative")
        if init_velocity_var < 0:
            raise ValueError("init_velocity_var must be non-negative")

        self.meas_cov = meas_cov
        self.process_var = float(process_var)
        self.gate_prob = float(gate_prob)
        self.confirm_hits = int(confirm_hits)
        self.confirm_window = int(confirm_window)
        self.max_misses = int(max_misses)
        self.init_velocity_var = float(init_velocity_var)
        self.max_tracks = int(max_tracks)

        self.tracks: list[Track] = []
        self.retired: list[Track] = []
        self._next_id = 1

    # ------------------------------------------------------------------- API
    def step(
        self,
        measurements: np.ndarray,
        sources: np.ndarray,
        time: float,
        dt: float,
    ) -> StepResult:
        """Process one scan and return the confirmed tracks after the update."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        measurements = np.asarray(measurements, dtype=float).reshape(-1, 2)
        sources = np.asarray(sources, dtype=int).reshape(-1)
        if len(sources) != len(measurements):
            raise ValueError("sources must have one entry per measurement")

        active = [t for t in self.tracks if t.state is not TrackState.DELETED]
        for track in active:
            track.predict(dt)

        # Two-stage GNN: confirmed tracks choose first, tentative tracks then
        # compete for the measurements that are still unclaimed.  This stops a
        # wide-gated new track from stealing a detection from an established one.
        confirmed = [t for t in active if t.state is TrackState.CONFIRMED]
        tentative = [t for t in active if t.state is TrackState.TENTATIVE]

        assignments: list[tuple[int, int]] = []
        claimed: set[int] = set()

        confirmed_result = associate(confirmed, measurements, self.meas_cov, self.gate_prob)
        for row, col in confirmed_result.matches:
            track = confirmed[row]
            track.update(measurements[col], int(sources[col]), time)
            assignments.append((track.id, int(col)))
            claimed.add(int(col))
        for row in confirmed_result.unassigned_tracks:
            confirmed[row].miss()

        remaining = [i for i in range(len(measurements)) if i not in claimed]
        remaining_measurements = measurements[remaining] if remaining else np.zeros((0, 2))
        tentative_result = associate(tentative, remaining_measurements, self.meas_cov, self.gate_prob)
        for row, local_col in tentative_result.matches:
            col = remaining[local_col]
            track = tentative[row]
            track.update(measurements[col], int(sources[col]), time)
            assignments.append((track.id, int(col)))
            claimed.add(int(col))
        for row in tentative_result.unassigned_tracks:
            tentative[row].miss()

        # Retire expired tracks *before* admitting new detections.  A track that
        # is deleted in this scan must free its slot, otherwise a full bank
        # silently discards the measurements that should replace it.
        for track in self.tracks:
            track.evaluate()
        self._prune()

        # Unclaimed measurements spawn tentative tracks, subject to a cap.
        n_before_birth = len(self.tracks)
        for col in range(len(measurements)):
            if col in claimed:
                continue
            if len(self.tracks) >= self.max_tracks:
                break
            self._initiate(measurements[col], time, int(sources[col]))

        # Newly born tracks are still evaluated (a confirm_hits of 1 confirms
        # immediately), but they cannot expire on their birth scan.
        for track in self.tracks[n_before_birth:]:
            track.evaluate()

        confirmed_snapshots = tuple(
            TrackSnapshot(t.id, t.position, t.velocity, t.age)
            for t in self.tracks
            if t.state is TrackState.CONFIRMED
        )
        return StepResult(
            time=float(time),
            confirmed=confirmed_snapshots,
            assignments=tuple(assignments),
            n_measurements=len(measurements),
        )

    @property
    def all_tracks(self) -> list[Track]:
        """Every track ever created, live or retired (for scoring)."""
        return self.tracks + self.retired

    @property
    def confirmed_tracks(self) -> list[Track]:
        return [t for t in self.tracks if t.state is TrackState.CONFIRMED]

    # ------------------------------------------------------------- internals
    def _initiate(self, measurement: np.ndarray, time: float, source: int = -1) -> Track:
        kalman = KalmanFilter.from_position(
            measurement,
            self.meas_cov,
            velocity_var=self.init_velocity_var,
            process_var=self.process_var,
        )
        track = Track(
            track_id=self._next_id,
            kalman=kalman,
            birth_time=time,
            meas_cov=self.meas_cov,
            confirm_hits=self.confirm_hits,
            confirm_window=self.confirm_window,
            max_misses=self.max_misses,
            initial_source=source,
        )
        self._next_id += 1
        self.tracks.append(track)
        return track

    def _prune(self) -> None:
        kept: list[Track] = []
        for track in self.tracks:
            if track.state is TrackState.DELETED:
                self.retired.append(track)
            else:
                kept.append(track)
        self.tracks = kept
