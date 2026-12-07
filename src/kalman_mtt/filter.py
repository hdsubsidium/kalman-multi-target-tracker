"""Linear Kalman filter for a constant-velocity target in two dimensions.

State vector (column convention)::

    x = [p_x, p_y, v_x, v_y]^T

The motion model is the discretised constant-velocity (CV) model driven by
continuous white-noise acceleration.  With sampling interval ``dt`` and
acceleration power spectral density ``q`` (units m^2/s^3)::

    F = [[1, 0, dt, 0],
         [0, 1, 0, dt],
         [0, 0, 1,  0],
         [0, 0, 0,  1]]

    Q = q * [[dt^3/3, 0,      dt^2/2, 0     ],
             [0,      dt^3/3, 0,      dt^2/2],
             [dt^2/2, 0,      dt,     0     ],
             [0,      dt^2/2, 0,      dt    ]]

``Q`` is positive definite for the 2-D model (the per-axis 2x2 block has
determinant ``q^2 dt^4 / 12 > 0``).  The measurement model observes Cartesian
position directly::

    H = [[1, 0, 0, 0],
         [0, 1, 0, 0]]
"""

from __future__ import annotations

import numpy as np

STATE_DIM = 4
MEAS_DIM = 2

#: Measurement matrix for Cartesian position observations.
H = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
)


def constant_velocity_matrices(dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the CV transition matrix ``F`` and process-noise covariance ``Q``.

    Parameters
    ----------
    dt:
        Sampling interval in seconds, must be positive.
    q:
        Acceleration noise spectral density in m^2/s^3.  Larger values make the
        filter more willing to accept manoeuvres, at the cost of a noisier
        velocity estimate.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if q < 0:
        raise ValueError("q must be non-negative")

    f = np.eye(STATE_DIM)
    f[0, 2] = dt
    f[1, 3] = dt

    q_mat = np.zeros((STATE_DIM, STATE_DIM))
    q_mat[0, 0] = q_mat[1, 1] = q * dt**3 / 3.0
    q_mat[2, 2] = q_mat[3, 3] = q * dt
    q_mat[0, 2] = q_mat[2, 0] = q * dt**2 / 2.0
    q_mat[1, 3] = q_mat[3, 1] = q * dt**2 / 2.0
    return f, q_mat


class KalmanFilter:
    """Single-target linear Kalman filter with a CV motion model.

    The covariance update uses the Joseph form, which keeps ``P`` symmetric and
    positive semi-definite even after many updates in floating point.
    """

    def __init__(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        process_var: float = 0.5,
    ) -> None:
        state = np.asarray(state, dtype=float).reshape(STATE_DIM)
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != (STATE_DIM, STATE_DIM):
            raise ValueError("covariance must be 4x4")
        if process_var < 0:
            raise ValueError("process_var must be non-negative")
        self.x = state.copy()
        self.P = 0.5 * (covariance + covariance.T)
        self.process_var = float(process_var)

    @classmethod
    def from_position(
        cls,
        position: np.ndarray,
        position_cov: np.ndarray,
        velocity_var: float = 625.0,
        process_var: float = 0.5,
    ) -> "KalmanFilter":
        """Initialise a track from a single position measurement.

        Velocity is unknown, so it starts at zero with a deliberately large
        variance.  The first few updates shrink it as innovation arrives.
        """
        position = np.asarray(position, dtype=float).reshape(MEAS_DIM)
        position_cov = np.asarray(position_cov, dtype=float)
        if position_cov.shape != (MEAS_DIM, MEAS_DIM):
            raise ValueError("position_cov must be 2x2")
        if velocity_var < 0:
            raise ValueError("velocity_var must be non-negative")

        state = np.array([position[0], position[1], 0.0, 0.0])
        covariance = np.zeros((STATE_DIM, STATE_DIM))
        covariance[:2, :2] = position_cov
        covariance[2, 2] = covariance[3, 3] = float(velocity_var)
        return cls(state, covariance, process_var=process_var)

    @property
    def position(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:].copy()

    def predict(self, dt: float) -> None:
        """Advance the state and covariance by one sampling interval."""
        f, q_mat = constant_velocity_matrices(dt, self.process_var)
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q_mat
        self.P = 0.5 * (self.P + self.P.T)

    def innovation(
        self,
        measurement: np.ndarray,
        meas_cov: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(innovation, innovation_covariance, mahalanobis_sq)``.

        The squared Mahalanobis distance ``d^2 = nu^T S^-1 nu`` is the quantity
        used for ellipsoidal gating in :mod:`kalman_mtt.association`.
        """
        z = np.asarray(measurement, dtype=float).reshape(MEAS_DIM)
        r = np.asarray(meas_cov, dtype=float)
        if r.shape != (MEAS_DIM, MEAS_DIM):
            raise ValueError("meas_cov must be 2x2")
        nu = z - H @ self.x
        s = H @ self.P @ H.T + r
        s = 0.5 * (s + s.T)
        d2 = float(nu @ np.linalg.solve(s, nu))
        return nu, s, d2

    def update(self, measurement: np.ndarray, meas_cov: np.ndarray) -> float:
        """Fuse one position measurement; return its squared Mahalanobis distance."""
        z = np.asarray(measurement, dtype=float).reshape(MEAS_DIM)
        r = np.asarray(meas_cov, dtype=float)
        if r.shape != (MEAS_DIM, MEAS_DIM):
            raise ValueError("meas_cov must be 2x2")
        nu, s, d2 = self.innovation(z, r)

        # K = P H^T S^-1, computed as the transpose of S^-1 (H P) for stability.
        gain = np.linalg.solve(s, H @ self.P).T

        self.x = self.x + gain @ nu
        identity = np.eye(STATE_DIM)
        ikh = identity - gain @ H
        self.P = ikh @ self.P @ ikh.T + gain @ r @ gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return d2

    def mahalanobis_sq(self, measurement: np.ndarray, meas_cov: np.ndarray) -> float:
        """Squared Mahalanobis distance without changing the filter state."""
        _, _, d2 = self.innovation(measurement, meas_cov)
        return d2

    def copy(self) -> "KalmanFilter":
        return KalmanFilter(self.x, self.P, self.process_var)
