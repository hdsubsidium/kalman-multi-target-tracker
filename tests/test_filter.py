import numpy as np
import pytest

from kalman_mtt.filter import H, KalmanFilter, constant_velocity_matrices


def test_cv_matrices_have_expected_structure():
    dt, q = 0.5, 0.2
    f, q_mat = constant_velocity_matrices(dt, q)

    assert f.shape == (4, 4)
    assert q_mat.shape == (4, 4)
    assert f[0, 2] == dt and f[1, 3] == dt
    assert f[2, 2] == 1.0 and f[3, 3] == 1.0

    np.testing.assert_allclose(q_mat, q_mat.T)
    assert np.all(np.linalg.eigvalsh(q_mat) > 0.0)
    # In 2-D the white-noise acceleration covariance is full rank.
    assert np.linalg.matrix_rank(q_mat) == 4
    assert q_mat[0, 0] == pytest.approx(q * dt**3 / 3.0)
    assert q_mat[2, 2] == pytest.approx(q * dt)


def test_cv_matrices_reject_bad_arguments():
    with pytest.raises(ValueError):
        constant_velocity_matrices(0.0, 0.1)
    with pytest.raises(ValueError):
        constant_velocity_matrices(1.0, -0.1)


def test_predict_is_exact_for_constant_velocity_without_noise():
    kf = KalmanFilter(
        state=np.array([0.0, 0.0, 10.0, -5.0]),
        covariance=np.zeros((4, 4)),
        process_var=0.0,
    )
    kf.predict(2.0)

    np.testing.assert_allclose(kf.x, [20.0, -10.0, 10.0, -5.0])
    np.testing.assert_allclose(kf.P, np.zeros((4, 4)))


def test_update_matches_scalar_kalman_solution():
    # Diagonal P and R decouple the two axes; the position estimate is a
    # precision-weighted average and the velocity is untouched.
    kf = KalmanFilter(
        state=np.array([0.0, 0.0, 0.0, 0.0]),
        covariance=np.diag([4.0, 4.0, 1.0, 1.0]),
        process_var=0.0,
    )
    kf.update(np.array([2.0, -1.0]), np.eye(2))

    np.testing.assert_allclose(kf.x, [1.6, -0.8, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(kf.P[:2, :2], np.diag([0.8, 0.8]), atol=1e-12)
    np.testing.assert_allclose(kf.P[2:, 2:], np.eye(2), atol=1e-12)


def test_innovation_and_mahalanobis_distance():
    kf = KalmanFilter(
        state=np.zeros(4),
        covariance=np.diag([1.0, 1.0, 1.0, 1.0]),
        process_var=0.0,
    )
    nu, s, d2 = kf.innovation(np.array([3.0, 4.0]), np.eye(2))

    np.testing.assert_allclose(nu, [3.0, 4.0])
    np.testing.assert_allclose(s, 2.0 * np.eye(2))
    assert d2 == pytest.approx(25.0 / 2.0)
    # Asking for the distance must not change the filter.
    assert kf.mahalanobis_sq(np.array([3.0, 4.0]), np.eye(2)) == pytest.approx(d2)
    np.testing.assert_allclose(kf.x, np.zeros(4))


def test_covariance_stays_symmetric_after_many_updates():
    rng = np.random.default_rng(3)
    kf = KalmanFilter.from_position(
        np.array([0.0, 0.0]), np.eye(2) * 4.0, velocity_var=100.0, process_var=1.0
    )
    for _ in range(200):
        kf.predict(0.2)
        kf.update(rng.normal(0.0, 2.0, 2), np.eye(2) * 4.0)

    np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(kf.P) > 0.0)
    assert np.all(np.isfinite(kf.x))


def test_update_reduces_position_uncertainty():
    kf = KalmanFilter.from_position(
        np.array([10.0, 10.0]), np.eye(2) * 25.0, velocity_var=400.0
    )
    before = np.trace(kf.P[:2, :2])
    kf.update(np.array([10.0, 10.0]), np.eye(2) * 25.0)
    after = np.trace(kf.P[:2, :2])

    assert after < before
    np.testing.assert_allclose(kf.position, [10.0, 10.0])


def test_from_position_initialises_velocity_uncertainty():
    kf = KalmanFilter.from_position(
        np.array([5.0, 7.0]), np.eye(2) * 9.0, velocity_var=144.0, process_var=0.3
    )

    np.testing.assert_allclose(kf.position, [5.0, 7.0])
    np.testing.assert_allclose(kf.velocity, [0.0, 0.0])
    np.testing.assert_allclose(kf.P[:2, :2], np.eye(2) * 9.0)
    assert kf.P[2, 2] == 144.0 and kf.P[3, 3] == 144.0
    assert kf.process_var == 0.3


def test_measurement_matrix_shape():
    assert H.shape == (2, 4)
    np.testing.assert_allclose(H @ np.array([1.0, 2.0, 3.0, 4.0]), [1.0, 2.0])


def test_filter_validates_inputs():
    with pytest.raises(ValueError):
        KalmanFilter(np.zeros(4), np.eye(4), process_var=-0.1)
    with pytest.raises(ValueError):
        KalmanFilter.from_position(np.zeros(2), np.eye(2), velocity_var=-1.0)
    kf = KalmanFilter.from_position(np.zeros(2), np.eye(2))
    with pytest.raises(ValueError):
        kf.innovation(np.zeros(2), np.eye(3))
    with pytest.raises(ValueError):
        kf.update(np.zeros(2), np.eye(3))
