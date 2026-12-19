"""Unit tests for the Kalman filter building blocks: F, B, Q, predict, update."""

from __future__ import annotations

import numpy as np
import pytest

from aerotrace.estimation.kalman_2d import (
    H,
    measurement_noise,
    predict,
    process_noise,
    transition_matrices,
    update,
)

DT = 0.01


def _is_psd(M: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all(np.linalg.eigvalsh(M) >= -tol))


# ---------------------------------------------------------------------------
# Model matrices
# ---------------------------------------------------------------------------

def test_transition_matrices_values() -> None:
    F, B = transition_matrices(0.5)
    np.testing.assert_array_equal(
        F, [[1, 0, 0.5, 0], [0, 1, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1]]
    )
    np.testing.assert_array_equal(B, [[0.125, 0], [0, 0.125], [0.5, 0], [0, 0.5]])


@pytest.mark.parametrize("dt", [0.0, -0.01, np.nan, np.inf])
def test_transition_rejects_bad_dt(dt: float) -> None:
    with pytest.raises(ValueError):
        transition_matrices(dt)


def test_process_noise_closed_form() -> None:
    """Q = sigma^2 B B^T, i.e. per axis sigma^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]."""
    sigma, dt = 0.3, 0.1
    Q = process_noise(dt, sigma)
    s2 = sigma**2
    for p, v in ((0, 2), (1, 3)):
        assert Q[p, p] == pytest.approx(s2 * dt**4 / 4, rel=1e-12)
        assert Q[p, v] == pytest.approx(s2 * dt**3 / 2, rel=1e-12)
        assert Q[v, v] == pytest.approx(s2 * dt**2, rel=1e-12)
    # x and y axes are independent.
    assert Q[0, 1] == Q[0, 3] == Q[2, 3] == Q[1, 2] == 0.0
    np.testing.assert_array_equal(Q, Q.T)
    assert _is_psd(Q)


def test_measurement_noise() -> None:
    np.testing.assert_array_equal(measurement_noise(2.0), [[4.0, 0.0], [0.0, 4.0]])
    with pytest.raises(ValueError):
        measurement_noise(0.0)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _propagate(x0: np.ndarray, u: np.ndarray, steps: int, dt: float = DT) -> np.ndarray:
    x, P = x0.copy(), np.zeros((4, 4))
    Q = np.zeros((4, 4))
    for _ in range(steps):
        x, P = predict(x, P, u, dt, Q)
    return x


def test_predict_stationary_stays_put() -> None:
    x0 = np.array([3.0, -4.0, 0.0, 0.0])
    np.testing.assert_array_equal(_propagate(x0, np.zeros(2), 1000), x0)


def test_predict_constant_velocity_is_exact() -> None:
    x0 = np.array([1.0, 2.0, 3.0, -1.5])
    t = 1000 * DT
    expected = [1.0 + 3.0 * t, 2.0 - 1.5 * t, 3.0, -1.5]
    np.testing.assert_allclose(_propagate(x0, np.zeros(2), 1000), expected, atol=1e-10)


def test_predict_constant_acceleration_is_exact() -> None:
    """For constant acceleration the zero-order-hold model is exact, not approximate."""
    p0, v0, a = np.array([0.0, 5.0]), np.array([1.0, 0.0]), np.array([0.2, -0.1])
    steps = 1000
    t = steps * DT
    x = _propagate(np.r_[p0, v0], a, steps)
    np.testing.assert_allclose(x[:2], p0 + v0 * t + 0.5 * a * t**2, atol=1e-9)
    np.testing.assert_allclose(x[2:], v0 + a * t, atol=1e-11)


def test_predict_covariance_matches_formula_and_stays_valid() -> None:
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + 0.1 * np.eye(4)
    Q = process_noise(DT, 0.05)
    F, _ = transition_matrices(DT)
    _, P_pred = predict(np.zeros(4), P, np.zeros(2), DT, Q)
    np.testing.assert_allclose(P_pred, F @ P @ F.T + Q, atol=1e-14)
    np.testing.assert_array_equal(P_pred, P_pred.T)
    assert _is_psd(P_pred)


def test_covariance_grows_without_updates() -> None:
    """With no corrections, position variance must increase every step."""
    P = np.diag([4.0, 4.0, 0.25, 0.25])
    Q = process_noise(DT, 0.05)
    x = np.zeros(4)
    prev = P[0, 0]
    for _ in range(500):
        x, P = predict(x, P, np.zeros(2), DT, Q)
        assert P[0, 0] > prev and P[1, 1] > 0
        prev = P[0, 0]
    assert _is_psd(P)


def test_zero_noise_zero_covariance_stays_zero() -> None:
    _, P = predict(np.zeros(4), np.zeros((4, 4)), np.zeros(2), DT, np.zeros((4, 4)))
    np.testing.assert_array_equal(P, 0.0)


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------

def test_update_hand_computed_case() -> None:
    """Uncorrelated P, equal prediction and measurement variance -> gain 1/2.

    Position variance 4 m^2, measurement variance 4 m^2:
        S = 4 + 4 = 8,  K_pos = 4 / 8 = 0.5
        x_pos -> x_pos + 0.5 * (z - x_pos)     (halfway to the measurement)
        P_pos -> (1 - 0.5) * 4 = 2 m^2
    Velocity is uncorrelated with position here, so it is untouched.
    """
    x = np.array([10.0, 20.0, 1.0, -1.0])
    P = np.diag([4.0, 4.0, 0.25, 0.25])
    z = np.array([12.0, 16.0])
    res = update(x, P, z, measurement_noise(2.0))
    np.testing.assert_allclose(res.innovation, [2.0, -4.0])
    np.testing.assert_allclose(res.S, np.diag([8.0, 8.0]))
    np.testing.assert_allclose(res.x, [11.0, 18.0, 1.0, -1.0])
    np.testing.assert_allclose(np.diag(res.P), [2.0, 2.0, 0.25, 0.25])
    np.testing.assert_allclose(res.K, [[0.5, 0], [0, 0.5], [0, 0], [0, 0]])


def test_update_corrects_velocity_through_correlation() -> None:
    """Position-velocity correlation (built up by prediction) lets a position
    fix also correct velocity. Compare against the textbook formula computed
    with an explicit inverse."""
    P = np.diag([4.0, 4.0, 0.25, 0.25])
    F, _ = transition_matrices(1.0)
    P = F @ P @ F.T  # now position and velocity are correlated
    x = np.array([0.0, 0.0, 1.0, 1.0])
    z = np.array([3.0, -2.0])
    R = measurement_noise(1.5)
    res = update(x, P, z, R)

    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    np.testing.assert_allclose(res.K, K, atol=1e-12)
    np.testing.assert_allclose(res.x, x + K @ (z - H @ x), atol=1e-12)
    assert res.x[2] != x[2] and res.x[3] != x[3]  # velocity was corrected


def test_joseph_form_matches_simple_form_when_well_conditioned() -> None:
    rng = np.random.default_rng(1)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    R = measurement_noise(1.0)
    res = update(np.zeros(4), P, np.array([1.0, -1.0]), R)
    simple = (np.eye(4) - res.K @ H) @ P
    np.testing.assert_allclose(res.P, simple, atol=1e-12)


def test_update_never_increases_uncertainty() -> None:
    """P_pred - P_post must be positive semi-definite."""
    rng = np.random.default_rng(2)
    for _ in range(50):
        A = rng.normal(size=(4, 4))
        P = A @ A.T + 0.01 * np.eye(4)
        res = update(np.zeros(4), P, rng.normal(size=2), measurement_noise(rng.uniform(0.1, 5)))
        assert _is_psd(P - res.P, tol=1e-10)
        assert _is_psd(res.P)
        np.testing.assert_array_equal(res.P, res.P.T)


def test_zero_innovation_leaves_state_unchanged() -> None:
    x = np.array([5.0, 6.0, 0.1, 0.2])
    res = update(x, np.eye(4), x[:2].copy(), measurement_noise(1.0))
    np.testing.assert_array_equal(res.x, x)


def test_very_precise_measurement_pins_position() -> None:
    x = np.array([0.0, 0.0, 0.0, 0.0])
    res = update(x, np.diag([100.0, 100.0, 1.0, 1.0]), np.array([7.0, -3.0]), measurement_noise(1e-4))
    np.testing.assert_allclose(res.x[:2], [7.0, -3.0], atol=1e-6)
    assert res.P[0, 0] < 1e-7


@pytest.mark.parametrize(
    "z,R",
    [
        (np.array([np.nan, 0.0]), np.eye(2)),
        (np.zeros(3), np.eye(2)),
        (np.zeros(2), np.zeros((2, 2))),
        (np.zeros(2), np.array([[1.0, 0.5], [0.0, 1.0]])),
    ],
    ids=["nan_z", "wrong_shape", "singular_R", "asymmetric_R"],
)
def test_update_rejects_invalid_input(z: np.ndarray, R: np.ndarray) -> None:
    with pytest.raises(ValueError):
        update(np.zeros(4), np.eye(4), z, R)
