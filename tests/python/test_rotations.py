"""Rotation toolkit tests.

Two kinds of checks:

* **Hand-computed cases** that pin the conventions (frames, sign of
  rotation, order of composition, body vs. world rates). A convention mix-up
  produces results that look plausible but fail these.
* **Properties** every correct rotation must satisfy, checked on many random
  rotations (fixed seed).
"""

from __future__ import annotations

import numpy as np
import pytest

from aerotrace.geometry import (
    integrate_body_rate,
    quat_angle_between,
    quat_canonical,
    quat_conjugate,
    quat_exp,
    quat_from_axis_angle,
    quat_from_euler,
    quat_from_rotmat,
    quat_identity,
    quat_log,
    quat_multiply,
    quat_normalize,
    quat_to_euler,
    quat_to_rotmat,
    rotate,
    skew,
)

EAST, NORTH, UP = np.eye(3)  # world axes
FWD, LEFT, BODY_UP = np.eye(3)  # body axes (FLU)
G = 9.81
ATOL = 1e-12


def _random_quats(n: int, seed: int = 0) -> np.ndarray:
    """Uniformly random unit quaternions (normalized 4D Gaussian)."""
    return quat_normalize(np.random.default_rng(seed).normal(size=(n, 4)))


def _random_rotvecs(n: int, seed: int = 1, max_angle: float = np.pi - 1e-3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    axes = quat_normalize(np.c_[np.zeros(n), rng.normal(size=(n, 3))])[:, 1:]
    return axes * rng.uniform(0.0, max_angle, size=(n, 1))


def _same_rotation(p: np.ndarray, q: np.ndarray, atol: float = ATOL) -> None:
    np.testing.assert_allclose(quat_canonical(p), quat_canonical(q), atol=atol)


# ---------------------------------------------------------------------------
# Hand-computed cases: these pin the conventions
# ---------------------------------------------------------------------------

def test_identity_does_nothing() -> None:
    np.testing.assert_array_equal(quat_to_rotmat(quat_identity()), np.eye(3))
    v = np.array([1.0, -2.0, 3.0])
    np.testing.assert_array_equal(rotate(quat_identity(), v), v)


def test_quarter_turn_left_sends_east_to_north() -> None:
    """+90° about up (right-hand rule) = turn left, seen from above."""
    q = quat_from_axis_angle(UP, np.pi / 2)
    np.testing.assert_allclose(rotate(q, EAST), NORTH, atol=ATOL)
    np.testing.assert_allclose(rotate(q, NORTH), -EAST, atol=ATOL)
    np.testing.assert_allclose(rotate(q, UP), UP, atol=ATOL)
    np.testing.assert_allclose(q, [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)], atol=ATOL)


def test_rotation_matrix_columns_are_body_axes_in_world() -> None:
    """Vehicle yawed to face north: forward = north, left = west, up = up."""
    R = quat_to_rotmat(quat_from_euler(0.0, 0.0, np.pi / 2))
    np.testing.assert_allclose(R[:, 0], NORTH, atol=ATOL)  # forward
    np.testing.assert_allclose(R[:, 1], -EAST, atol=ATOL)  # left
    np.testing.assert_allclose(R[:, 2], UP, atol=ATOL)  # up


def test_composition_order_matters_book_example() -> None:
    """R(p ⊗ q) = R(p) R(q): q is applied first.

    qz90 ⊗ qx90: roll 90° (left -> up), then yaw 90°. The body's left axis
    ends up pointing up. In the other order it ends up pointing west.
    """
    qx = quat_from_axis_angle(FWD, np.pi / 2)
    qz = quat_from_axis_angle(BODY_UP, np.pi / 2)
    np.testing.assert_allclose(rotate(quat_multiply(qz, qx), LEFT), UP, atol=ATOL)
    np.testing.assert_allclose(rotate(quat_multiply(qx, qz), LEFT), -EAST, atol=ATOL)


def test_positive_pitch_is_nose_down() -> None:
    """Documented convention: right-hand rule about the left (y) axis."""
    q = quat_from_euler(0.0, np.deg2rad(30.0), 0.0)
    fwd_world = rotate(q, FWD)
    assert fwd_world[2] < 0.0  # nose points below the horizon
    np.testing.assert_allclose(fwd_world, [np.cos(np.pi / 6), 0.0, -np.sin(np.pi / 6)], atol=ATOL)


def test_accelerometer_at_rest_reads_gravity_in_body_frame() -> None:
    """At rest the accelerometer measures the support force, +g world-up,
    expressed in the body frame: f_B = R^T (a_W - g_W) with a_W = 0,
    g_W = [0, 0, -g]. Nose 30° up => part of it appears on the forward axis."""
    g_world = np.array([0.0, 0.0, -G])
    level = quat_identity()
    np.testing.assert_allclose(rotate(quat_conjugate(level), -g_world), [0, 0, G], atol=ATOL)

    nose_up = quat_from_euler(0.0, np.deg2rad(-30.0), 0.0)
    f_body = rotate(quat_conjugate(nose_up), -g_world)
    np.testing.assert_allclose(f_body, G * np.array([np.sin(np.pi / 6), 0.0, np.cos(np.pi / 6)]), atol=1e-12)

    rolled_right = quat_from_euler(np.deg2rad(20.0), 0.0, 0.0)  # +roll about forward: left wing up
    f_body = rotate(quat_conjugate(rolled_right), -g_world)
    np.testing.assert_allclose(f_body, G * np.array([0.0, np.sin(np.deg2rad(20)), np.cos(np.deg2rad(20))]),
                               atol=1e-12)


def test_one_degree_tilt_error_leaks_0p17_m_s2_of_gravity() -> None:
    """The number quoted when explaining why orientation matters: removing
    gravity with a 1° wrong orientation leaves g sin(1°) ≈ 0.171 m/s^2."""
    true_q = quat_identity()
    f_body = rotate(quat_conjugate(true_q), [0.0, 0.0, G])
    believed = quat_from_euler(np.deg2rad(1.0), 0.0, 0.0)
    a_est = rotate(believed, f_body) + np.array([0.0, 0.0, -G])
    assert np.linalg.norm(a_est) == pytest.approx(G * 2 * np.sin(np.deg2rad(0.5)), rel=1e-12)
    assert np.linalg.norm(a_est) == pytest.approx(0.171, abs=0.001)


def test_body_rate_integration_uses_right_multiplication() -> None:
    """Facing north, a body yaw rate turns the vehicle about world up; a body
    roll rate rolls it about its own forward axis, which points north - not
    about world east. Left multiplication would get the second case wrong."""
    facing_north = quat_from_euler(0.0, 0.0, np.pi / 2)
    q = facing_north
    for _ in range(100):
        q = integrate_body_rate(q, [np.pi / 2, 0.0, 0.0], 0.01)  # roll 90° over 1 s
    np.testing.assert_allclose(rotate(q, FWD), NORTH, atol=1e-12)  # still facing north
    np.testing.assert_allclose(rotate(q, LEFT), UP, atol=1e-12)  # left wing now points up


def test_constant_rate_integration_matches_closed_form() -> None:
    """For a constant body rate, q(t) = q0 ⊗ Exp(omega t) exactly; 1000
    steps must reproduce it to rounding error (the steps commute)."""
    q0 = quat_from_euler(0.3, -0.2, 1.1)
    omega = np.array([0.4, -0.7, 0.25])
    q = q0
    for _ in range(1000):
        q = integrate_body_rate(q, omega, 0.001)
    _same_rotation(q, quat_multiply(q0, quat_exp(omega * 1.0)), atol=1e-12)


# ---------------------------------------------------------------------------
# Properties on many random rotations
# ---------------------------------------------------------------------------

def test_rotation_matrices_are_proper_rotations() -> None:
    R = quat_to_rotmat(_random_quats(1000))
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-14)


def test_matrix_and_quaternion_sandwich_agree() -> None:
    """R(q) v must equal the vector part of q ⊗ [0, v] ⊗ q*. A convention
    mix (e.g. a transposed R) fails this."""
    q = _random_quats(500)
    v = np.random.default_rng(2).normal(size=(500, 3))
    sandwich = quat_multiply(quat_multiply(q, np.c_[np.zeros(500), v]), quat_conjugate(q))
    np.testing.assert_allclose(sandwich[:, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(sandwich[:, 1:], rotate(q, v), atol=1e-13)


def test_multiplication_matches_matrix_composition() -> None:
    p, q = _random_quats(500, 3), _random_quats(500, 4)
    np.testing.assert_allclose(quat_to_rotmat(quat_multiply(p, q)), quat_to_rotmat(p) @ quat_to_rotmat(q),
                               atol=1e-14)


def test_multiplication_is_associative_but_not_commutative() -> None:
    a, b, c = _random_quats(200, 5), _random_quats(200, 6), _random_quats(200, 7)
    np.testing.assert_allclose(quat_multiply(quat_multiply(a, b), c), quat_multiply(a, quat_multiply(b, c)),
                               atol=1e-14)
    assert np.max(np.abs(quat_multiply(a, b) - quat_multiply(b, a))) > 0.5


def test_conjugate_is_inverse() -> None:
    q = _random_quats(200)
    _same_rotation(quat_multiply(q, quat_conjugate(q)), np.broadcast_to(quat_identity(), q.shape), atol=1e-15)
    v = np.random.default_rng(8).normal(size=(200, 3))
    np.testing.assert_allclose(rotate(quat_conjugate(q), rotate(q, v)), v, atol=1e-13)


def test_q_and_minus_q_are_the_same_rotation() -> None:
    q = _random_quats(200)
    np.testing.assert_allclose(quat_to_rotmat(q), quat_to_rotmat(-q), atol=0)
    np.testing.assert_allclose(quat_angle_between(q, -q), 0.0, atol=1e-7)


def test_rotation_preserves_length_and_angles() -> None:
    q = _random_quats(300)
    rng = np.random.default_rng(9)
    a, b = rng.normal(size=(300, 3)), rng.normal(size=(300, 3))
    ra, rb = rotate(q, a), rotate(q, b)
    np.testing.assert_allclose(np.linalg.norm(ra, axis=1), np.linalg.norm(a, axis=1), rtol=1e-14)
    np.testing.assert_allclose(np.sum(ra * rb, axis=1), np.sum(a * b, axis=1), atol=1e-13)
    np.testing.assert_allclose(np.cross(ra, rb), rotate(q, np.cross(a, b)), atol=1e-13)  # no mirroring


def test_rotmat_roundtrip_including_near_180_degrees() -> None:
    q = _random_quats(1000)
    _same_rotation(quat_from_rotmat(quat_to_rotmat(q)), q, atol=1e-14)
    # Shepperd branches: rotations of ~180° about each axis (w ~ 0).
    for axis in np.eye(3):
        qa = quat_from_axis_angle(axis + [0.0, 1e-3, 2e-3], np.pi - 1e-9)
        _same_rotation(quat_from_rotmat(quat_to_rotmat(qa)), qa, atol=1e-12)


def test_exp_log_roundtrip_and_known_values() -> None:
    phi = _random_rotvecs(1000)
    np.testing.assert_allclose(quat_log(quat_exp(phi)), phi, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(quat_exp(phi), axis=1), 1.0, atol=1e-15)
    np.testing.assert_array_equal(quat_exp(np.zeros(3)), quat_identity())
    np.testing.assert_array_equal(quat_log(quat_identity()), np.zeros(3))
    # log returns the shortest rotation: 270° left == 90° right.
    np.testing.assert_allclose(quat_log(quat_from_axis_angle(UP, 1.5 * np.pi)), [0, 0, -np.pi / 2], atol=1e-12)


def test_small_angle_branches_are_continuous() -> None:
    """Just below and just above the series/closed-form switch must agree,
    and tiny rotations must keep full relative precision."""
    axis = np.array([0.36, -0.48, 0.8])
    for theta in (1e-6 * (1 - 1e-9), 1e-6 * (1 + 1e-9), 1e-9, 1e-14):
        q = quat_exp(axis * theta)
        np.testing.assert_allclose(q[1:], np.sin(theta / 2) * axis, rtol=1e-12)
        np.testing.assert_allclose(quat_log(q), axis * theta, rtol=1e-9)


def test_euler_roundtrip_away_from_gimbal_lock() -> None:
    rng = np.random.default_rng(10)
    eul = np.c_[rng.uniform(-np.pi, np.pi, 500), rng.uniform(-1.5, 1.5, 500), rng.uniform(-np.pi, np.pi, 500)]
    np.testing.assert_allclose(quat_to_euler(quat_from_euler(*eul.T)), eul, atol=1e-11)


def test_euler_at_gimbal_lock_still_gives_the_right_rotation() -> None:
    """At pitch ±90° roll and yaw can't be separated, but converting back must
    still give the same rotation - the split is arbitrary, the rotation is not."""
    for pitch in (-np.pi / 2, np.pi / 2):
        q = quat_from_euler(0.4, pitch, 0.9)
        eul = quat_to_euler(q)
        assert eul[0] == 0.0  # documented choice at lock
        _same_rotation(quat_from_euler(*eul), q, atol=1e-7)


def test_skew_is_the_cross_product() -> None:
    rng = np.random.default_rng(11)
    a, b = rng.normal(size=(100, 3)), rng.normal(size=(100, 3))
    np.testing.assert_allclose(np.einsum("nij,nj->ni", skew(a), b), np.cross(a, b), atol=1e-15)
    np.testing.assert_array_equal(skew(a), -np.swapaxes(skew(a), -1, -2))


def test_small_rotation_is_identity_plus_skew() -> None:
    """For small phi, R(Exp(phi)) ≈ I + skew(phi): the linearization the 3D
    error-state filter relies on. Error is second order in |phi|."""
    phi = np.array([1e-4, -2e-4, 3e-4])
    R = quat_to_rotmat(quat_exp(phi))
    err = np.max(np.abs(R - (np.eye(3) + skew(phi))))
    assert err < np.dot(phi, phi)


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        quat_normalize(np.zeros(4))
    with pytest.raises(ValueError):
        quat_from_axis_angle(np.zeros(3), 1.0)
    with pytest.raises(ValueError):
        integrate_body_rate(quat_identity(), np.zeros(3), 0.0)
    with pytest.raises(ValueError):
        quat_from_rotmat(np.eye(4))


def test_fast_single_item_paths_match_the_reference_functions() -> None:
    """geometry.fast is used inside per-sample loops; it must give the same
    answers as the tested batch functions."""
    from aerotrace.geometry import fast

    qs, ps = _random_quats(300, 21), _random_quats(300, 22)
    phis = _random_rotvecs(300, 23)
    for q, p, phi in zip(qs, ps, phis):
        np.testing.assert_allclose(fast.qmul(p, q), quat_multiply(p, q), atol=1e-15)
        np.testing.assert_allclose(fast.qexp(phi), quat_exp(phi), atol=1e-15)
        np.testing.assert_allclose(fast.rotmat(q), quat_to_rotmat(q), atol=1e-15)
        np.testing.assert_allclose(fast.skew3(phi), skew(phi), atol=0)
        np.testing.assert_allclose(fast.integrate_rate(q, phi, 0.01), integrate_body_rate(q, phi, 0.01), atol=1e-15)
    for theta in (0.0, 1e-9, 1e-6 * (1 - 1e-9), 1e-6 * (1 + 1e-9)):
        v = np.array([0.36, -0.48, 0.8]) * theta
        np.testing.assert_allclose(fast.qexp(v), quat_exp(v), atol=1e-18)
