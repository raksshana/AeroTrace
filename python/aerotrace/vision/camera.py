"""Pinhole camera with radial-tangential (Brown-Conrady) distortion. Pure NumPy.

Frames and coordinates:

* camera frame C: x right, y down, z forward (optical axis), metres;
* normalized coordinates ``(x, y) = (X/Z, Y/Z)``: the undistorted image
  plane at unit depth;
* pixel coordinates ``(u, v)``: origin at the centre of the top-left pixel,
  u to the right, v down.

Distortion acts on normalized coordinates (the model EuRoC and OpenCV use,
with coefficients ``k1, k2, p1, p2``)::

    r^2 = x^2 + y^2
    x_d = x (1 + k1 r^2 + k2 r^4) + 2 p1 x y + p2 (r^2 + 2 x^2)
    y_d = y (1 + k1 r^2 + k2 r^4) + p1 (r^2 + 2 y^2) + 2 p2 x y
    u = fx x_d + cx,   v = fy y_d + cy

Undistortion (pixels -> normalized) has no closed form; it is solved by
Newton's method on the 2x2 system above, and every result is checked by
re-distorting it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerotrace.types import FloatArray

UNDISTORT_TOL = 1e-10  # normalized units (~5e-8 px at f = 458)


@dataclass(frozen=True)
class PinholeRadTan:
    """Intrinsics of one camera.

    Attributes:
        fx, fy: focal lengths (px). cx, cy: principal point (px).
        k1, k2: radial coefficients. p1, p2: tangential coefficients.
        width, height: image size (px).
    """

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    width: int
    height: int

    @property
    def K(self) -> FloatArray:
        """3x3 intrinsic matrix (no distortion)."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def distort(self, xn: FloatArray) -> FloatArray:
        """Normalized undistorted (N, 2) -> normalized distorted (N, 2)."""
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        xd = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        return np.stack([xd, yd], axis=-1)

    def _distort_jacobian(self, xn: FloatArray) -> FloatArray:
        """d(x_d, y_d) / d(x, y), shape (N, 2, 2)."""
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        dradial = self.k1 + 2.0 * self.k2 * r2  # d radial / d r2
        J = np.empty(xn.shape[:-1] + (2, 2))
        J[..., 0, 0] = radial + 2.0 * x * x * dradial + 2.0 * self.p1 * y + 6.0 * self.p2 * x
        J[..., 0, 1] = 2.0 * x * y * dradial + 2.0 * self.p1 * x + 2.0 * self.p2 * y
        J[..., 1, 0] = 2.0 * x * y * dradial + 2.0 * self.p1 * x + 2.0 * self.p2 * y
        J[..., 1, 1] = radial + 2.0 * y * y * dradial + 6.0 * self.p1 * y + 2.0 * self.p2 * x
        return J

    def undistort(self, xd: FloatArray, max_iter: int = 30) -> FloatArray:
        """Normalized distorted (N, 2) -> normalized undistorted (N, 2) by Newton's method.

        Points that do not converge to ``UNDISTORT_TOL``, or converge beyond
        a fold of the model (where the distortion stops increasing with
        radius, so a second, mirrored solution exists), are returned as NaN.
        The EuRoC coefficients have no fold.
        """
        xd = np.asarray(xd, dtype=np.float64)
        xn = xd.copy()
        for _ in range(max_iter):
            r = self.distort(xn) - xd
            if np.all(np.abs(r) < UNDISTORT_TOL):
                break
            xn = xn - np.linalg.solve(self._distort_jacobian(xn), r[..., None])[..., 0]
        bad = np.any(np.abs(self.distort(xn) - xd) >= UNDISTORT_TOL, axis=-1) | ~np.all(np.isfinite(xn), axis=-1)
        # Reject solutions beyond a fold of the model (mirror images): the
        # mapping must be orientation-preserving there with a positive radial factor.
        with np.errstate(invalid="ignore"):
            r2 = np.sum(xn * xn, axis=-1)
            bad |= ~(1.0 + self.k1 * r2 + self.k2 * r2 * r2 > 0.0) | ~(np.linalg.det(self._distort_jacobian(xn)) > 0.0)
        xn[bad] = np.nan
        return xn

    def project(self, p_c: FloatArray) -> FloatArray:
        """Points in the camera frame (N, 3) -> pixels (N, 2). Points with Z <= 0 give NaN."""
        p_c = np.asarray(p_c, dtype=np.float64)
        z = p_c[..., 2:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = np.where(z > 0.0, p_c[..., :2] / z, np.nan)
        return self.normalized_to_pixel(self.distort(xn))

    def normalized_to_pixel(self, xd: FloatArray) -> FloatArray:
        return np.stack([self.fx * xd[..., 0] + self.cx, self.fy * xd[..., 1] + self.cy], axis=-1)

    def pixel_to_normalized(self, uv: FloatArray) -> FloatArray:
        """Pixels (N, 2) -> undistorted normalized coordinates (N, 2)."""
        uv = np.asarray(uv, dtype=np.float64)
        xd = np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)
        return self.undistort(xd)

    def bearing(self, uv: FloatArray) -> FloatArray:
        """Pixels (N, 2) -> homogeneous rays ``(x, y, 1)`` in the camera frame (N, 3)."""
        xn = self.pixel_to_normalized(uv)
        return np.concatenate([xn, np.ones(xn.shape[:-1] + (1,))], axis=-1)

    def in_image(self, uv: FloatArray, margin: float = 0.0) -> np.ndarray:
        """True where pixel coordinates lie inside the image (with a margin)."""
        u, v = uv[..., 0], uv[..., 1]
        return (u >= margin) & (v >= margin) & (u <= self.width - 1 - margin) & (v <= self.height - 1 - margin)


@dataclass(frozen=True)
class CameraCalibration:
    """One calibrated camera on the vehicle.

    Attributes:
        name: e.g. ``"cam0"``.
        intrinsics: lens and image model.
        R_BC, p_BC: camera -> body rotation (3, 3) and the camera centre in
            the body frame (3,), i.e. ``x_B = R_BC x_C + p_BC``.
        rate_hz: nominal frame rate.
    """

    name: str
    intrinsics: PinholeRadTan
    R_BC: FloatArray
    p_BC: FloatArray
    rate_hz: float


def relative_pose(R_WC1: FloatArray, p_WC1: FloatArray, R_WC2: FloatArray, p_WC2: FloatArray
                  ) -> tuple[FloatArray, FloatArray]:
    """Pose of camera 1 seen from camera 2: ``x_C2 = R_21 x_C1 + t_21``."""
    R_21 = R_WC2.T @ R_WC1
    t_21 = R_WC2.T @ (p_WC1 - p_WC2)
    return R_21, t_21


def essential(R_21: FloatArray, t_21: FloatArray) -> FloatArray:
    """Essential matrix ``E = [t]x R``; a point seen as rays f1, f2 satisfies ``f2^T E f1 = 0``."""
    tx = np.array([[0.0, -t_21[2], t_21[1]], [t_21[2], 0.0, -t_21[0]], [-t_21[1], t_21[0], 0.0]])
    return tx @ R_21


def sampson_distance(E: FloatArray, f1: FloatArray, f2: FloatArray) -> FloatArray:
    """First-order distance (normalized units) of ray pairs from the epipolar constraint.

    ``f1, f2``: (N, 3) homogeneous normalized rays ``(x, y, 1)``. Multiply
    by the focal length for an approximate distance in pixels. It is the
    distance by which the two image points must move, in total, to satisfy
    ``f2^T E f1 = 0`` exactly.
    """
    Ef1 = f1 @ E.T
    Etf2 = f2 @ E
    num = np.sum(f2 * Ef1, axis=-1)
    den = Ef1[..., 0] ** 2 + Ef1[..., 1] ** 2 + Etf2[..., 0] ** 2 + Etf2[..., 1] ** 2
    return np.abs(num) / np.sqrt(den)
