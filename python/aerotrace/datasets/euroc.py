"""Loader for the EuRoC MAV dataset (ASL format), IMU and reference only.

Source: ETH Zurich, "The EuRoC micro aerial vehicle datasets", Burri et al.,
IJRR 2016; https://projects.asl.ethz.ch/datasets/euroc-mav/ . A sequence is
read directly from its original ``.zip`` (kept read-only under
``data/raw/euroc/``) or from an extracted folder containing ``mav0/``.

Files used:

* ``mav0/imu0/data.csv``: ADIS16448 at 200 Hz. Columns: timestamp [ns],
  ``w_RS_S`` (rad/s), ``a_RS_S`` (m/s^2), in the IMU frame S.
* ``mav0/imu0/sensor.yaml``: noise densities and ``T_BS`` (IMU -> body).
* ``mav0/state_groundtruth_estimate0/data.csv``: the dataset's reference,
  an offline batch fusion of laser-tracker (Leica) or motion-capture
  positions with the IMU. Columns: timestamp, ``p_RS_R``, ``q_RS``
  (w, x, y, z), ``v_RS_R``, gyro bias ``b_w_RS_S``, accel bias ``b_a_RS_S``.

Conventions, verified on MH_01_easy rather than assumed (see
``docs/experiments.md``, EuRoC section):

* ``q_RS`` is a Hamilton quaternion rotating IMU-frame vectors into the
  reference frame R, i.e. body -> world in AeroTrace terms. Rotating the
  bias-corrected accelerometer by it and removing the reference
  acceleration leaves ``[0.001, 0.000, 9.809]`` m/s^2: R is z-up and
  gravity-aligned. Gyro integration with ``q ⊗ Exp(w dt)`` matches the
  reference attitude to 0.1 deg per second.
* R's horizontal axes are not geographic east/north; they are a local frame.
* ``T_BS`` is the identity for both the IMU and the reference, so body = IMU
  frame S. Any other ``T_BS`` is rejected rather than guessed.

The reference is evaluation data only. It is not perfect (it is itself an
estimate), and its biases are estimates too.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from aerotrace.types import FloatArray, IntArray
from aerotrace.types3d import ImuStream3D, ReferenceTrajectory3D

IMU_CSV = "mav0/imu0/data.csv"
IMU_YAML = "mav0/imu0/sensor.yaml"
REF_CSV = "mav0/state_groundtruth_estimate0/data.csv"
REF_YAML = "mav0/state_groundtruth_estimate0/sensor.yaml"


class EurocFormatError(ValueError):
    """The files do not match the documented EuRoC ASL format."""


@dataclass(frozen=True)
class ImuNoiseSpec:
    """Continuous-time noise parameters from ``imu0/sensor.yaml``.

    Attributes:
        rate_hz: nominal sample rate.
        gyro_noise_density: rad/s/sqrt(Hz).
        gyro_random_walk: rad/s^2/sqrt(Hz) (bias diffusion).
        accel_noise_density: m/s^2/sqrt(Hz).
        accel_random_walk: m/s^3/sqrt(Hz).
    """

    rate_hz: float
    gyro_noise_density: float
    gyro_random_walk: float
    accel_noise_density: float
    accel_random_walk: float

    def per_sample_std(self) -> tuple[float, float]:
        """Discrete white-noise std per sample (accel m/s^2, gyro rad/s): density * sqrt(rate)."""
        r = np.sqrt(self.rate_hz)
        return self.accel_noise_density * r, self.gyro_noise_density * r


@dataclass(frozen=True)
class RawReference:
    """The reference stream at its own timestamps (not on the IMU grid)."""

    t_ns: IntArray
    position: FloatArray
    orientation: FloatArray
    velocity: FloatArray
    gyro_bias: FloatArray
    accel_bias: FloatArray


@dataclass(frozen=True)
class EurocSequence:
    """One EuRoC sequence: the full IMU stream, the raw reference and the IMU spec."""

    name: str
    source: str
    imu: ImuStream3D
    reference: RawReference
    imu_noise: ImuNoiseSpec


class _Source:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
        if self.zip is None and not (path / "mav0").is_dir():
            raise FileNotFoundError(f"{path}: expected a EuRoC .zip or a folder containing mav0/")

    def read(self, name: str) -> str:
        try:
            if self.zip is not None:
                return self.zip.read(name).decode("utf-8")
            return (self.path / name).read_text(encoding="utf-8")
        except (KeyError, FileNotFoundError) as exc:
            raise EurocFormatError(f"{self.path}: missing {name}") from exc


def _parse_csv(text: str, ncols: int, name: str) -> tuple[IntArray, FloatArray]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise EurocFormatError(f"{name}: no data rows")
    rows = [ln.split(",") for ln in lines]
    if any(len(r) != ncols for r in rows):
        raise EurocFormatError(f"{name}: every row must have {ncols} columns")
    # Timestamps are ~1.4e18 ns: parse as integers, never through float64.
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    vals = np.array([[float(x) for x in r[1:]] for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise EurocFormatError(f"{name}: non-finite values")
    d = np.diff(t)
    if np.any(d <= 0):
        raise EurocFormatError(f"{name}: timestamps must be strictly increasing "
                               f"({int(np.sum(d == 0))} duplicates, {int(np.sum(d < 0))} reversals)")
    return t, vals


def _check_identity_extrinsics(yaml_text: str, name: str) -> None:
    doc = yaml.safe_load(yaml_text)
    T = np.array(doc["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    if not np.allclose(T, np.eye(4)):
        raise EurocFormatError(f"{name}: T_BS is not the identity; non-identity extrinsics are not supported")


def load_euroc(path: str | Path) -> EurocSequence:
    """Load and validate the IMU stream and reference trajectory of one sequence."""
    path = Path(path)
    src = _Source(path)
    imu_yaml = src.read(IMU_YAML)
    _check_identity_extrinsics(imu_yaml, IMU_YAML)
    _check_identity_extrinsics(src.read(REF_YAML), REF_YAML)
    spec_d = yaml.safe_load(imu_yaml)
    spec = ImuNoiseSpec(
        rate_hz=float(spec_d["rate_hz"]),
        gyro_noise_density=float(spec_d["gyroscope_noise_density"]),
        gyro_random_walk=float(spec_d["gyroscope_random_walk"]),
        accel_noise_density=float(spec_d["accelerometer_noise_density"]),
        accel_random_walk=float(spec_d["accelerometer_random_walk"]),
    )
    ti, imu = _parse_csv(src.read(IMU_CSV), 7, IMU_CSV)
    tr, ref = _parse_csv(src.read(REF_CSV), 17, REF_CSV)
    q = ref[:, 3:7]
    qn = np.linalg.norm(q, axis=1)
    if np.any(np.abs(qn - 1.0) > 1e-3):
        raise EurocFormatError(f"{REF_CSV}: quaternions deviate from unit norm by more than 1e-3")
    q = q / qn[:, None]  # stored with 6 decimals; renormalize
    q = q * np.where(q[:, :1] < 0.0, -1.0, 1.0)  # canonical sign (w >= 0)
    name = path.stem if path.is_file() else path.name
    return EurocSequence(
        name=name, source=str(path),
        imu=ImuStream3D(t_ns=ti, accel=imu[:, 3:6].copy(), gyro=imu[:, 0:3].copy()),
        reference=RawReference(t_ns=tr, position=ref[:, 0:3].copy(), orientation=q,
                               velocity=ref[:, 7:10].copy(), gyro_bias=ref[:, 10:13].copy(),
                               accel_bias=ref[:, 13:16].copy()),
        imu_noise=spec,
    )


def _slerp(q0: FloatArray, q1: FloatArray, a: FloatArray) -> FloatArray:
    """Row-wise spherical interpolation between unit quaternions (shortest path)."""
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where(dot[:, None] < 0.0, -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    small = theta < 1e-8
    s = np.sin(np.where(small, 1.0, theta))
    w0 = np.where(small, 1.0 - a, np.sin((1.0 - a) * theta) / s)
    w1 = np.where(small, a, np.sin(a * theta) / s)
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def resample_reference(ref: RawReference, t_ns: IntArray) -> ReferenceTrajectory3D:
    """Reference on the given timestamps: linear interpolation (slerp for attitude).

    All ``t_ns`` must lie within the reference's time span; no extrapolation.
    The reference is sampled at 200 Hz, so interpolation spans at most 5 ms.
    """
    t_ns = np.asarray(t_ns, dtype=np.int64)
    if t_ns.size == 0 or t_ns[0] < ref.t_ns[0] or t_ns[-1] > ref.t_ns[-1]:
        raise ValueError("requested times extend beyond the reference time span")
    j = np.clip(np.searchsorted(ref.t_ns, t_ns, side="right") - 1, 0, ref.t_ns.size - 2)
    # Fraction in integer ns, so 1.4e18 timestamps lose no precision.
    a = (t_ns - ref.t_ns[j]).astype(np.float64) / (ref.t_ns[j + 1] - ref.t_ns[j]).astype(np.float64)

    def lin(x: FloatArray) -> FloatArray:
        return x[j] + a[:, None] * (x[j + 1] - x[j])

    return ReferenceTrajectory3D(
        t_ns=t_ns.copy(), position=lin(ref.position), velocity=lin(ref.velocity),
        orientation=_slerp(ref.orientation[j], ref.orientation[j + 1], a),
        accel_bias=lin(ref.accel_bias), gyro_bias=lin(ref.gyro_bias),
    )
