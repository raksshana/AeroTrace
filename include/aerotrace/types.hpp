// Shared, unit-documented data types for the AeroTrace C++ estimators.
//
// Conventions (identical to the Python reference implementation):
//   * Frame: local, right-handed 2D world frame, x = east, y = north.
//   * Units: SI. Position m, velocity m/s, acceleration m/s^2.
//   * Time: int64 nanoseconds, so timestamps compare exactly.
//   * State ordering: [px, py, vx, vy] (+ [bx, by] for the bias filter).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <string>
#include <vector>

namespace aerotrace {

inline constexpr double kNsPerS = 1e9;

template <int N>
using Vec = Eigen::Matrix<double, N, 1>;
template <int R, int C>
using Mat = Eigen::Matrix<double, R, C>;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;

// World-frame accelerometer samples. Sample k, taken at t_ns[k], drives the
// interval [t_k, t_{k+1}) (zero-order hold).
struct ImuStream {
  std::vector<std::int64_t> t_ns;
  std::vector<Vec2> accel;  // m/s^2
};

// Synthetic GNSS-like position fixes. Each t_ns must equal an IMU timestamp.
struct FixStream {
  std::vector<std::int64_t> t_ns;
  std::vector<Vec2> position;  // m
};

// Initial [p, v] estimate and covariance.
struct InitialEstimate {
  Vec<4> x0;
  Mat<4, 4> P0;
};

// The filter's *assumed* noise model (mirrors Python FilterConfig).
struct FilterParams {
  double accel_noise_std = 0.0;     // m/s^2 per sample
  double position_noise_std = 0.0;  // m per axis
  double model_accel_std = 0.0;     // m/s^2 extra unmodeled acceleration
  double bias_initial_std = 0.05;   // m/s^2 prior std of each bias component
  double bias_rw_std = 0.0;         // m/s^2/sqrt(s) bias random walk
};

// Estimator output: one row per IMU timestamp, after all processing at t_k.
template <int N>
struct History {
  std::string label;
  std::vector<std::int64_t> t_ns;
  std::vector<Vec<N>> x;
  std::vector<Mat<N, N>> P;
  std::vector<bool> updated;
  std::vector<Vec2> innovation;  // NaN where no fix was applied
  std::vector<Mat2> S;           // NaN where no fix was applied
};

}  // namespace aerotrace
