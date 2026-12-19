// Motion models and estimator entry points.
//
// Counterparts of python/aerotrace/estimation/{kalman_2d,kalman_bias_2d,
// dead_reckoning}.py. Derivations: docs/estimation_math.md (sections 2-3, 11).
#pragma once

#include "aerotrace/linear_kf.hpp"
#include "aerotrace/types.hpp"

#include <utility>

namespace aerotrace {

// ---- [p, v] model (plain filter) -------------------------------------------

// F = [[I, dt I], [0, I]],  B = [[dt^2/2 I], [dt I]]
std::pair<Mat<4, 4>, Mat<4, 2>> cv_transition(double dt);
// Q = accel_std^2 B B^T
Mat<4, 4> cv_process_noise(double dt, double accel_std);
// R = position_std^2 I
Mat2 measurement_noise(double position_std);

struct ConstantVelocityModel {
  static constexpr int N = 4;
  double accel_std = 0.0;
  Mat<2, 4> H() const;
  ModelMatrices<4> matrices(double dt) const;
};

// ---- [p, v, b] model (bias-estimating filter) ------------------------------

// F = [[I, dt I, -dt^2/2 I], [0, I, -dt I], [0, 0, I]],  B = [[dt^2/2 I], [dt I], [0]]
std::pair<Mat<6, 6>, Mat<6, 2>> bias_transition(double dt);
// Q = accel_std^2 B B^T + exactly discretized bias random walk (intensity bias_rw_std^2)
Mat<6, 6> bias_process_noise(double dt, double accel_std, double bias_rw_std);

struct BiasAugmentedModel {
  static constexpr int N = 6;
  double accel_std = 0.0;
  double bias_rw_std = 0.0;
  Mat<2, 6> H() const;
  ModelMatrices<6> matrices(double dt) const;
};

// Extend a [p, v] initial estimate with an unknown bias: estimate 0, std bias_initial_std.
std::pair<Vec<6>, Mat<6, 6>> augment_initial(const InitialEstimate& init, double bias_initial_std);

// ---- Estimators (no ground truth anywhere in these signatures) -------------

History<4> run_dead_reckoning(const ImuStream& imu, const InitialEstimate& init,
                              const FilterParams& params);
History<4> run_kalman_filter(const ImuStream& imu, const FixStream& fixes,
                             const InitialEstimate& init, const FilterParams& params);
History<6> run_bias_kalman_filter(const ImuStream& imu, const FixStream& fixes,
                                  const InitialEstimate& init, const FilterParams& params);

}  // namespace aerotrace
