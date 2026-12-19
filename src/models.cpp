#include "aerotrace/models.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace aerotrace {
namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument(msg);
}

void check_dt(double dt) { require(std::isfinite(dt) && dt > 0.0, "dt must be finite and > 0"); }

// Combined white-noise std: hypot(accel_noise_std, model_accel_std), as in Python.
double combined_accel_std(const FilterParams& p) {
  return std::hypot(p.accel_noise_std, p.model_accel_std);
}

}  // namespace

// ---- [p, v] model ----------------------------------------------------------

std::pair<Mat<4, 4>, Mat<4, 2>> cv_transition(double dt) {
  check_dt(dt);
  Mat<4, 4> F = Mat<4, 4>::Identity();
  F(0, 2) = F(1, 3) = dt;
  Mat<4, 2> B = Mat<4, 2>::Zero();
  B(0, 0) = B(1, 1) = 0.5 * std::pow(dt, 2);
  B(2, 0) = B(3, 1) = dt;
  return {F, B};
}

Mat<4, 4> cv_process_noise(double dt, double accel_std) {
  require(std::isfinite(accel_std) && accel_std >= 0.0, "accel_std must be finite and >= 0");
  const auto B = cv_transition(dt).second;
  return std::pow(accel_std, 2) * (B * B.transpose());
}

Mat2 measurement_noise(double position_std) {
  require(std::isfinite(position_std) && position_std > 0.0,
          "position_std must be finite and > 0");
  return std::pow(position_std, 2) * Mat2::Identity();
}

Mat<2, 4> ConstantVelocityModel::H() const {
  Mat<2, 4> h = Mat<2, 4>::Zero();
  h(0, 0) = h(1, 1) = 1.0;
  return h;
}

ModelMatrices<4> ConstantVelocityModel::matrices(double dt) const {
  const auto [F, B] = cv_transition(dt);
  return {F, B, cv_process_noise(dt, accel_std)};
}

// ---- [p, v, b] model -------------------------------------------------------

std::pair<Mat<6, 6>, Mat<6, 2>> bias_transition(double dt) {
  check_dt(dt);
  Mat<6, 6> F = Mat<6, 6>::Identity();
  for (int a = 0; a < 2; ++a) {
    F(a, 2 + a) = dt;                         // p += v dt
    F(a, 4 + a) = -0.5 * std::pow(dt, 2);     // p -= 1/2 b dt^2
    F(2 + a, 4 + a) = -dt;                    // v -= b dt
  }
  Mat<6, 2> B = Mat<6, 2>::Zero();
  B(0, 0) = B(1, 1) = 0.5 * std::pow(dt, 2);
  B(2, 0) = B(3, 1) = dt;
  return {F, B};
}

Mat<6, 6> bias_process_noise(double dt, double accel_std, double bias_rw_std) {
  require(std::isfinite(accel_std) && accel_std >= 0.0, "accel_std must be finite and >= 0");
  require(std::isfinite(bias_rw_std) && bias_rw_std >= 0.0,
          "bias_rw_std must be finite and >= 0");
  const auto B = bias_transition(dt).second;
  Mat<6, 6> Q = std::pow(accel_std, 2) * (B * B.transpose());
  const double q = std::pow(bias_rw_std, 2);
  if (q > 0.0) {
    // Per axis, blocks (p, v, b): q * [[dt^5/20, dt^4/8, -dt^3/6],
    //                                  [dt^4/8,  dt^3/3, -dt^2/2],
    //                                  [-dt^3/6, -dt^2/2, dt   ]]
    Mat<3, 3> per_axis;
    per_axis << std::pow(dt, 5) / 20, std::pow(dt, 4) / 8, -std::pow(dt, 3) / 6,
                std::pow(dt, 4) / 8, std::pow(dt, 3) / 3, -std::pow(dt, 2) / 2,
                -std::pow(dt, 3) / 6, -std::pow(dt, 2) / 2, dt;
    per_axis *= q;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int a = 0; a < 2; ++a) Q(2 * i + a, 2 * j + a) += per_axis(i, j);
      }
    }
  }
  return Q;
}

Mat<2, 6> BiasAugmentedModel::H() const {
  Mat<2, 6> h = Mat<2, 6>::Zero();
  h(0, 0) = h(1, 1) = 1.0;
  return h;
}

ModelMatrices<6> BiasAugmentedModel::matrices(double dt) const {
  const auto [F, B] = bias_transition(dt);
  return {F, B, bias_process_noise(dt, accel_std, bias_rw_std)};
}

std::pair<Vec<6>, Mat<6, 6>> augment_initial(const InitialEstimate& init,
                                             double bias_initial_std) {
  require(std::isfinite(bias_initial_std) && bias_initial_std > 0.0,
          "bias_initial_std must be finite and > 0");
  Vec<6> x0 = Vec<6>::Zero();
  x0.head<4>() = init.x0;
  Mat<6, 6> P0 = Mat<6, 6>::Zero();
  P0.topLeftCorner<4, 4>() = init.P0;
  P0.bottomRightCorner<2, 2>() = std::pow(bias_initial_std, 2) * Mat2::Identity();
  return {x0, P0};
}

// ---- Estimators ------------------------------------------------------------

History<4> run_dead_reckoning(const ImuStream& imu, const InitialEstimate& init,
                              const FilterParams& params) {
  ConstantVelocityModel model{combined_accel_std(params)};
  return replay(imu, nullptr, init.x0, init.P0, model,
                measurement_noise(params.position_noise_std), "Dead reckoning");
}

History<4> run_kalman_filter(const ImuStream& imu, const FixStream& fixes,
                             const InitialEstimate& init, const FilterParams& params) {
  ConstantVelocityModel model{combined_accel_std(params)};
  return replay(imu, &fixes, init.x0, init.P0, model,
                measurement_noise(params.position_noise_std), "Kalman filter");
}

History<6> run_bias_kalman_filter(const ImuStream& imu, const FixStream& fixes,
                                  const InitialEstimate& init, const FilterParams& params) {
  BiasAugmentedModel model{combined_accel_std(params), params.bias_rw_std};
  const auto [x0, P0] = augment_initial(init, params.bias_initial_std);
  return replay(imu, &fixes, x0, P0, model, measurement_noise(params.position_noise_std),
                "Bias-estimating KF");
}

}  // namespace aerotrace
