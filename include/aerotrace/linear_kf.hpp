// Generic linear Kalman filter steps and causal replay.
//
// Counterpart of python/aerotrace/estimation/linear_kf.py. Equations:
//
//   predict:  x = F x + B u              P = F P F^T + Q
//   update:   y = z - H x                S = H P H^T + R
//             K = P H^T S^-1  (linear solve, never an explicit inverse)
//             x = x + K y                P = (I-KH) P (I-KH)^T + K R K^T  (Joseph)
//
// A model type provides `static constexpr int N`, `Mat<2, N> H() const` and
// `ModelMatrices<N> matrices(double dt) const`.
#pragma once

#include "aerotrace/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace aerotrace {

template <int N>
struct ModelMatrices {
  Mat<N, N> F;
  Mat<N, 2> B;
  Mat<N, N> Q;
};

template <int N>
struct UpdateResult {
  Vec<N> x;
  Mat<N, N> P;
  Vec2 innovation;
  Mat2 S;
  Mat<N, 2> K;
};

// P is symmetric in exact arithmetic; remove floating-point asymmetry.
template <typename Derived>
auto symmetrize(const Eigen::MatrixBase<Derived>& P) {
  return (0.5 * (P + P.transpose())).eval();
}

template <typename Derived>
bool all_finite(const Eigen::MatrixBase<Derived>& m) {
  return m.allFinite();
}

template <int N>
std::pair<Vec<N>, Mat<N, N>> predict_step(const Vec<N>& x, const Mat<N, N>& P, const Vec2& u,
                                          const ModelMatrices<N>& m) {
  if (!all_finite(x) || !all_finite(P)) {
    throw std::invalid_argument("predict: state or covariance contains non-finite values");
  }
  if (!all_finite(u)) {
    throw std::invalid_argument("predict: accelerometer sample contains non-finite values");
  }
  Vec<N> x_pred = m.F * x + m.B * u;
  Mat<N, N> P_pred = symmetrize(m.F * P * m.F.transpose() + m.Q);
  return {x_pred, P_pred};
}

template <int N>
UpdateResult<N> update_step(const Vec<N>& x_pred, const Mat<N, N>& P_pred, const Vec2& z,
                            const Mat2& R, const Mat<2, N>& H) {
  if (!all_finite(x_pred) || !all_finite(P_pred)) {
    throw std::invalid_argument("update: state or covariance contains non-finite values");
  }
  if (!all_finite(z)) {
    throw std::invalid_argument("update: measurement contains non-finite values");
  }
  if (!R.isApprox(R.transpose()) || R.llt().info() != Eigen::Success) {
    throw std::invalid_argument("update: R must be symmetric positive definite");
  }
  UpdateResult<N> r;
  r.innovation = z - H * x_pred;
  r.S = symmetrize(H * P_pred * H.transpose() + R);
  // K S = P H^T  <=>  S K^T = H P  (S and P symmetric). Partial-pivot LU, the
  // same factorization LAPACK's gesv (numpy.linalg.solve) uses.
  r.K = r.S.partialPivLu().solve(H * P_pred).transpose();
  r.x = x_pred + r.K * r.innovation;
  const Mat<N, N> I_KH = Mat<N, N>::Identity() - r.K * H;
  r.P = symmetrize(I_KH * P_pred * I_KH.transpose() + r.K * R * r.K.transpose());
  return r;
}

// Validate a timestamp vector: non-empty and strictly increasing.
inline void check_increasing(const std::vector<std::int64_t>& t_ns, const std::string& what) {
  for (std::size_t k = 1; k < t_ns.size(); ++k) {
    if (t_ns[k] <= t_ns[k - 1]) {
      throw std::invalid_argument(what + ": timestamps must be strictly increasing (row " +
                                  std::to_string(k) + ")");
    }
  }
}

// Replay a sensor stream through predict/update (causal, zero-order hold).
// At each IMU time t_k: (k > 0) predict from t_{k-1} using accel[k-1]; then
// update if a fix exists at exactly t_k. Missing fixes skip the update; the
// covariance is never reset. `fixes == nullptr` gives pure dead reckoning.
template <class Model>
History<Model::N> replay(const ImuStream& imu, const FixStream* fixes, const Vec<Model::N>& x0,
                         const Mat<Model::N, Model::N>& P0, const Model& model, const Mat2& R,
                         const std::string& label) {
  constexpr int N = Model::N;
  const std::size_t n = imu.t_ns.size();
  if (n == 0 || imu.accel.size() != n) {
    throw std::invalid_argument("replay: IMU stream is empty or has mismatched lengths");
  }
  check_increasing(imu.t_ns, "IMU");

  // fix_at[k] = index of the fix at IMU step k, or -1.
  std::vector<long> fix_at(n, -1);
  if (fixes != nullptr) {
    if (fixes->position.size() != fixes->t_ns.size()) {
      throw std::invalid_argument("replay: fix stream has mismatched lengths");
    }
    check_increasing(fixes->t_ns, "fixes");
    for (std::size_t j = 0; j < fixes->t_ns.size(); ++j) {
      auto it = std::lower_bound(imu.t_ns.begin(), imu.t_ns.end(), fixes->t_ns[j]);
      if (it == imu.t_ns.end() || *it != fixes->t_ns[j]) {
        throw std::invalid_argument("replay: position fix timestamp not on the IMU grid: " +
                                    std::to_string(fixes->t_ns[j]) + " ns");
      }
      fix_at[static_cast<std::size_t>(it - imu.t_ns.begin())] = static_cast<long>(j);
    }
  }

  const double nan = std::numeric_limits<double>::quiet_NaN();
  History<N> h;
  h.label = label;
  h.t_ns = imu.t_ns;
  h.x.reserve(n);
  h.P.reserve(n);
  h.updated.assign(n, false);
  h.innovation.assign(n, Vec2::Constant(nan));
  h.S.assign(n, Mat2::Constant(nan));

  Vec<N> x = x0;
  Mat<N, N> P = P0;
  std::map<std::int64_t, ModelMatrices<N>> cache;  // matrices depend only on dt

  for (std::size_t k = 0; k < n; ++k) {
    if (k > 0) {
      const std::int64_t dt_ns = imu.t_ns[k] - imu.t_ns[k - 1];
      auto it = cache.find(dt_ns);
      if (it == cache.end()) {
        it = cache.emplace(dt_ns, model.matrices(static_cast<double>(dt_ns) / kNsPerS)).first;
      }
      std::tie(x, P) = predict_step<N>(x, P, imu.accel[k - 1], it->second);
    }
    if (fix_at[k] >= 0) {
      const auto r = update_step<N>(x, P, fixes->position[static_cast<std::size_t>(fix_at[k])],
                                    R, model.H());
      x = r.x;
      P = r.P;
      h.updated[k] = true;
      h.innovation[k] = r.innovation;
      h.S[k] = r.S;
    }
    h.x.push_back(x);
    h.P.push_back(P);
  }
  return h;
}

}  // namespace aerotrace
