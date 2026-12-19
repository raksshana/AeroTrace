// Predict / update step tests (analytic cases).
#include "aerotrace/linear_kf.hpp"
#include "aerotrace/models.hpp"

#include <gtest/gtest.h>

#include <random>

using namespace aerotrace;

namespace {

constexpr double kDt = 0.01;

Vec<4> propagate(Vec<4> x, const Vec2& u, int steps) {
  Mat<4, 4> P = Mat<4, 4>::Zero();
  ModelMatrices<4> m{cv_transition(kDt).first, cv_transition(kDt).second, Mat<4, 4>::Zero()};
  for (int i = 0; i < steps; ++i) std::tie(x, P) = predict_step<4>(x, P, u, m);
  return x;
}

bool is_psd(const Mat<4, 4>& M, double tol = 1e-12) {
  return (Eigen::SelfAdjointEigenSolver<Mat<4, 4>>(M).eigenvalues().array() >= -tol).all();
}

Mat<4, 4> random_spd(std::mt19937& g, double ridge) {
  std::normal_distribution<double> n(0.0, 1.0);
  Mat<4, 4> A;
  for (int i = 0; i < 16; ++i) A(i) = n(g);
  return A * A.transpose() + ridge * Mat<4, 4>::Identity();
}

}  // namespace

TEST(Predict, StationaryStaysPut) {
  const Vec<4> x0(3, -4, 0, 0);
  EXPECT_EQ(propagate(x0, Vec2::Zero(), 1000), x0);
}

TEST(Predict, ConstantVelocityIsExact) {
  const Vec<4> x = propagate(Vec<4>(1, 2, 3, -1.5), Vec2::Zero(), 1000);
  const double t = 1000 * kDt;
  EXPECT_NEAR(x(0), 1 + 3 * t, 1e-10);
  EXPECT_NEAR(x(1), 2 - 1.5 * t, 1e-10);
}

TEST(Predict, ConstantAccelerationIsExact) {
  const Vec2 a(0.2, -0.1);
  const Vec<4> x = propagate(Vec<4>(0, 5, 1, 0), a, 1000);
  const double t = 1000 * kDt;
  EXPECT_NEAR(x(0), 0 + 1 * t + 0.5 * a(0) * t * t, 1e-9);
  EXPECT_NEAR(x(1), 5 + 0 * t + 0.5 * a(1) * t * t, 1e-9);
  EXPECT_NEAR(x(2), 1 + a(0) * t, 1e-11);
}

TEST(Predict, CovarianceGrowsAndStaysValid) {
  ConstantVelocityModel model{0.05};
  const auto m = model.matrices(kDt);
  Vec<4> x = Vec<4>::Zero();
  Mat<4, 4> P = Vec<4>(4, 4, 0.25, 0.25).asDiagonal();
  double prev = P(0, 0);
  for (int i = 0; i < 500; ++i) {
    std::tie(x, P) = predict_step<4>(x, P, Vec2::Zero(), m);
    ASSERT_GT(P(0, 0), prev);
    prev = P(0, 0);
  }
  EXPECT_EQ(P, P.transpose());
  EXPECT_TRUE(is_psd(P));
}

TEST(Update, HandComputedCase) {
  // P_pos = 4, R = 4 -> S = 8, K = 0.5: move halfway; P_pos -> 2.
  const Vec<4> x(10, 20, 1, -1);
  const Mat<4, 4> P = Vec<4>(4, 4, 0.25, 0.25).asDiagonal();
  const auto r = update_step<4>(x, P, Vec2(12, 16), measurement_noise(2.0),
                                ConstantVelocityModel{}.H());
  EXPECT_TRUE(r.innovation.isApprox(Vec2(2, -4)));
  EXPECT_TRUE(r.S.isApprox(8.0 * Mat2::Identity()));
  EXPECT_TRUE(r.x.isApprox(Vec<4>(11, 18, 1, -1)));
  EXPECT_NEAR(r.P(0, 0), 2.0, 1e-12);
  EXPECT_NEAR(r.P(2, 2), 0.25, 1e-12);
  EXPECT_NEAR(r.K(0, 0), 0.5, 1e-12);
}

TEST(Update, JosephMatchesSimpleFormWhenWellConditioned) {
  std::mt19937 g(1);
  const Mat<4, 4> P = random_spd(g, 1.0);
  const auto H = ConstantVelocityModel{}.H();
  const auto r = update_step<4>(Vec<4>::Zero(), P, Vec2(1, -1), measurement_noise(1.0), H);
  const Mat<4, 4> simple = (Mat<4, 4>::Identity() - r.K * H) * P;
  EXPECT_LT((r.P - simple).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(Update, NeverIncreasesUncertainty) {
  std::mt19937 g(2);
  std::uniform_real_distribution<double> u(0.1, 5.0);
  std::normal_distribution<double> n(0.0, 1.0);
  const auto H = ConstantVelocityModel{}.H();
  for (int i = 0; i < 50; ++i) {
    const Mat<4, 4> P = random_spd(g, 0.01);
    const auto r = update_step<4>(Vec<4>::Zero(), P, Vec2(n(g), n(g)), measurement_noise(u(g)), H);
    EXPECT_TRUE(is_psd(P - r.P, 1e-10));
    EXPECT_TRUE(is_psd(r.P));
  }
}

TEST(Update, ZeroInnovationLeavesStateUnchanged) {
  const Vec<4> x(5, 6, 0.1, 0.2);
  const auto r = update_step<4>(x, Mat<4, 4>::Identity(), Vec2(5, 6), measurement_noise(1.0),
                                ConstantVelocityModel{}.H());
  EXPECT_EQ(r.x, x);
}

TEST(Update, RejectsInvalidInput) {
  const auto H = ConstantVelocityModel{}.H();
  const Mat<4, 4> P = Mat<4, 4>::Identity();
  EXPECT_THROW(update_step<4>(Vec<4>::Zero(), P, Vec2(std::nan(""), 0), Mat2::Identity(), H),
               std::invalid_argument);
  EXPECT_THROW(update_step<4>(Vec<4>::Zero(), P, Vec2::Zero(), Mat2::Zero(), H),
               std::invalid_argument);
  Mat2 asym;
  asym << 1, 0.5, 0, 1;
  EXPECT_THROW(update_step<4>(Vec<4>::Zero(), P, Vec2::Zero(), asym, H), std::invalid_argument);
}
