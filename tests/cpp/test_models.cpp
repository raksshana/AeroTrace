// Model-matrix tests: F, B, Q closed forms, bias model structure, observability.
#include "aerotrace/models.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace aerotrace;

namespace {

// Matrix exponential by truncated Taylor series (fine for the nilpotent A here).
template <int N>
Mat<N, N> expm(const Mat<N, N>& A) {
  Mat<N, N> term = Mat<N, N>::Identity(), sum = Mat<N, N>::Identity();
  for (int k = 1; k < 15; ++k) {
    term = term * A / k;
    sum += term;
  }
  return sum;
}

Mat<6, 6> bias_A() {
  Mat<6, 6> A = Mat<6, 6>::Zero();
  A.block<2, 2>(0, 2) = Mat2::Identity();   // p' = v
  A.block<2, 2>(2, 4) = -Mat2::Identity();  // v' = u - b
  return A;
}

}  // namespace

TEST(CvModel, TransitionMatrices) {
  const auto [F, B] = cv_transition(0.5);
  Mat<4, 4> F_exp;
  F_exp << 1, 0, 0.5, 0, 0, 1, 0, 0.5, 0, 0, 1, 0, 0, 0, 0, 1;
  Mat<4, 2> B_exp;
  B_exp << 0.125, 0, 0, 0.125, 0.5, 0, 0, 0.5;
  EXPECT_EQ(F, F_exp);
  EXPECT_EQ(B, B_exp);
}

TEST(CvModel, RejectsBadDt) {
  EXPECT_THROW(cv_transition(0.0), std::invalid_argument);
  EXPECT_THROW(cv_transition(-0.01), std::invalid_argument);
  EXPECT_THROW(cv_transition(std::nan("")), std::invalid_argument);
}

TEST(CvModel, ProcessNoiseClosedForm) {
  const double s = 0.3, dt = 0.1, s2 = s * s;
  const auto Q = cv_process_noise(dt, s);
  for (int a = 0; a < 2; ++a) {
    EXPECT_NEAR(Q(a, a), s2 * std::pow(dt, 4) / 4, 1e-18);
    EXPECT_NEAR(Q(a, a + 2), s2 * std::pow(dt, 3) / 2, 1e-18);
    EXPECT_NEAR(Q(a + 2, a + 2), s2 * dt * dt, 1e-18);
  }
  EXPECT_EQ(Q(0, 1), 0.0);
  EXPECT_EQ(Q(0, 3), 0.0);
  EXPECT_TRUE(Q.isApprox(Q.transpose()));
}

TEST(CvModel, MeasurementNoise) {
  EXPECT_EQ(measurement_noise(2.0), 4.0 * Mat2::Identity());
  EXPECT_THROW(measurement_noise(0.0), std::invalid_argument);
}

TEST(BiasModel, TransitionIsMatrixExponential) {
  for (double dt : {0.01, 0.5, 2.0}) {
    const auto [F, B] = bias_transition(dt);
    EXPECT_TRUE(F.isApprox(expm<6>(bias_A() * dt), 1e-12)) << "dt=" << dt;
    EXPECT_TRUE(B.bottomRows<2>().isZero(0.0));
  }
}

TEST(BiasModel, ObservableFromPositionFixes) {
  const auto F = bias_transition(1.0).first;
  const auto H = BiasAugmentedModel{}.H();
  Mat<6, 6> O;
  O << H, H * F, H * F * F;
  const Eigen::FullPivLU<Mat<6, 6>> lu(O);
  EXPECT_EQ(lu.rank(), 6);
}

TEST(BiasModel, ZeroRandomWalkEmbedsPlainModel) {
  const auto Q = bias_process_noise(0.01, 0.05, 0.0);
  const Mat<4, 4> Qpv = Q.topLeftCorner<4, 4>();
  EXPECT_TRUE(Qpv.isApprox(cv_process_noise(0.01, 0.05)));
  EXPECT_TRUE(Q.bottomRows<2>().isZero(0.0));
  EXPECT_TRUE(Q.rightCols<2>().isZero(0.0));
}

TEST(BiasModel, RandomWalkNoiseMatchesQuadrature) {
  // Q = integral_0^dt e^{As} G q G^T e^{A^T s} ds, trapezoid rule.
  const double dt = 0.7, sigma = 0.3;
  Mat<6, 2> G = Mat<6, 2>::Zero();
  G.bottomRows<2>() = Mat2::Identity();
  const int n = 4000;
  Mat<6, 6> numeric = Mat<6, 6>::Zero();
  for (int i = 0; i <= n; ++i) {
    const double s = dt * i / n;
    const double w = (i == 0 || i == n) ? 0.5 : 1.0;
    const Mat<6, 2> M = expm<6>(bias_A() * s) * G;
    numeric += w * (dt / n) * sigma * sigma * (M * M.transpose());
  }
  const auto Q = bias_process_noise(dt, 0.0, sigma);
  EXPECT_LT((Q - numeric).cwiseAbs().maxCoeff(), 1e-8);
  EXPECT_TRUE(Q.isApprox(Q.transpose()));
}

TEST(BiasModel, AugmentInitialHasZeroBiasGuess) {
  InitialEstimate init{Vec<4>(1, 2, 3, 4), Mat<4, 4>(Vec<4>(4, 4, 0.25, 0.25).asDiagonal())};
  const auto [x0, P0] = augment_initial(init, 0.05);
  EXPECT_EQ(x0.head<4>(), init.x0);
  EXPECT_EQ(x0.tail<2>(), Vec2::Zero());
  EXPECT_NEAR(P0(4, 4), 0.0025, 1e-18);
  const Mat<4, 2> cross = P0.topRightCorner<4, 2>();
  EXPECT_TRUE(cross.isZero(0.0));
}
