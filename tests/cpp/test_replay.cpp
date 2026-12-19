// Replay tests: missing fixes, dead reckoning equivalence, causality, timing policy.
#include "aerotrace/models.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

using namespace aerotrace;

namespace {

constexpr std::int64_t kDtNs = 10'000'000;  // 100 Hz

// Constant-acceleration truth with optional bias and noise; fixes every 100 steps.
struct Scenario {
  ImuStream imu;
  FixStream fixes;
  InitialEstimate init;
};

Scenario make_scenario(int steps, Vec2 accel, Vec2 bias, double accel_noise, double fix_noise,
                       unsigned seed, double outage_start = -1, double outage_end = -1) {
  std::mt19937 g(seed);
  std::normal_distribution<double> n(0.0, 1.0);
  Scenario s;
  const Vec2 p0(1.0, 2.0), v0(0.5, -0.25);
  for (int k = 0; k < steps; ++k) {
    const std::int64_t t_ns = k * kDtNs;
    const double t = static_cast<double>(t_ns) / kNsPerS;
    s.imu.t_ns.push_back(t_ns);
    s.imu.accel.push_back(accel + bias + accel_noise * Vec2(n(g), n(g)));
    const bool in_outage = t >= outage_start && t < outage_end;
    if (k % 100 == 0 && !in_outage) {
      s.fixes.t_ns.push_back(t_ns);
      s.fixes.position.push_back(p0 + v0 * t + 0.5 * accel * t * t + fix_noise * Vec2(n(g), n(g)));
    }
  }
  s.init.x0 << p0, v0;
  s.init.P0 = Vec<4>(4, 4, 0.25, 0.25).asDiagonal();
  return s;
}

const FilterParams kParams{0.05, 2.0, 0.0, 0.05, 0.0};

}  // namespace

TEST(Replay, DeadReckoningExactForConstantAcceleration) {
  const Vec2 a(0.1, 0.05);
  const auto s = make_scenario(2001, a, Vec2::Zero(), 0.0, 0.0, 1);
  const auto h = run_dead_reckoning(s.imu, s.init, kParams);
  const double t = 20.0;
  EXPECT_NEAR(h.x.back()(0), 1.0 + 0.5 * t + 0.5 * a(0) * t * t, 1e-9);
  EXPECT_NEAR(h.x.back()(1), 2.0 - 0.25 * t + 0.5 * a(1) * t * t, 1e-9);
}

TEST(Replay, KalmanWithNoFixesEqualsDeadReckoning) {
  auto s = make_scenario(1001, Vec2(0.1, 0.0), Vec2::Zero(), 0.05, 2.0, 2);
  const FixStream none;
  const auto kf = run_kalman_filter(s.imu, none, s.init, kParams);
  const auto dr = run_dead_reckoning(s.imu, s.init, kParams);
  for (std::size_t k = 0; k < kf.x.size(); ++k) {
    ASSERT_EQ(kf.x[k], dr.x[k]);
    ASSERT_EQ(kf.P[k], dr.P[k]);
  }
}

TEST(Replay, OutageSkipsUpdatesAndUncertaintyGrowsThenRecovers) {
  const auto s = make_scenario(2001, Vec2(0.1, 0.0), Vec2::Zero(), 0.05, 2.0, 3, 5.0, 12.0);
  const auto h = run_kalman_filter(s.imu, s.fixes, s.init, kParams);
  for (std::size_t k = 401; k < 1200; ++k) {
    const double t = static_cast<double>(h.t_ns[k]) / kNsPerS;
    if (t >= 5.0) ASSERT_FALSE(h.updated[k]) << "t=" << t;
    ASSERT_GT(h.P[k](0, 0) + h.P[k](1, 1), h.P[k - 1](0, 0) + h.P[k - 1](1, 1)) << "t=" << t;
    if (t >= 5.0) ASSERT_TRUE(std::isnan(h.innovation[k](0)));
  }
  ASSERT_TRUE(h.updated[1200]);  // first fix after the outage (t = 12 s)
  EXPECT_LT(h.P[1200](0, 0), 0.5 * h.P[1199](0, 0));
}

TEST(Replay, IsCausal) {
  auto s = make_scenario(1001, Vec2(0.1, 0.0), Vec2::Zero(), 0.05, 2.0, 4);
  const auto a = run_kalman_filter(s.imu, s.fixes, s.init, kParams);
  const std::size_t k0 = 750;
  s.imu.accel[k0] += Vec2(5.0, -5.0);
  const auto b = run_kalman_filter(s.imu, s.fixes, s.init, kParams);
  for (std::size_t k = 0; k <= k0; ++k) ASSERT_EQ(a.x[k], b.x[k]) << "k=" << k;
  EXPECT_NE(a.x[k0 + 1], b.x[k0 + 1]);
}

TEST(Replay, RejectsFixOffTheImuGrid) {
  const auto s = make_scenario(101, Vec2::Zero(), Vec2::Zero(), 0.0, 0.0, 5);
  FixStream bad;
  bad.t_ns.push_back(5'000'000);
  bad.position.push_back(Vec2::Zero());
  EXPECT_THROW(run_kalman_filter(s.imu, bad, s.init, kParams), std::invalid_argument);
}

TEST(Replay, RejectsNonIncreasingImuTimestamps) {
  auto s = make_scenario(101, Vec2::Zero(), Vec2::Zero(), 0.0, 0.0, 6);
  s.imu.t_ns[50] = s.imu.t_ns[49];
  EXPECT_THROW(run_dead_reckoning(s.imu, s.init, kParams), std::invalid_argument);
}

TEST(BiasReplay, KnownBiasIsCancelledExactly) {
  // Stationary, noise-free, biased accelerometer, no fixes, filter initialized
  // with the true bias: the estimate never drifts.
  const Vec2 bias(0.03, -0.02);
  auto s = make_scenario(2001, Vec2::Zero(), bias, 0.0, 0.0, 7);
  s.init.x0 << 5.0, -3.0, 0.0, 0.0;
  Vec<6> x0;
  x0 << s.init.x0, bias;
  const auto h = replay(s.imu, nullptr, x0, Mat<6, 6>::Identity(), BiasAugmentedModel{0.0, 0.0},
                        measurement_noise(2.0), "known bias");
  EXPECT_NEAR(h.x.back()(0), 5.0, 1e-9);
  EXPECT_NEAR(h.x.back()(1), -3.0, 1e-9);
}

TEST(BiasReplay, LearnsBiasFromFixes) {
  const Vec2 bias(0.04, -0.03);
  const auto s = make_scenario(12001, Vec2::Zero(), bias, 0.05, 2.0, 8);
  const auto h = run_bias_kalman_filter(s.imu, s.fixes, s.init, kParams);
  const Vec2 b_hat = h.x.back().tail<2>();
  const Vec2 b_std = h.P.back().bottomRightCorner<2, 2>().diagonal().cwiseSqrt();
  EXPECT_LT(b_std.maxCoeff(), 0.01);
  EXPECT_LT((b_hat - bias).cwiseAbs().cwiseQuotient(b_std).maxCoeff(), 4.0);
}
