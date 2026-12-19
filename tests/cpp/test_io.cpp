// I/O tests: valid files parse; malformed files fail with clear errors.
#include "aerotrace/io.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace aerotrace;
namespace fs = std::filesystem;

namespace {

class IoTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
           ("aerotrace_io_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
            "_" + ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::create_directories(dir_);
  }
  void TearDown() override { fs::remove_all(dir_); }
  std::string write(const std::string& name, const std::string& content) {
    const auto p = (dir_ / name).string();
    std::ofstream(p) << content;
    return p;
  }
  fs::path dir_;
};

const char* kInitialHeader =
    "x0_0,x0_1,x0_2,x0_3,P0_00,P0_01,P0_02,P0_03,P0_10,P0_11,P0_12,P0_13,"
    "P0_20,P0_21,P0_22,P0_23,P0_30,P0_31,P0_32,P0_33\n";

}  // namespace

TEST_F(IoTest, ReadsValidImu) {
  const auto imu = read_imu_csv(write("imu.csv", "t_ns,ax,ay\n0,0.5,-1e-3\n10000000,0.25,2\n"));
  ASSERT_EQ(imu.t_ns.size(), 2u);
  EXPECT_EQ(imu.t_ns[1], 10000000);
  EXPECT_DOUBLE_EQ(imu.accel[0](1), -1e-3);
}

TEST_F(IoTest, EmptyFixesAreAllowed) {
  EXPECT_EQ(read_fixes_csv(write("fixes.csv", "t_ns,px,py\n")).t_ns.size(), 0u);
}

TEST_F(IoTest, RejectsWrongHeader) {
  EXPECT_THROW(read_imu_csv(write("imu.csv", "t,ax,ay\n0,1,2\n")), std::runtime_error);
}

TEST_F(IoTest, RejectsWrongColumnCount) {
  EXPECT_THROW(read_imu_csv(write("imu.csv", "t_ns,ax,ay\n0,1\n")), std::runtime_error);
}

TEST_F(IoTest, RejectsNonNumericAndNonFinite) {
  EXPECT_THROW(read_imu_csv(write("imu.csv", "t_ns,ax,ay\n0,abc,2\n")), std::runtime_error);
  EXPECT_THROW(read_imu_csv(write("imu2.csv", "t_ns,ax,ay\n0,nan,2\n")), std::runtime_error);
}

TEST_F(IoTest, RejectsNonIncreasingTimestamps) {
  EXPECT_THROW(read_imu_csv(write("imu.csv", "t_ns,ax,ay\n10,1,2\n10,1,2\n")), std::runtime_error);
}

TEST_F(IoTest, ReadsInitialAndRejectsIndefiniteP0) {
  const std::string good = std::string(kInitialHeader) + "1,2,3,4,4,0,0,0,0,4,0,0,0,0,0.25,0,0,0,0,0.25\n";
  const auto init = read_initial_csv(write("initial.csv", good));
  EXPECT_DOUBLE_EQ(init.x0(3), 4.0);
  EXPECT_DOUBLE_EQ(init.P0(2, 2), 0.25);
  const std::string bad = std::string(kInitialHeader) + "1,2,3,4,4,0,0,0,0,-4,0,0,0,0,0.25,0,0,0,0,0.25\n";
  EXPECT_THROW(read_initial_csv(write("bad.csv", bad)), std::runtime_error);
}

TEST_F(IoTest, ParamsRequireKnownKeysAndValidValues) {
  const auto p = read_params(write("p.txt", "# comment\naccel_noise_std=0.05\nposition_noise_std=2\n"));
  EXPECT_DOUBLE_EQ(p.position_noise_std, 2.0);
  EXPECT_DOUBLE_EQ(p.bias_initial_std, 0.05);  // default
  EXPECT_THROW(read_params(write("q.txt", "accel_noise_sdt=0.05\nposition_noise_std=2\n")),
               std::runtime_error);
  EXPECT_THROW(read_params(write("r.txt", "accel_noise_std=0.05\n")), std::runtime_error);
  EXPECT_THROW(read_params(write("s.txt", "accel_noise_std=0.05\nposition_noise_std=0\n")),
               std::runtime_error);
}

TEST_F(IoTest, HistoryRoundTripsExactly) {
  History<4> h;
  h.label = "test";
  h.t_ns = {0, 10};
  const double tricky = 0.1 + 0.2;  // not exactly representable in short decimal
  h.x = {Vec<4>(tricky, 1e-300, -3, 4), Vec<4>(5, 6, 7, 8)};
  h.P = {Mat<4, 4>::Identity(), Mat<4, 4>::Identity() * tricky};
  h.updated = {true, false};
  h.innovation = {Vec2(1, 2), Vec2::Constant(std::nan(""))};
  h.S = {Mat2::Identity(), Mat2::Constant(std::nan(""))};
  const auto p = (dir_ / "out.csv").string();
  write_history_csv(p, h);
  std::ifstream f(p);
  std::string comment, header, row1;
  std::getline(f, comment);
  std::getline(f, header);
  std::getline(f, row1);
  EXPECT_EQ(comment, "# test");
  EXPECT_EQ(header.substr(0, 14), "t_ns,x_0,x_1,x");
  EXPECT_DOUBLE_EQ(std::stod(row1.substr(2, row1.find(',', 2) - 2)), tricky);
  EXPECT_EQ(std::stod(row1.substr(2, row1.find(',', 2) - 2)), tricky);  // bit-exact
}
