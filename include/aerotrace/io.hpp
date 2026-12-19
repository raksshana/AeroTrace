// CSV / text I/O for the replay executable.
//
// Input directory layout (written by python/aerotrace/experiments/cpp_bridge.py):
//   imu.csv      header "t_ns,ax,ay"              one row per IMU sample
//   fixes.csv    header "t_ns,px,py"              one row per available fix
//   initial.csv  header "x0_0..x0_3,P0_00..P0_33" one row: x0 then P0 row-major
//   params.txt   "key=value" lines (FilterParams fields)
//
// Every reader validates its input and throws std::runtime_error with the file
// name and row on any problem (missing file, wrong header, wrong column count,
// non-numeric or non-finite value, non-increasing timestamps, invalid P0).
#pragma once

#include "aerotrace/types.hpp"

#include <string>
#include <vector>

namespace aerotrace {

ImuStream read_imu_csv(const std::string& path);
FixStream read_fixes_csv(const std::string& path);
InitialEstimate read_initial_csv(const std::string& path);
FilterParams read_params(const std::string& path);

// Write one row per timestep: t_ns, x_0..x_{N-1}, P_i_j (row-major), updated,
// innov_x, innov_y, S_00, S_01, S_10, S_11. Doubles use 17 significant digits
// (exact binary round trip); NaN is written as "nan".
void write_history_csv(const std::string& path, const std::string& label, int n,
                       const std::vector<std::int64_t>& t_ns,
                       const std::vector<std::vector<double>>& x_rows,
                       const std::vector<std::vector<double>>& P_rows,
                       const std::vector<bool>& updated, const std::vector<Vec2>& innovation,
                       const std::vector<Mat2>& S);

template <int N>
void write_history_csv(const std::string& path, const History<N>& h) {
  std::vector<std::vector<double>> xr, Pr;
  xr.reserve(h.x.size());
  Pr.reserve(h.P.size());
  for (std::size_t k = 0; k < h.x.size(); ++k) {
    xr.emplace_back(h.x[k].data(), h.x[k].data() + N);
    std::vector<double> p;
    p.reserve(N * N);
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) p.push_back(h.P[k](i, j));
    Pr.push_back(std::move(p));
  }
  write_history_csv(path, h.label, N, h.t_ns, xr, Pr, h.updated, h.innovation, h.S);
}

}  // namespace aerotrace
