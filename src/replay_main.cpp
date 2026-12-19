// aerotrace_replay: run one estimator over a replay directory and write its history.
//
//   aerotrace_replay --input DIR --estimator {dead_reckoning|kalman|bias_kalman} --output FILE
//
// DIR contains imu.csv, fixes.csv, initial.csv and params.txt (see io.hpp).
// The executable receives only estimator inputs: there is no ground truth in
// the replay directory format.
//
// Exit codes: 0 success, 1 invalid input data, 2 usage error.

#include "aerotrace/io.hpp"
#include "aerotrace/models.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <string>

namespace {

int usage(const char* msg) {
  std::fprintf(stderr,
               "error: %s\nusage: aerotrace_replay --input DIR "
               "--estimator {dead_reckoning|kalman|bias_kalman} --output FILE\n",
               msg);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string input, estimator, output;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) return usage(("missing value for " + a).c_str());
    if (a == "--input") input = argv[++i];
    else if (a == "--estimator") estimator = argv[++i];
    else if (a == "--output") output = argv[++i];
    else return usage(("unknown argument " + a).c_str());
  }
  if (input.empty() || estimator.empty() || output.empty()) {
    return usage("--input, --estimator and --output are required");
  }
  if (estimator != "dead_reckoning" && estimator != "kalman" && estimator != "bias_kalman") {
    return usage(("unknown estimator '" + estimator + "'").c_str());
  }

  try {
    using namespace aerotrace;
    const ImuStream imu = read_imu_csv(input + "/imu.csv");
    const InitialEstimate init = read_initial_csv(input + "/initial.csv");
    const FilterParams params = read_params(input + "/params.txt");
    const FixStream fixes = read_fixes_csv(input + "/fixes.csv");

    const auto t0 = std::chrono::steady_clock::now();
    if (estimator == "dead_reckoning") {
      const auto h = run_dead_reckoning(imu, init, params);
      const auto t1 = std::chrono::steady_clock::now();
      write_history_csv(output, h);
      std::printf("estimator=%s steps=%zu replay_us=%.1f\n", estimator.c_str(), imu.t_ns.size(),
                  std::chrono::duration<double, std::micro>(t1 - t0).count());
    } else if (estimator == "kalman") {
      const auto h = run_kalman_filter(imu, fixes, init, params);
      const auto t1 = std::chrono::steady_clock::now();
      write_history_csv(output, h);
      std::printf("estimator=%s steps=%zu replay_us=%.1f\n", estimator.c_str(), imu.t_ns.size(),
                  std::chrono::duration<double, std::micro>(t1 - t0).count());
    } else {
      const auto h = run_bias_kalman_filter(imu, fixes, init, params);
      const auto t1 = std::chrono::steady_clock::now();
      write_history_csv(output, h);
      std::printf("estimator=%s steps=%zu replay_us=%.1f\n", estimator.c_str(), imu.t_ns.size(),
                  std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
