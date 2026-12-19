#include "aerotrace/io.hpp"

#include "aerotrace/linear_kf.hpp"

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace aerotrace {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& msg) {
  throw std::runtime_error(path + ": " + msg);
}

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::string cell;
  std::istringstream ss(line);
  while (std::getline(ss, cell, sep)) out.push_back(cell);
  if (!line.empty() && line.back() == sep) out.emplace_back();
  return out;
}

std::string strip(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

double parse_double(const std::string& cell, const std::string& path, std::size_t row) {
  const std::string s = strip(cell);
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || end != s.c_str() + s.size() || errno == ERANGE) {
    fail(path, "row " + std::to_string(row) + ": not a number: '" + s + "'");
  }
  if (!std::isfinite(v)) fail(path, "row " + std::to_string(row) + ": non-finite value");
  return v;
}

std::int64_t parse_int64(const std::string& cell, const std::string& path, std::size_t row) {
  const std::string s = strip(cell);
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(s.c_str(), &end, 10);
  if (s.empty() || end != s.c_str() + s.size() || errno == ERANGE) {
    fail(path, "row " + std::to_string(row) + ": not an integer timestamp: '" + s + "'");
  }
  return static_cast<std::int64_t>(v);
}

// Read a CSV with an exact expected header; returns data rows (header excluded).
std::vector<std::vector<std::string>> read_csv(const std::string& path,
                                               const std::vector<std::string>& header) {
  std::ifstream f(path);
  if (!f) fail(path, "cannot open file");
  std::string line;
  if (!std::getline(f, line)) fail(path, "file is empty");
  auto got = split(strip(line), ',');
  for (auto& c : got) c = strip(c);
  if (got != header) {
    std::string want;
    for (std::size_t i = 0; i < header.size(); ++i) want += (i ? "," : "") + header[i];
    fail(path, "unexpected header; expected '" + want + "'");
  }
  std::vector<std::vector<std::string>> rows;
  std::size_t row = 1;
  while (std::getline(f, line)) {
    ++row;
    if (strip(line).empty()) continue;
    auto cells = split(strip(line), ',');
    if (cells.size() != header.size()) {
      fail(path, "row " + std::to_string(row) + ": expected " + std::to_string(header.size()) +
                     " columns, got " + std::to_string(cells.size()));
    }
    rows.push_back(std::move(cells));
  }
  return rows;
}

// Read a "t_ns,<a>,<b>" file into timestamps and 2-vectors, validating ordering.
std::pair<std::vector<std::int64_t>, std::vector<Vec2>> read_xy_stream(const std::string& path,
                                                                        const std::string& a,
                                                                        const std::string& b,
                                                                        bool allow_empty) {
  const auto rows = read_csv(path, {"t_ns", a, b});
  if (rows.empty() && !allow_empty) fail(path, "no data rows");
  std::vector<std::int64_t> t_ns;
  std::vector<Vec2> xy;
  t_ns.reserve(rows.size());
  xy.reserve(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::size_t r = i + 2;  // 1-based line number in the file
    t_ns.push_back(parse_int64(rows[i][0], path, r));
    xy.emplace_back(parse_double(rows[i][1], path, r), parse_double(rows[i][2], path, r));
  }
  try {
    check_increasing(t_ns, path);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
  return {std::move(t_ns), std::move(xy)};
}

std::string fmt(double v) {
  if (std::isnan(v)) return "nan";
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

}  // namespace

ImuStream read_imu_csv(const std::string& path) {
  auto [t_ns, accel] = read_xy_stream(path, "ax", "ay", false);
  return ImuStream{std::move(t_ns), std::move(accel)};
}

FixStream read_fixes_csv(const std::string& path) {
  auto [t_ns, pos] = read_xy_stream(path, "px", "py", true);
  return FixStream{std::move(t_ns), std::move(pos)};
}

InitialEstimate read_initial_csv(const std::string& path) {
  std::vector<std::string> header;
  for (int i = 0; i < 4; ++i) header.push_back("x0_" + std::to_string(i));
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) header.push_back("P0_" + std::to_string(i) + std::to_string(j));
  const auto rows = read_csv(path, header);
  if (rows.size() != 1) fail(path, "expected exactly one data row");
  InitialEstimate init;
  for (int i = 0; i < 4; ++i) init.x0(i) = parse_double(rows[0][i], path, 2);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) init.P0(i, j) = parse_double(rows[0][4 + 4 * i + j], path, 2);
  if (!init.P0.isApprox(init.P0.transpose(), 1e-12)) fail(path, "P0 must be symmetric");
  if (init.P0.llt().info() != Eigen::Success) fail(path, "P0 must be positive definite");
  return init;
}

FilterParams read_params(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail(path, "cannot open file");
  std::map<std::string, double*> fields;
  FilterParams p;
  fields["accel_noise_std"] = &p.accel_noise_std;
  fields["position_noise_std"] = &p.position_noise_std;
  fields["model_accel_std"] = &p.model_accel_std;
  fields["bias_initial_std"] = &p.bias_initial_std;
  fields["bias_rw_std"] = &p.bias_rw_std;
  std::map<std::string, bool> seen;
  std::string line;
  std::size_t row = 0;
  while (std::getline(f, line)) {
    ++row;
    line = strip(line);
    if (line.empty() || line[0] == '#') continue;
    const auto eq = line.find('=');
    if (eq == std::string::npos) fail(path, "line " + std::to_string(row) + ": expected key=value");
    const std::string key = strip(line.substr(0, eq));
    auto it = fields.find(key);
    if (it == fields.end()) fail(path, "line " + std::to_string(row) + ": unknown key '" + key + "'");
    *it->second = parse_double(line.substr(eq + 1), path, row);
    seen[key] = true;
  }
  for (const char* req : {"accel_noise_std", "position_noise_std"}) {
    if (!seen.count(req)) fail(path, std::string("missing required key '") + req + "'");
  }
  if (p.accel_noise_std < 0 || p.model_accel_std < 0 || p.bias_rw_std < 0) {
    fail(path, "noise standard deviations must be >= 0");
  }
  if (p.position_noise_std <= 0 || p.bias_initial_std <= 0) {
    fail(path, "position_noise_std and bias_initial_std must be > 0");
  }
  return p;
}

void write_history_csv(const std::string& path, const std::string& label, int n,
                       const std::vector<std::int64_t>& t_ns,
                       const std::vector<std::vector<double>>& x_rows,
                       const std::vector<std::vector<double>>& P_rows,
                       const std::vector<bool>& updated, const std::vector<Vec2>& innovation,
                       const std::vector<Mat2>& S) {
  std::ofstream f(path);
  if (!f) fail(path, "cannot open file for writing");
  f << "# " << label << "\n";
  f << "t_ns";
  for (int i = 0; i < n; ++i) f << ",x_" << i;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) f << ",P_" << i << "_" << j;
  f << ",updated,innov_x,innov_y,S_00,S_01,S_10,S_11\n";
  for (std::size_t k = 0; k < t_ns.size(); ++k) {
    f << t_ns[k];
    for (double v : x_rows[k]) f << ',' << fmt(v);
    for (double v : P_rows[k]) f << ',' << fmt(v);
    f << ',' << (updated[k] ? 1 : 0) << ',' << fmt(innovation[k](0)) << ',' << fmt(innovation[k](1));
    f << ',' << fmt(S[k](0, 0)) << ',' << fmt(S[k](0, 1)) << ',' << fmt(S[k](1, 0)) << ','
      << fmt(S[k](1, 1)) << '\n';
  }
  if (!f) fail(path, "write failed");
}

}  // namespace aerotrace
