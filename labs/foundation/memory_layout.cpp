#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::int64_t row_major_sum(const std::vector<float>& matrix, int n) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      sum += matrix[static_cast<std::size_t>(i) * n + j];
    }
  }
  return static_cast<std::int64_t>(sum);
}

std::int64_t col_major_walk_sum(const std::vector<float>& matrix, int n) {
  double sum = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      sum += matrix[static_cast<std::size_t>(i) * n + j];
    }
  }
  return static_cast<std::int64_t>(sum);
}

}  // namespace

int main() {
  const int n = 4096;
  std::vector<float> matrix(static_cast<std::size_t>(n) * n, 1.0f);

  auto start = Clock::now();
  const auto row_sum = row_major_sum(matrix, n);
  const double row_s = seconds_since(start);

  start = Clock::now();
  const auto col_sum = col_major_walk_sum(matrix, n);
  const double col_s = seconds_since(start);

  std::cout << "matrix: " << n << " x " << n << " float32\n";
  std::cout << "row-major walk: " << row_s << " s, checksum=" << row_sum << "\n";
  std::cout << "column walk:    " << col_s << " s, checksum=" << col_sum << "\n";
  std::cout << "column/row time ratio: " << (col_s / row_s) << "\n";
  std::cout << "Same arithmetic, different memory order. "
               "The slower walk jumps by a full row on every step.\n";
  return row_sum == col_sum ? 0 : 1;
}
