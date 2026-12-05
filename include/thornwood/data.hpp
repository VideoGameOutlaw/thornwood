#pragma once
// A dense row-major matrix of doubles; NaN marks a missing value.
#include <cstddef>
#include <string>
#include <vector>

namespace tw {

struct Matrix {
  size_t rows = 0, cols = 0;
  std::vector<double> v;
  Matrix() = default;
  Matrix(size_t r, size_t c) : rows(r), cols(c), v(r * c, 0.0) {}
  double* row(size_t i) { return v.data() + i * cols; }
  const double* row(size_t i) const { return v.data() + i * cols; }
  double& at(size_t i, size_t j) { return v[i * cols + j]; }
  double at(size_t i, size_t j) const { return v[i * cols + j]; }
};

// Reads CSV: label in column `label_col` (or -1 for none), the other columns are features.
// Empty fields, "NA", "nan" and "?" are missing; fields may be double-quoted (RFC 4180); a UTF-8
// byte order mark and CRLF line ends are accepted. A first line that does not parse is a header.
// Throws std::runtime_error with a line number on malformed input.
void read_csv(const std::string& path, int label_col, Matrix& x, std::vector<double>& y);

}  // namespace tw
