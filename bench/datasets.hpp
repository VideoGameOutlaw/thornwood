#pragma once
// Generated datasets for the benchmarks, tests and the web page. All draws go through tw::Rng
// one value per statement, so every compiler produces the same data.
#include <cmath>
#include <cstddef>
#include <vector>

#include "thornwood/data.hpp"
#include "thornwood/mathx.hpp"

namespace tw::data {

struct Set {
  Matrix x;
  std::vector<double> y;
};

// Friedman #1: y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + N(0, 1); x5..x9 are noise.
inline Set friedman1(size_t n, uint64_t seed) {
  Rng r(seed);
  Set s{Matrix(n, 10), std::vector<double>(n)};
  const double pi = 3.14159265358979323846;
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < 10; ++j) s.x.at(i, j) = r.uniform();
    double* x = s.x.row(i);
    double noise = r.normal();
    s.y[i] = 10.0 * std::sin(pi * x[0] * x[1]) + 20.0 * (x[2] - 0.5) * (x[2] - 0.5) + 10.0 * x[3] + 5.0 * x[4] + noise;
  }
  return s;
}

// A synthetic stand-in for the HIGGS benchmark's shape: 21 "low-level" features (momenta,
// angles, tags) and 7 "high-level" derived masses. The label comes from a noisy nonlinear
// score of a few of them, so the high-level features are the most useful, as in HIGGS. It is
// not physics, and its difficulty is not that of the real data.
inline Set higgs_like(size_t n, uint64_t seed) {
  Rng r(seed);
  Set s{Matrix(n, 28), std::vector<double>(n)};
  for (size_t i = 0; i < n; ++i) {
    double* x = s.x.row(i);
    for (int j = 0; j < 21; ++j) {
      double u = r.uniform();
      double z = r.normal();
      if (j % 4 == 0) x[j] = -log_det(1.0 - u);           // pt-like, exponential
      else if (j % 4 == 1) x[j] = 2.4 * (2.0 * u - 1.0);  // eta-like
      else if (j % 4 == 2) x[j] = 3.14159 * (2.0 * u - 1.0);  // phi-like
      else x[j] = u < 0.3 ? 2.0 : 0.0;                    // b-tag-like
      if (j % 4 == 0) x[j] += 0.1 * z * z;
    }
    // Derived masses: products and sums of the low-level ones.
    x[21] = std::sqrt(x[0] * x[4] * (1.0 + std::fabs(x[1] - x[5])));
    x[22] = std::sqrt(x[8] * x[12] * (1.0 + std::fabs(x[9] - x[13])));
    x[23] = x[21] + x[22];
    x[24] = std::sqrt(x[0] + x[4] + x[8] + x[12]);
    x[25] = std::fabs(x[2] - x[6]);
    x[26] = x[3] + x[7] + x[11] + x[15];
    x[27] = std::sqrt(x[16] * x[20] + 0.01);
    double noise = r.normal();
    double score = 1.6 * std::exp(-(x[23] - 2.2) * (x[23] - 2.2)) + 0.35 * x[26] - 0.4 * std::fabs(x[25] - 3.0) +
                   0.5 * std::sin(x[1] * x[5]) + 0.3 * x[24] - 1.6 + 0.9 * noise;
    s.y[i] = score > 0 ? 1.0 : 0.0;
  }
  return s;
}

// k Gaussian blobs in d dimensions with overlapping spread; y in {0..k-1}.
inline Set blobs(size_t n, int k, int d, uint64_t seed) {
  Rng r(seed);
  std::vector<double> centers(static_cast<size_t>(k) * d);
  for (double& c : centers) c = 4.0 * (2.0 * r.uniform() - 1.0);
  Set s{Matrix(n, d), std::vector<double>(n)};
  for (size_t i = 0; i < n; ++i) {
    int c = static_cast<int>(r.below(k));
    s.y[i] = c;
    for (int j = 0; j < d; ++j) {
      double z = r.normal();
      s.x.at(i, j) = centers[c * d + j] + 1.8 * z;
    }
  }
  return s;
}

inline Set slice(const Set& s, size_t begin, size_t end) {
  Set out{Matrix(end - begin, s.x.cols), std::vector<double>(s.y.begin() + begin, s.y.begin() + end)};
  for (size_t i = begin; i < end; ++i)
    for (size_t j = 0; j < s.x.cols; ++j) out.x.at(i - begin, j) = s.x.at(i, j);
  return out;
}

}  // namespace tw::data
