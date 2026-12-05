#pragma once
// Deterministic exp and log built from IEEE + - * / only, so training does not depend on the
// platform libm. Also a small seeded random generator (splitmix64).
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tw {

// 2^k for k in [-1022, 1023], built from the exponent bits (exact).
inline double pow2i(int k) {
  return std::bit_cast<double>(static_cast<uint64_t>(k + 1023) << 52);
}

// exp(x) by range reduction x = k ln2 + r, |r| <= ln2/2, and a degree-13 Taylor polynomial.
// The result is scaled by 2^k in two exact halves (same steps as the JavaScript port).
inline double exp_det(double x) {
  if (x != x) return x;
  if (x > 709.0) return std::numeric_limits<double>::infinity();
  if (x < -745.0) return 0.0;
  const double ln2hi = 6.93147180369123816490e-01;
  const double ln2lo = 1.90821492927058770002e-10;
  const double invln2 = 1.44269504088896338700e+00;
  double kd = x * invln2;
  double k = static_cast<double>(static_cast<int64_t>(kd >= 0 ? kd + 0.5 : kd - 0.5));
  double r = (x - k * ln2hi) - k * ln2lo;
  double fact = 1.0;
  double c[14];
  for (int i = 0; i < 14; ++i) {
    if (i > 0) fact *= i;
    c[i] = 1.0 / fact;
  }
  double s = c[13];
  for (int i = 12; i >= 0; --i) s = s * r + c[i];
  int ki = static_cast<int>(k);
  int k1 = ki / 2;
  int k2 = ki - k1;
  return s * pow2i(k1) * pow2i(k2);
}

// log(x) from x = m 2^e, m in [sqrt(1/2), sqrt(2)), log m = 2 atanh((m-1)/(m+1)) by series.
inline double log_det(double x) {
  if (x != x || x < 0) return std::numeric_limits<double>::quiet_NaN();
  if (x == 0) return -std::numeric_limits<double>::infinity();
  if (x == std::numeric_limits<double>::infinity()) return x;
  int e = 0;
  uint64_t bits = std::bit_cast<uint64_t>(x);
  if ((bits >> 52) == 0) {  // subnormal: scale up first
    x *= pow2i(54);
    e -= 54;
    bits = std::bit_cast<uint64_t>(x);
  }
  e += static_cast<int>(bits >> 52) - 1022;
  double m = std::bit_cast<double>((bits & 0x000FFFFFFFFFFFFFull) | 0x3FE0000000000000ull);  // [0.5,1)
  if (m < 0.70710678118654752440) {
    m *= 2.0;
    e -= 1;
  }
  double f = m - 1.0;
  double s = f / (2.0 + f);
  double s2 = s * s;
  double sum = 0.0;
  for (int i = 25; i >= 3; i -= 2) sum = sum * s2 + 1.0 / i;
  sum = sum * s2 + 1.0;
  double atanh2 = 2.0 * s * sum;
  const double ln2hi = 6.93147180369123816490e-01;
  const double ln2lo = 1.90821492927058770002e-10;
  return e * ln2hi + (atanh2 + e * ln2lo);
}

inline double sigmoid(double x) { return 1.0 / (1.0 + exp_det(-x)); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  // Standard normal by the Marsaglia polar method (no trigonometry).
  double normal() {
    for (;;) {
      double u = 2.0 * uniform() - 1.0;
      double v = 2.0 * uniform() - 1.0;
      double q = u * u + v * v;
      if (q > 0.0 && q < 1.0) return u * std::sqrt(-2.0 * log_det(q) / q);
    }
  }
  uint64_t below(uint64_t n) { return next() % n; }
};

}  // namespace tw
