#include "thornwood/loss.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "thornwood/mathx.hpp"
#include "thornwood/plants.hpp"

namespace tw {

namespace {

double softplus(double f) { return std::max(f, 0.0) + log_det(1.0 + exp_det(-std::fabs(f))); }

// Softmax probabilities of margins m[0..K) into p.
void softmax(const double* m, int k, double* p) {
  double mx = m[0];
  for (int j = 1; j < k; ++j) mx = std::max(mx, m[j]);
  double s = 0;
  for (int j = 0; j < k; ++j) {
    p[j] = exp_det(m[j] - mx);
    s += p[j];
  }
  for (int j = 0; j < k; ++j) p[j] /= s;
}

int class_of(double y, int k) {
  int c = static_cast<int>(y);
  if (c < 0 || c >= k || c != y) throw std::invalid_argument("softmax label out of range: " + std::to_string(y));
  return c;
}

}  // namespace

double loss_value(const Params& p, const double* m, double y) {
  switch (p.objective) {
    case Objective::Squared: return 0.5 * (m[0] - y) * (m[0] - y);
    case Objective::Logistic: return softplus(m[0]) - y * m[0];
    case Objective::Softmax: {
      int k = p.num_class;
      double mx = m[0];
      for (int j = 1; j < k; ++j) mx = std::max(mx, m[j]);
      double s = 0;
      for (int j = 0; j < k; ++j) s += exp_det(m[j] - mx);
      return log_det(s) - (m[class_of(y, k)] - mx);
    }
    case Objective::Poisson: return exp_det(m[0]) - y * m[0];
    case Objective::Quantile: {
      double r = y - m[0];
      return r >= 0 ? p.quantile_alpha * r : (p.quantile_alpha - 1.0) * r;
    }
  }
  return 0;
}

void grad_hess(const Params& p, const double* m, double y, double* g, double* h) {
  switch (p.objective) {
    case Objective::Squared:
      g[0] = m[0] - y;
      h[0] = 1.0;
      return;
    case Objective::Logistic: {
      double q = sigmoid(m[0]);
      g[0] = q - y;
      h[0] = q * (1.0 - q);
      if (planted(kPlantLogisticHessianSign)) h[0] = -h[0];
      return;
    }
    case Objective::Softmax: {
      int k = p.num_class;
      double q[256];
      softmax(m, k, q);
      int c = class_of(y, k);
      for (int j = 0; j < k; ++j) {
        g[j] = q[j] - (j == c ? 1.0 : 0.0);
        h[j] = q[j] * (1.0 - q[j]);
      }
      return;
    }
    case Objective::Poisson: {
      double e = exp_det(m[0]);
      g[0] = e - y;
      h[0] = e;
      return;
    }
    case Objective::Quantile:
      g[0] = y < m[0] ? 1.0 - p.quantile_alpha : -p.quantile_alpha;
      h[0] = 1.0;
      return;
  }
}

double quantile_of(std::vector<double>& v, double a) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double pos = a * static_cast<double>(v.size() - 1);
  size_t lo = static_cast<size_t>(pos);
  if (lo + 1 >= v.size()) return v.back();
  double frac = pos - static_cast<double>(lo);
  return v[lo] + frac * (v[lo + 1] - v[lo]);
}

std::vector<double> fit_base(const Params& p, const std::vector<double>& y) {
  int k = p.classes();
  if (y.empty()) return std::vector<double>(k, 0.0);
  double sum = 0;
  for (double v : y) sum += v;
  double mean = sum / static_cast<double>(y.size());
  switch (p.objective) {
    case Objective::Squared: return {mean};
    case Objective::Logistic: {
      double q = std::clamp(mean, 1e-7, 1.0 - 1e-7);
      return {log_det(q / (1.0 - q))};
    }
    case Objective::Softmax: {
      std::vector<double> cnt(k, 0.0), out(k);
      for (double v : y) cnt[class_of(v, k)] += 1.0;
      for (int j = 0; j < k; ++j) out[j] = log_det(std::max(cnt[j] / static_cast<double>(y.size()), 1e-7));
      return out;
    }
    case Objective::Poisson: return {log_det(std::max(mean, 1e-7))};
    case Objective::Quantile: {
      std::vector<double> c = y;
      return {quantile_of(c, p.quantile_alpha)};
    }
  }
  return {0.0};
}

void transform(const Params& p, double* m) {
  switch (p.objective) {
    case Objective::Logistic: m[0] = sigmoid(m[0]); return;
    case Objective::Softmax: {
      double q[256];
      softmax(m, p.num_class, q);
      std::copy(q, q + p.num_class, m);
      return;
    }
    case Objective::Poisson: m[0] = exp_det(m[0]); return;
    default: return;
  }
}

double metric(const Params& p, const std::vector<double>& margin, const std::vector<double>& y) {
  int k = p.classes();
  double s = 0;
  for (size_t i = 0; i < y.size(); ++i) s += loss_value(p, &margin[i * k], y[i]);
  double mean = y.empty() ? 0.0 : s / static_cast<double>(y.size());
  return p.objective == Objective::Squared ? std::sqrt(2.0 * mean) : mean;
}

std::string metric_name(const Params& p) {
  switch (p.objective) {
    case Objective::Squared: return "rmse";
    case Objective::Logistic: return "logloss";
    case Objective::Softmax: return "mlogloss";
    case Objective::Poisson: return "poisson-nloglik";
    case Objective::Quantile: return "pinball";
  }
  return "?";
}

double auc(const std::vector<double>& score, const std::vector<double>& y) {
  size_t n = score.size();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return score[a] < score[b] || (score[a] == score[b] && a < b); });
  double pos = 0, rank_sum = 0;
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    while (j < n && score[idx[j]] == score[idx[i]]) ++j;
    double avg = (static_cast<double>(i) + static_cast<double>(j) + 1.0) / 2.0;  // 1-based mean rank
    for (size_t t = i; t < j; ++t) {
      if (y[idx[t]] > 0.5) {
        pos += 1;
        rank_sum += avg;
      }
    }
    i = j;
  }
  double neg = static_cast<double>(n) - pos;
  if (pos == 0 || neg == 0) return 0.5;
  return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg);
}

}  // namespace tw
