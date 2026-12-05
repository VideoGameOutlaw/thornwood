#pragma once
// Loss functions with first and second derivatives with respect to the raw margin.
//   squared:  l = (f - y)^2 / 2          g = f - y            h = 1
//   logistic: l = -y log p - (1-y) log(1-p), p = sigmoid(f)   g = p - y, h = p(1-p)
//   softmax:  l = -log p_y, p = softmax(f)  g_k = p_k - [y=k], h_k = p_k(1-p_k) (diagonal)
//   poisson:  l = exp(f) - y f            g = exp(f) - y       h = exp(f)
//   quantile: l = max(a(y-f), (a-1)(y-f)) g = a-1 if y<f else -a (subgradient), h = 1 (surrogate)
#include <cstddef>
#include <string>
#include <vector>

#include "thornwood/params.hpp"

namespace tw {

// Loss of one row; margin points at K = classes() values.
double loss_value(const Params& p, const double* margin, double y);
// Gradient and Hessian of one row into g[0..K), h[0..K).
void grad_hess(const Params& p, const double* margin, double y, double* g, double* h);
// The best constant margin for the labels (per class).
std::vector<double> fit_base(const Params& p, const std::vector<double>& y);
// Margin -> prediction (probability, mean count, value) for one row, in place.
void transform(const Params& p, double* margin);
// Validation metric on margins (lower is better) and its name.
double metric(const Params& p, const std::vector<double>& margin, const std::vector<double>& y);
std::string metric_name(const Params& p);
// The a-quantile of v with linear interpolation between order statistics (v is reordered).
double quantile_of(std::vector<double>& v, double a);
// Area under the ROC curve (ties count one half).
double auc(const std::vector<double>& score, const std::vector<double>& y);

}  // namespace tw
