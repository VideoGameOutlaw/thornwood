#pragma once
// SHAP values for tree ensembles. tree_shap is the exact polynomial-time algorithm of Lundberg,
// Erion and Lee (2018, Algorithm 2); brute_force_shap enumerates every feature subset and is
// used to check it. Both use the same value function: E[f(x) | x_S] with the expectation over
// the tree's training cover (the "path-dependent" conditional expectation).
#include <vector>

#include "thornwood/model.hpp"
#include "thornwood/tree.hpp"

namespace tw {

// Adds the tree's SHAP values for row x to phi[0..num_feature).
void tree_shap(const Tree& t, const double* x, double* phi);
// The tree's expected value under its cover.
double tree_expected(const Tree& t);
// E[f(x) | x_S] for one tree; in_s[f] says whether feature f is known.
double tree_conditional(const Tree& t, const double* x, const std::vector<char>& in_s);
// Per class: num_feature SHAP values followed by the bias; out has K * (num_feature + 1) values.
// The SHAP values plus the bias add up to the raw margin.
std::vector<double> shap_values(const Model& m, const double* x);
std::vector<double> brute_force_shap(const Model& m, const double* x);

}  // namespace tw
