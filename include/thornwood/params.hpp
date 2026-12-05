#pragma once
// Training parameters, settable by "key=value" strings (the CLI uses the same names).
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tw {

enum class Objective { Squared, Logistic, Softmax, Poisson, Quantile };
enum class Method { Exact, Hist };
enum class Growth { DepthWise, LeafWise };

struct Params {
  Objective objective = Objective::Squared;
  int num_class = 1;             // softmax only
  double quantile_alpha = 0.5;   // pinball loss level
  int rounds = 100;
  double eta = 0.3;              // shrinkage
  double lambda = 1.0;           // L2 on leaf weights
  double alpha = 0.0;            // L1 on leaf weights
  double gamma = 0.0;            // minimum gain to split
  double min_child_weight = 1.0; // minimum Hessian sum per child
  // Largest |leaf weight| before shrinkage; 0 = no limit. NaN = 0.7 for count:poisson (as in
  // XGBoost, so a leaf of large counts cannot jump the log-link margin), 0 otherwise.
  double max_delta_step = std::numeric_limits<double>::quiet_NaN();
  int max_depth = 6;             // 0 = a single leaf; -1 = unlimited (leaf-wise only)
  int max_leaves = 0;            // 0 = unlimited
  Growth growth = Growth::DepthWise;
  Method method = Method::Hist;
  int max_bin = 256;
  double subsample = 1.0;
  double colsample = 1.0;
  uint64_t seed = 0;
  int threads = 4;
  int early_stopping = 0;        // rounds without validation improvement; 0 = off
  std::vector<int> monotone;     // per feature: -1, 0 or +1
  double base_score = std::numeric_limits<double>::quiet_NaN();  // NaN = fit a constant

  int classes() const { return objective == Objective::Softmax ? num_class : 1; }
  double delta_limit() const {
    if (max_delta_step == max_delta_step) return max_delta_step;
    return objective == Objective::Poisson ? 0.7 : 0.0;
  }
  // Sets one parameter; returns an error message, or "" on success.
  std::string set(const std::string& key, const std::string& value);
  // Throws std::invalid_argument on an inconsistent combination.
  void validate(int num_feature) const;
};

std::string objective_name(Objective o);

}  // namespace tw
