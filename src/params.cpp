#include "thornwood/params.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace tw {

namespace {

bool parse_double(const std::string& s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return end && *end == '\0';
}

bool parse_int(const std::string& s, long long& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  out = std::strtoll(s.c_str(), &end, 10);
  return end && *end == '\0';
}

}  // namespace

std::string objective_name(Objective o) {
  switch (o) {
    case Objective::Squared: return "reg:squared";
    case Objective::Logistic: return "binary:logistic";
    case Objective::Softmax: return "multi:softmax";
    case Objective::Poisson: return "count:poisson";
    case Objective::Quantile: return "reg:quantile";
  }
  return "?";
}

std::string Params::set(const std::string& key, const std::string& value) {
  double d = 0;
  long long i = 0;
  auto need_double = [&](double& dst) -> std::string {
    if (!parse_double(value, d)) return key + ": not a number: " + value;
    dst = d;
    return "";
  };
  auto need_int = [&](int& dst) -> std::string {
    if (!parse_int(value, i)) return key + ": not an integer: " + value;
    dst = static_cast<int>(i);
    return "";
  };
  if (key == "objective") {
    for (Objective o : {Objective::Squared, Objective::Logistic, Objective::Softmax, Objective::Poisson,
                        Objective::Quantile}) {
      if (objective_name(o) == value) {
        objective = o;
        return "";
      }
    }
    return "objective: unknown " + value;
  }
  if (key == "num_class") return need_int(num_class);
  if (key == "quantile_alpha") return need_double(quantile_alpha);
  if (key == "rounds") return need_int(rounds);
  if (key == "eta") return need_double(eta);
  if (key == "lambda") return need_double(lambda);
  if (key == "alpha") return need_double(alpha);
  if (key == "gamma") return need_double(gamma);
  if (key == "min_child_weight") return need_double(min_child_weight);
  if (key == "max_delta_step") return need_double(max_delta_step);
  if (key == "max_depth") return need_int(max_depth);
  if (key == "max_leaves") return need_int(max_leaves);
  if (key == "max_bin") return need_int(max_bin);
  if (key == "subsample") return need_double(subsample);
  if (key == "colsample") return need_double(colsample);
  if (key == "threads") return need_int(threads);
  if (key == "early_stopping") return need_int(early_stopping);
  if (key == "base_score") return need_double(base_score);
  if (key == "seed") {
    if (!parse_int(value, i) || i < 0) return "seed: not a non-negative integer: " + value;
    seed = static_cast<uint64_t>(i);
    return "";
  }
  if (key == "growth") {
    if (value == "depthwise") growth = Growth::DepthWise;
    else if (value == "leafwise") growth = Growth::LeafWise;
    else return "growth: expected depthwise or leafwise";
    return "";
  }
  if (key == "method") {
    if (value == "exact") method = Method::Exact;
    else if (value == "hist") method = Method::Hist;
    else return "method: expected exact or hist";
    return "";
  }
  if (key == "monotone") {  // comma list such as 1,0,-1
    monotone.clear();
    size_t pos = 0;
    while (pos <= value.size()) {
      size_t comma = value.find(',', pos);
      if (comma == std::string::npos) comma = value.size();
      if (!parse_int(value.substr(pos, comma - pos), i) || i < -1 || i > 1)
        return "monotone: expected a comma list of -1, 0, 1";
      monotone.push_back(static_cast<int>(i));
      pos = comma + 1;
    }
    return "";
  }
  return "unknown parameter: " + key;
}

void Params::validate(int num_feature) const {
  auto fail = [](const std::string& m) { throw std::invalid_argument(m); };
  if (objective == Objective::Softmax && (num_class < 2 || num_class > 256))
    fail("multi:softmax needs num_class in [2, 256]");
  if (!(quantile_alpha > 0 && quantile_alpha < 1)) fail("quantile_alpha must be in (0, 1)");
  if (rounds < 0) fail("rounds must be >= 0");
  if (!(eta > 0)) fail("eta must be > 0");
  if (!(lambda >= 0) || !(alpha >= 0) || !(gamma >= 0) || !(min_child_weight >= 0))
    fail("lambda, alpha, gamma and min_child_weight must be >= 0");
  if (!std::isnan(max_delta_step) && !(max_delta_step >= 0 && std::isfinite(max_delta_step)))
    fail("max_delta_step must be >= 0 and finite");
  if (max_depth < -1) fail("max_depth must be >= -1");
  if (max_depth == -1 && growth == Growth::DepthWise) fail("depth-wise growth needs max_depth >= 0");
  if (max_depth == -1 && max_leaves <= 0) fail("unlimited depth needs max_leaves");
  if (max_leaves < 0) fail("max_leaves must be >= 0");
  if (max_bin < 2 || max_bin > 256) fail("max_bin must be in [2, 256]");
  if (!(subsample > 0 && subsample <= 1) || !(colsample > 0 && colsample <= 1))
    fail("subsample and colsample must be in (0, 1]");
  if (threads < 1 || threads > 64) fail("threads must be in [1, 64]");
  if (early_stopping < 0) fail("early_stopping must be >= 0");
  if (!monotone.empty() && static_cast<int>(monotone.size()) != num_feature)
    fail("monotone needs one entry per feature");
  if (!std::isnan(base_score) && !std::isfinite(base_score)) fail("base_score must be finite");
}

}  // namespace tw
