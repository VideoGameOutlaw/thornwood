#pragma once
// The boosted model: a base margin per class plus trees; tree t belongs to class t % K.
#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "thornwood/data.hpp"
#include "thornwood/params.hpp"
#include "thornwood/tree.hpp"

namespace tw {

struct Model {
  Params params;  // objective, num_class and quantile_alpha matter for prediction
  int num_feature = 0;
  std::vector<double> base;  // per class
  std::vector<Tree> trees;

  int classes() const { return params.classes(); }
  int rounds() const { return classes() ? static_cast<int>(trees.size()) / classes() : 0; }
  // Raw margins for one row into out[0..K); uses the first `rounds` rounds (-1 = all).
  void margin(const double* x, double* out, int rounds = -1) const;
  // Transformed predictions, row-major n x K.
  std::vector<double> predict(const Matrix& x, bool raw = false) const;
  void save(std::ostream& out) const;
  static Model load(std::istream& in);  // throws std::runtime_error with the line number
};

struct TrainLog {
  std::vector<double> train_metric, valid_metric;
  int best_round = -1;  // 0-based round kept by early stopping (-1 when off)
};

// Trains a model. valid_x/valid_y may be null; early stopping needs them.
Model train(const Params& p, const Matrix& x, const std::vector<double>& y, const Matrix* valid_x = nullptr,
            const std::vector<double>* valid_y = nullptr, TrainLog* log = nullptr);

}  // namespace tw
