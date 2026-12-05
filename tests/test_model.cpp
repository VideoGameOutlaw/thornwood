// Model behaviour: save/load, early stopping, subsampling, SHAP against brute force.
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "datasets.hpp"
#include "harness.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/model.hpp"
#include "thornwood/shap.hpp"

using namespace tw;

namespace {

std::string text(const Model& m) {
  std::ostringstream o;
  m.save(o);
  return o.str();
}

data::Set with_missing(size_t n, int d, uint64_t seed) {
  Rng r(seed);
  data::Set s{Matrix(n, d), std::vector<double>(n)};
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < d; ++j) s.x.at(i, j) = r.uniform();
    double* x = s.x.row(i);
    double noise = r.normal();
    s.y[i] = std::sin(4 * x[0]) + x[1] * x[2] + (d > 3 ? x[3] * x[3] : 0) + 0.1 * noise;
    for (int j = 0; j < d; ++j)
      if (r.uniform() < 0.1) x[j] = std::numeric_limits<double>::quiet_NaN();
  }
  return s;
}

}  // namespace

TEST(save_load_round_trip_is_exact) {
  data::Set s = with_missing(600, 5, 1);
  for (Objective o : {Objective::Squared, Objective::Softmax}) {
    Params p;
    p.objective = o;
    p.num_class = 3;
    std::vector<double> y = s.y;
    if (o == Objective::Softmax)
      for (double& v : y) v = v < 0.3 ? 0 : v < 0.9 ? 1 : 2;
    p.rounds = 10;
    Model m = train(p, s.x, y);
    std::string a = text(m);
    std::istringstream in(a);
    Model back = Model::load(in);
    CHECK(text(back) == a);
    std::vector<double> pa = m.predict(s.x), pb = back.predict(s.x);
    CHECK(pa == pb);
  }
  std::istringstream bad("thornwood-model 1\nobjective reg:squared\nnum_class 1\nquantile_alpha 0.5\n"
                         "num_feature 2\nbase 0\ntrees 1\ntree 0 nodes 3\n0 1 2 5 0.5 0 0 0 1\n");
  bool threw = false;
  try {
    Model::load(bad);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("line 9") != std::string::npos;
  }
  CHECK(threw);
}

TEST(early_stopping_keeps_the_best_round) {
  data::Set all = data::friedman1(800, 8);
  Rng noise(99);
  for (double& v : all.y) v += 3.0 * noise.normal();  // heavy noise
  data::Set tr = data::slice(all, 0, 400), va = data::slice(all, 400, 800);
  Params p;
  p.rounds = 400;
  p.max_depth = 6;
  p.lambda = 0;
  p.eta = 0.3;
  p.early_stopping = 10;
  TrainLog log;
  Model m = train(p, tr.x, tr.y, &va.x, &va.y, &log);
  CHECK(log.best_round >= 0 && log.best_round < 390);
  CHECK(static_cast<int>(log.valid_metric.size()) == log.best_round + 11);
  CHECK(m.rounds() == log.best_round + 1);
  double best = *std::min_element(log.valid_metric.begin(), log.valid_metric.end());
  CHECK(best == log.valid_metric[log.best_round]);
  std::vector<double> pr = m.predict(va.x);
  double se = 0;
  for (size_t i = 0; i < pr.size(); ++i) se += (pr[i] - va.y[i]) * (pr[i] - va.y[i]);
  CHECK_NEAR(std::sqrt(se / pr.size()), best, 1e-9);
}

TEST(subsampling_is_seeded_and_column_sampling_limits_features) {
  data::Set s = data::friedman1(1000, 3);
  Params p;
  p.rounds = 5;
  p.subsample = 0.5;
  p.colsample = 0.3;
  p.seed = 1;
  std::string a = text(train(p, s.x, s.y));
  CHECK(a == text(train(p, s.x, s.y)));
  p.seed = 2;
  Model m = train(p, s.x, s.y);
  CHECK(a != text(m));
  for (const Tree& t : m.trees) {
    std::set<int> used;
    double root_cover = t.nodes[0].cover;
    for (const Node& n : t.nodes)
      if (!n.leaf()) used.insert(n.feature);
    CHECK(used.size() <= 3);
    CHECK(root_cover > 400 && root_cover < 600);  // about half the rows
  }
}

namespace {

double check_shap(const Model& m, const Matrix& x, size_t rows) {
  double worst = 0;
  int k = m.classes(), f = m.num_feature;
  for (size_t i = 0; i < rows; ++i) {
    std::vector<double> a = shap_values(m, x.row(i)), b = brute_force_shap(m, x.row(i));
    std::vector<double> mg(k);
    m.margin(x.row(i), mg.data());
    for (size_t j = 0; j < a.size(); ++j) worst = std::max(worst, std::fabs(a[j] - b[j]));
    for (int c = 0; c < k; ++c) {
      double sum = 0;
      for (int j = 0; j <= f; ++j) sum += a[c * (f + 1) + j];
      worst = std::max(worst, std::fabs(sum - mg[c]));  // additivity
    }
  }
  return worst;
}

}  // namespace

TEST(tree_shap_matches_brute_force_shapley_values) {
  data::Set s = with_missing(400, 5, 17);
  for (Method meth : {Method::Exact, Method::Hist}) {
    for (Growth gr : {Growth::DepthWise, Growth::LeafWise}) {
      Params p;
      p.method = meth;
      p.growth = gr;
      p.max_depth = gr == Growth::DepthWise ? 5 : -1;  // deeper than the feature count: repeats
      p.max_leaves = gr == Growth::LeafWise ? 20 : 0;
      p.rounds = 6;
      p.subsample = 0.8;
      Model m = train(p, s.x, s.y);
      CHECK(check_shap(m, s.x, 40) <= 1e-9);
    }
  }
  // Multiclass and a single deep tree on three features.
  data::Set c = with_missing(300, 4, 23);
  for (double& v : c.y) v = v < 0.4 ? 0 : v < 1.0 ? 1 : 2;
  Params p;
  p.objective = Objective::Softmax;
  p.num_class = 3;
  p.rounds = 4;
  CHECK(check_shap(train(p, c.x, c.y), c.x, 30) <= 1e-9);
  data::Set d = with_missing(500, 3, 29);
  Params q;
  q.max_depth = 8;
  q.rounds = 1;
  q.lambda = 0;
  q.min_child_weight = 0;
  Model deep = train(q, d.x, d.y);
  CHECK(deep.trees[0].depth() >= 6);
  CHECK(check_shap(deep, d.x, 50) <= 1e-9);
  // A hand-checkable case: one split on feature 1. phi_1 = f(x) - E[f], phi_0 = 0.
  Matrix x(4, 2);
  std::vector<double> y = {0, 0, 4, 4};
  for (int i = 0; i < 4; ++i) {
    x.at(i, 0) = i % 2;
    x.at(i, 1) = i;
  }
  Params h;
  h.max_depth = 1;
  h.rounds = 1;
  h.eta = 1;
  h.lambda = 0;
  h.base_score = 0;
  Model hm = train(h, x, y);
  std::vector<double> sv = shap_values(hm, x.row(3));
  CHECK_NEAR(sv[0], 0, 1e-15);
  CHECK_NEAR(sv[1], 2, 1e-15);
  CHECK_NEAR(sv[2], 2, 1e-15);
}

TEST(invalid_parameters_are_rejected) {
  data::Set s = data::friedman1(50, 1);
  auto rejects = [&](auto setup) {
    Params p;
    setup(p);
    try {
      train(p, s.x, s.y);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  CHECK(rejects([](Params& p) { p.max_bin = 300; }));
  CHECK(rejects([](Params& p) { p.monotone = {1}; }));
  CHECK(rejects([](Params& p) { p.early_stopping = 3; }));
  CHECK(rejects([](Params& p) { p.objective = Objective::Softmax; p.num_class = 1; }));
  CHECK(rejects([](Params& p) { p.max_depth = -1; }));
  CHECK(rejects([](Params& p) { p.objective = Objective::Softmax; p.num_class = 3; }));  // labels are not 0..2
  CHECK(rejects([](Params& p) { p.objective = Objective::Logistic; }));
  Params p;
  CHECK(p.set("objective", "count:poisson").empty());
  CHECK(!p.set("objective", "nope").empty());
  CHECK(p.set("monotone", "1,0,-1").empty() && p.monotone.size() == 3);
}
