// Known truths about the maths: deterministic exp/log, loss derivatives by finite differences,
// a hand-computed tree, and constant models converging to the right population statistic.
#include <cmath>
#include <limits>
#include <vector>

#include "harness.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/mathx.hpp"
#include "thornwood/model.hpp"

using namespace tw;

TEST(exp_log_match_libm_closely) {
  for (double x = -700; x <= 700; x += 0.37) {
    double a = exp_det(x), b = std::exp(x);
    CHECK(std::fabs(a - b) <= 4e-16 * b);
  }
  for (double x = 1e-300; x < 1e300; x *= 3.7) CHECK_NEAR(log_det(x), std::log(x), 4e-16 * std::fabs(std::log(x)) + 1e-300);
  CHECK(log_det(1.0) == 0.0);
  CHECK(exp_det(0.0) == 1.0);
  CHECK(std::isinf(exp_det(800.0)) && exp_det(-800.0) == 0.0);
  CHECK_NEAR(log_det(5e-324), std::log(5e-324), 1e-12);
}

namespace {

Params obj(Objective o) {
  Params p;
  p.objective = o;
  if (o == Objective::Softmax) p.num_class = 3;
  p.quantile_alpha = 0.7;
  return p;
}

}  // namespace

TEST(gradients_match_finite_differences) {
  const double e = 1e-5;
  for (Objective o : {Objective::Squared, Objective::Logistic, Objective::Poisson, Objective::Quantile}) {
    Params p = obj(o);
    for (double f : {-2.3, -0.4, 0.1, 0.9, 1.7}) {
      for (double y : {0.0, 1.0, 3.0}) {
        if (o == Objective::Logistic && y > 1) continue;
        double g, h, gp, hp, gm, hm;
        grad_hess(p, &f, y, &g, &h);
        double fp = f + e, fm = f - e;
        double fd = (loss_value(p, &fp, y) - loss_value(p, &fm, y)) / (2 * e);
        CHECK_NEAR(g, fd, 1e-7 * (1 + std::fabs(fd)));
        if (o == Objective::Quantile) {
          CHECK(h == 1.0);  // surrogate: the true second derivative is 0 away from the kink
          continue;
        }
        grad_hess(p, &fp, y, &gp, &hp);
        grad_hess(p, &fm, y, &gm, &hm);
        CHECK_NEAR(h, (gp - gm) / (2 * e), 1e-7 * (1 + std::fabs(h)));
        CHECK(h > 0);
      }
    }
  }
  Params p = obj(Objective::Softmax);
  double m[3] = {0.3, -1.2, 0.8};
  for (double y : {0.0, 1.0, 2.0}) {
    double g[3], h[3];
    grad_hess(p, m, y, g, h);
    for (int k = 0; k < 3; ++k) {
      double mp[3] = {m[0], m[1], m[2]}, mm[3] = {m[0], m[1], m[2]};
      mp[k] += e;
      mm[k] -= e;
      CHECK_NEAR(g[k], (loss_value(p, mp, y) - loss_value(p, mm, y)) / (2 * e), 1e-8);
      double gp[3], hp[3], gm[3], hm[3];
      grad_hess(p, mp, y, gp, hp);
      grad_hess(p, mm, y, gm, hm);
      CHECK_NEAR(h[k], (gp[k] - gm[k]) / (2 * e), 1e-8);  // diagonal of the Hessian
    }
  }
}

namespace {

void hand_data(Matrix& x, std::vector<double>& y) {
  x = Matrix(6, 1);
  y = {1, 1, 2, 5, 5, 6};
  for (int i = 0; i < 6; ++i) x.at(i, 0) = i + 1;
}

}  // namespace

// Squared loss, base 0, lambda 1, eta 0.5: g = -y, h = 1, G = -20, H = 6.
// Split after k rows scores GL^2/(HL+1) + GR^2/(HR+1): k=1 60.67, k=2 66.13, k=3 68, k=4 56.53,
// k=5 50.67; the parent scores 400/7. Best is k=3 (x < 3.5) with gain (68 - 400/7)/2 = 38/7.
// Leaves: -GL/(HL+1) = 4/4 = 1 and 16/4 = 4, times eta = 0.5 and 2.
TEST(single_tree_equals_hand_computed) {
  Matrix x;
  std::vector<double> y;
  hand_data(x, y);
  for (Method meth : {Method::Exact, Method::Hist}) {
    Params p;
    p.base_score = 0;
    p.eta = 0.5;
    p.lambda = 1;
    p.max_depth = 1;
    p.rounds = 1;
    p.method = meth;
    Model m = train(p, x, y);
    CHECK(m.trees.size() == 1);
    const Tree& t = m.trees[0];
    CHECK(t.nodes.size() == 3);
    if (t.nodes.size() != 3) continue;
    CHECK(t.nodes[0].feature == 0);
    CHECK(t.nodes[0].threshold == 3.5);
    CHECK_NEAR(t.nodes[0].gain, 38.0 / 7.0, 1e-12);
    CHECK(t.nodes[t.nodes[0].left].value == 0.5);
    CHECK(t.nodes[t.nodes[0].right].value == 2.0);
    CHECK(t.nodes[t.nodes[0].left].cover == 3);
    double row = 1.0;
    double out;
    m.margin(&row, &out);
    CHECK(out == 0.5);
  }
  // gamma above the gain: no split; the root leaf is eta * 20/7.
  Params p;
  p.base_score = 0;
  p.eta = 0.5;
  p.max_depth = 1;
  p.rounds = 1;
  p.gamma = 5.5;
  Model m = train(p, x, y);
  CHECK(m.trees[0].nodes.size() == 1);
  CHECK_NEAR(m.trees[0].nodes[0].value, 0.5 * 20.0 / 7.0, 1e-15);
  // alpha = 2 soft-thresholds G: weight 18/7.
  p.gamma = 100;
  p.alpha = 2;
  m = train(p, x, y);
  CHECK_NEAR(m.trees[0].nodes[0].value, 0.5 * 18.0 / 7.0, 1e-15);
  // min_child_weight 4 forbids every split of six unit-Hessian rows.
  p.gamma = 0;
  p.alpha = 0;
  p.min_child_weight = 4;
  m = train(p, x, y);
  CHECK(m.trees[0].nodes.size() == 1);
}

namespace {

double constant_margin(Params p, const std::vector<double>& y) {
  Matrix x(y.size(), 1);
  for (size_t i = 0; i < y.size(); ++i) x.at(i, 0) = static_cast<double>(i % 3);
  p.max_depth = 0;
  p.base_score = 0;
  p.lambda = 0;
  p.min_child_weight = 0;
  Model m = train(p, x, y);
  double row = 0, out[8];
  m.margin(&row, out);
  return out[0];
}

}  // namespace

TEST(constant_models_reach_population_statistics) {
  std::vector<double> counts = {0, 1, 2, 3, 4, 5, 7, 1, 2, 3};  // mean 2.8
  Params p;
  p.objective = Objective::Poisson;
  p.eta = 0.5;
  p.rounds = 120;
  CHECK_NEAR(constant_margin(p, counts), std::log(2.8), 1e-9);

  std::vector<double> v = {3.1, -2, 7.5, 0.25, 9, 4.4, -1, 6, 2, 5.5, 8.25};
  std::vector<double> sorted = v;
  double q = quantile_of(sorted, 0.8);
  CHECK_NEAR(q, 7.5, 1e-15);  // 11 values: position 8 of the sorted list
  p.objective = Objective::Quantile;
  p.quantile_alpha = 0.8;
  p.rounds = 80;
  CHECK_NEAR(constant_margin(p, v), q, 1e-9);
  CHECK_NEAR(fit_base(p, v)[0], q, 0);

  p.objective = Objective::Squared;
  p.rounds = 80;
  CHECK_NEAR(constant_margin(p, v), 43.0 / 11.0, 1e-9);

  std::vector<double> b = {1, 0, 0, 1, 1, 1, 0, 1};  // mean 5/8
  p.objective = Objective::Logistic;
  p.rounds = 200;
  CHECK_NEAR(constant_margin(p, b), std::log(5.0 / 3.0), 1e-9);

  std::vector<double> c = {0, 1, 2, 2, 1, 2, 0, 2, 2, 1};  // 0.2, 0.3, 0.5
  p.objective = Objective::Softmax;
  p.num_class = 3;
  Matrix x(c.size(), 1);
  p.max_depth = 0;
  p.base_score = 0;
  p.lambda = 0;
  p.min_child_weight = 0;
  p.eta = 0.5;
  p.rounds = 300;
  Model m = train(p, x, c);
  double row = 0, out[3];
  m.margin(&row, out);
  transform(p, out);
  CHECK_NEAR(out[0], 0.2, 1e-9);
  CHECK_NEAR(out[1], 0.3, 1e-9);
  CHECK_NEAR(out[2], 0.5, 1e-9);
}

TEST(missing_values_follow_learned_default) {
  // Present values: y = 0 below 0.5, 10 above. Missing rows have y = 0, so the best split
  // sends them left with the small values.
  const size_t n = 300;
  Matrix x(n, 1);
  std::vector<double> y(n);
  Rng r(7);
  for (size_t i = 0; i < n; ++i) {
    double u = r.uniform();
    if (i % 3 == 0) {
      x.at(i, 0) = std::numeric_limits<double>::quiet_NaN();
      y[i] = 0;
    } else {
      x.at(i, 0) = u;
      y[i] = u < 0.5 ? 0 : 10;
    }
  }
  for (Method meth : {Method::Exact, Method::Hist}) {
    Params p;
    p.method = meth;
    p.base_score = 0;
    p.eta = 1;
    p.lambda = 0;
    p.max_depth = 1;
    p.rounds = 1;
    Model m = train(p, x, y);
    CHECK(m.trees[0].nodes[0].default_left);
    double nan = std::numeric_limits<double>::quiet_NaN(), hi = 0.9, out;
    m.margin(&nan, &out);
    CHECK_NEAR(out, 0.0, 1e-12);
    m.margin(&hi, &out);
    CHECK_NEAR(out, 10.0, 1e-12);
  }
}

TEST(logistic_separates_separable_data) {
  const size_t n = 400;
  Matrix x(n, 2);
  std::vector<double> y(n);
  Rng r(3);
  for (size_t i = 0; i < n; ++i) {
    x.at(i, 0) = r.uniform();
    x.at(i, 1) = r.uniform();
    y[i] = x.at(i, 0) > 0.3 ? 1 : 0;
  }
  Params p;
  p.objective = Objective::Logistic;
  p.rounds = 40;
  p.eta = 0.5;
  p.max_depth = 2;
  TrainLog log;
  Model m = train(p, x, y, nullptr, nullptr, &log);
  CHECK(log.train_metric.back() < 0.02);
  CHECK(log.train_metric.back() < log.train_metric.front());
  std::vector<double> pr = m.predict(x);
  int wrong = 0;
  for (size_t i = 0; i < n; ++i) wrong += (pr[i] > 0.5) != (y[i] > 0.5);
  CHECK(wrong == 0);
  CHECK_NEAR(auc(pr, y), 1.0, 0);
}

TEST(auc_of_known_rankings) {
  CHECK_NEAR(auc({0.1, 0.4, 0.35, 0.8}, {0, 0, 1, 1}), 0.75, 1e-15);
  CHECK_NEAR(auc({0.5, 0.5, 0.5, 0.5}, {0, 1, 0, 1}), 0.5, 1e-15);
  CHECK_NEAR(auc({1, 2, 3}, {1, 0, 0}), 0.0, 1e-15);
}
