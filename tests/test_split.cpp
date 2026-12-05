// Split finding: histogram vs exact, the quantile sketch, thread-count independence,
// monotone constraints and leaf-wise growth.
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "datasets.hpp"
#include "harness.hpp"
#include "thornwood/model.hpp"
#include "thornwood/pool.hpp"
#include "thornwood/sketch.hpp"

using namespace tw;

namespace {

// Four features on a grid of 21 values (one with 10% missing), a nonlinear target.
data::Set coarse(size_t n, uint64_t seed) {
  Rng r(seed);
  data::Set s{Matrix(n, 4), std::vector<double>(n)};
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < 4; ++j) {
      double u = r.uniform();
      s.x.at(i, j) = std::floor(u * 21.0) / 20.0;
    }
    double* x = s.x.row(i);
    double noise = r.normal();
    s.y[i] = 3 * x[0] * x[1] + (x[2] > 0.5 ? 2 : 0) - x[3] + 0.2 * noise;
    if (r.uniform() < 0.1) x[1] = std::numeric_limits<double>::quiet_NaN();
  }
  return s;
}

std::string text(const Model& m) {
  std::ostringstream o;
  m.save(o);
  return o.str();
}

}  // namespace

TEST(hist_equals_exact_when_bins_cover_distinct_values) {
  data::Set s = coarse(500, 11);
  for (Growth gr : {Growth::DepthWise, Growth::LeafWise}) {
    for (Objective o : {Objective::Squared, Objective::Logistic}) {
      std::vector<double> y = s.y;
      if (o == Objective::Logistic)
        for (double& v : y) v = v > 1.5 ? 1 : 0;
      Params p;
      p.objective = o;
      p.growth = gr;
      p.max_depth = 4;
      p.max_leaves = gr == Growth::LeafWise ? 10 : 0;
      p.rounds = 6;
      p.method = Method::Exact;
      Model a = train(p, s.x, y);
      p.method = Method::Hist;
      Model b = train(p, s.x, y);
      CHECK(a.trees.size() == b.trees.size());
      for (size_t t = 0; t < a.trees.size(); ++t) {
        CHECK(a.trees[t].nodes.size() == b.trees[t].nodes.size());
        if (a.trees[t].nodes.size() != b.trees[t].nodes.size()) continue;
        for (size_t i = 0; i < a.trees[t].nodes.size(); ++i) {
          CHECK(a.trees[t].nodes[i].feature == b.trees[t].nodes[i].feature);
          CHECK(a.trees[t].nodes[i].default_left == b.trees[t].nodes[i].default_left);
          CHECK(a.trees[t].nodes[i].cover == b.trees[t].nodes[i].cover);
        }
      }
      std::vector<double> pa = a.predict(s.x, true), pb = b.predict(s.x, true);
      double worst = 0;
      for (size_t i = 0; i < pa.size(); ++i) worst = std::max(worst, std::fabs(pa[i] - pb[i]));
      CHECK(worst <= 1e-9);
    }
  }
}

TEST(sketch_summary_bounds_true_ranks) {
  Rng r(5);
  const size_t n = 50000;
  std::vector<double> v(n);
  for (double& x : v) {
    double z = r.normal();
    x = std::floor(z * 1000.0) / 100.0;  // many ties
  }
  Summary s;
  for (size_t start = 0; start < n; start += 4096) {
    std::vector<double> block(v.begin() + start, v.begin() + std::min(n, start + 4096));
    std::sort(block.begin(), block.end());
    s = Summary::merge(s, Summary::from_sorted(block)).prune(256);
  }
  std::vector<double> sorted = v;
  std::sort(sorted.begin(), sorted.end());
  CHECK(s.total() == static_cast<double>(n));
  double worst_gap = 0;
  for (size_t i = 0; i < s.e.size(); ++i) {
    const SketchEntry& e = s.e[i];
    double below = static_cast<double>(std::lower_bound(sorted.begin(), sorted.end(), e.value) - sorted.begin());
    double upto = static_cast<double>(std::upper_bound(sorted.begin(), sorted.end(), e.value) - sorted.begin());
    CHECK(e.rmin <= below + 1e-9);  // a valid summary brackets the true rank
    CHECK(upto <= e.rmax + 1e-9);
    if (i > 0) {
      CHECK(s.e[i - 1].value < e.value);
      worst_gap = std::max(worst_gap, e.rmax_prev() - s.e[i - 1].rmin_next());
    }
  }
  // Rank uncertainty between neighbours stays a small fraction of n.
  CHECK(worst_gap <= 0.03 * n);
}

TEST(histogram_bins_are_balanced_and_consistent) {
  Rng r(9);
  const size_t n = 40000;
  Matrix x(n, 2);
  for (size_t i = 0; i < n; ++i) {
    double z = r.normal();
    x.at(i, 0) = z * z;  // skewed
    x.at(i, 1) = std::floor(r.uniform() * 1000.0);  // 1000 distinct integers: cut values are data values
  }
  ThreadPool pool(2);
  Cuts c = make_cuts(x.v.data(), n, 2, 32, pool);
  for (int f = 0; f < 2; ++f) {
    const std::vector<double>& t = c.thr[f];
    CHECK(t.size() <= 31 && t.size() >= 20);
    for (size_t k = 1; k < t.size(); ++k) CHECK(t[k - 1] < t[k]);
    std::vector<double> count(t.size() + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      double v = x.at(i, f);
      int b = c.bin(f, v);
      // bin b holds exactly the values t[b-1] <= v < t[b]
      CHECK(b == 0 || t[b - 1] <= v);
      CHECK(b == static_cast<int>(t.size()) || v < t[b]);
      count[b] += 1;
    }
    double mx = *std::max_element(count.begin(), count.end());
    CHECK(mx <= 2.0 * n / static_cast<double>(t.size() + 1));
  }
}

TEST(thread_count_does_not_change_the_model) {
  data::Set s = data::friedman1(12000, 21);
  for (int i = 0; i < 12000; i += 7) s.x.at(i, 3) = std::numeric_limits<double>::quiet_NaN();
  for (Growth gr : {Growth::DepthWise, Growth::LeafWise}) {
    Params p;
    p.rounds = 8;
    p.max_depth = gr == Growth::DepthWise ? 6 : -1;
    p.max_leaves = gr == Growth::LeafWise ? 40 : 0;
    p.growth = gr;
    p.subsample = 0.8;
    p.colsample = 0.8;
    p.seed = 4;
    p.threads = 1;
    std::string one = text(train(p, s.x, s.y));
    p.threads = 4;
    std::string four = text(train(p, s.x, s.y));
    p.threads = 3;
    std::string three = text(train(p, s.x, s.y));
    CHECK(one == four);
    CHECK(one == three);
    p.method = Method::Exact;
    p.threads = 1;
    std::string e1 = text(train(p, s.x, s.y));
    p.threads = 4;
    CHECK(e1 == text(train(p, s.x, s.y)));
  }
}

namespace {

// Counts grid steps where the prediction moves against the constraint.
int violations(const Model& m, const data::Set& s, int feature, int dir) {
  int bad = 0;
  std::vector<double> row(s.x.cols);
  for (size_t b = 0; b < 40; ++b) {
    std::copy(s.x.row(b), s.x.row(b) + s.x.cols, row.begin());
    double prev = 0;
    for (int k = 0; k <= 400; ++k) {
      row[feature] = -0.05 + 1.1 * k / 400.0;
      double out;
      m.margin(row.data(), &out);
      if (k > 0 && (dir > 0 ? out < prev : out > prev)) ++bad;
      prev = out;
    }
  }
  return bad;
}

}  // namespace

TEST(monotone_constraints_hold_on_a_dense_grid) {
  Rng r(13);
  const size_t n = 3000;
  data::Set s{Matrix(n, 3), std::vector<double>(n)};
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < 3; ++j) s.x.at(i, j) = r.uniform();
    double* x = s.x.row(i);
    double noise = r.normal();
    // Increasing in x0 and decreasing in x1 overall, but with wiggles a free model follows.
    s.y[i] = 2 * x[0] + 0.5 * std::sin(12 * x[0]) - 2 * x[1] + 0.5 * std::sin(12 * x[1]) + x[2] + 0.3 * noise;
  }
  for (Method meth : {Method::Exact, Method::Hist}) {
    for (Growth gr : {Growth::DepthWise, Growth::LeafWise}) {
      Params p;
      p.method = meth;
      p.growth = gr;
      p.max_depth = gr == Growth::DepthWise ? 5 : -1;
      p.max_leaves = gr == Growth::LeafWise ? 24 : 0;
      p.rounds = 60;
      p.eta = 0.2;
      Model free = train(p, s.x, s.y);
      CHECK(violations(free, s, 0, +1) > 0);  // the test can see a violation
      CHECK(violations(free, s, 1, -1) > 0);
      p.monotone = {1, -1, 0};
      Model m = train(p, s.x, s.y);
      CHECK(violations(m, s, 0, +1) == 0);
      CHECK(violations(m, s, 1, -1) == 0);
    }
  }
}

TEST(leaf_wise_respects_leaf_budget_and_matches_full_depth_wise) {
  data::Set s = data::friedman1(2000, 2);
  Params p;
  p.growth = Growth::LeafWise;
  p.max_depth = -1;
  p.max_leaves = 8;
  p.rounds = 5;
  Model m = train(p, s.x, s.y);
  bool full = false;
  int deepest = 0;
  for (const Tree& t : m.trees) {
    CHECK(t.leaves() <= 8);
    full = full || t.leaves() == 8;
    deepest = std::max(deepest, t.depth());
  }
  CHECK(full);
  CHECK(deepest > 3);  // best-first grows unbalanced trees
  // With the budget of a full depth-3 tree and depth 3, both policies grow the same tree.
  for (Method meth : {Method::Exact, Method::Hist}) {
    p.method = meth;
    p.max_depth = 3;
    Model lw = train(p, s.x, s.y);
    p.growth = Growth::DepthWise;
    p.max_leaves = 0;
    Model dw = train(p, s.x, s.y);
    std::vector<double> a = lw.predict(s.x), b = dw.predict(s.x);
    for (size_t i = 0; i < a.size(); ++i) CHECK(a[i] == b[i]);
    p.growth = Growth::LeafWise;
    p.max_leaves = 8;
  }
}
