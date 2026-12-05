#include "thornwood/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "thornwood/grow.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/mathx.hpp"
#include "thornwood/plants.hpp"
#include "thornwood/pool.hpp"

namespace tw {

void Model::margin(const double* x, double* out, int rounds) const {
  int k = classes();
  for (int c = 0; c < k; ++c) out[c] = base[c];
  size_t n = rounds < 0 ? trees.size() : std::min(trees.size(), static_cast<size_t>(rounds) * k);
  for (size_t t = 0; t < n; ++t) out[t % k] += trees[t].predict(x);
}

std::vector<double> Model::predict(const Matrix& x, bool raw) const {
  if (static_cast<int>(x.cols) != num_feature)
    throw std::invalid_argument("model has " + std::to_string(num_feature) + " features, data has " +
                                std::to_string(x.cols));
  int k = classes();
  std::vector<double> out(x.rows * k);
  for (size_t i = 0; i < x.rows; ++i) {
    margin(x.row(i), &out[i * k]);
    if (!raw) transform(params, &out[i * k]);
  }
  return out;
}

namespace {

// Calls fn(begin, end) over fixed row chunks in parallel. Every row is independent, so the
// results do not depend on the thread count.
void for_rows(ThreadPool& pool, size_t n, const std::function<void(size_t, size_t)>& fn) {
  const size_t kRows = 4096;
  pool.run((n + kRows - 1) / kRows, [&](size_t c) { fn(c * kRows, std::min(n, (c + 1) * kRows)); });
}

// The same value as metric(), with the per-row losses computed in parallel and summed in order.
double metric_par(ThreadPool& pool, const Params& p, const std::vector<double>& margin, const std::vector<double>& y,
                  std::vector<double>& buf) {
  int k = p.classes();
  buf.resize(y.size());
  for_rows(pool, y.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) buf[i] = loss_value(p, &margin[i * k], y[i]);
  });
  double s = 0;
  for (double v : buf) s += v;
  double mean = y.empty() ? 0.0 : s / static_cast<double>(y.size());
  return p.objective == Objective::Squared ? std::sqrt(2.0 * mean) : mean;
}

}  // namespace

Model train(const Params& p, const Matrix& x, const std::vector<double>& y, const Matrix* valid_x,
            const std::vector<double>* valid_y, TrainLog* log) {
  p.validate(static_cast<int>(x.cols));
  if (y.size() != x.rows) throw std::invalid_argument("label count does not match rows");
  if (x.rows == 0 || x.rows > 0xFFFFFFFFu) throw std::invalid_argument("need between 1 and 2^32-1 rows");
  bool has_valid = valid_x && valid_y && valid_x->rows > 0;
  if (has_valid && (valid_x->cols != x.cols || valid_y->size() != valid_x->rows))
    throw std::invalid_argument("validation set shape does not match");
  if (p.early_stopping > 0 && !has_valid) throw std::invalid_argument("early stopping needs a validation set");
  // Labels are checked here, before any parallel loop could throw.
  auto check_labels = [&](const std::vector<double>& labels) {
    for (double v : labels) {
      bool ok = std::isfinite(v);
      if (p.objective == Objective::Logistic) ok = ok && v >= 0 && v <= 1;
      if (p.objective == Objective::Poisson) ok = ok && v >= 0;
      if (p.objective == Objective::Softmax) ok = ok && v >= 0 && v < p.num_class && v == std::floor(v);
      if (!ok) throw std::invalid_argument("label " + std::to_string(v) + " is not valid for " + objective_name(p.objective));
    }
  };
  check_labels(y);
  if (has_valid) check_labels(*valid_y);
  const size_t n = x.rows, m = x.cols;
  const int k = p.classes();
  ThreadPool pool(p.threads);
  std::unique_ptr<Engine> eng;
  if (p.method == Method::Exact) eng = std::make_unique<ExactEngine>(x, pool);
  else eng = std::make_unique<HistEngine>(x, p.max_bin, pool);

  Model model;
  model.params = p;
  model.num_feature = static_cast<int>(m);
  model.base = std::isnan(p.base_score) ? fit_base(p, y) : std::vector<double>(k, p.base_score);
  std::vector<double> margin(n * k), vmargin;
  for (size_t i = 0; i < n; ++i)
    for (int c = 0; c < k; ++c) margin[i * k + c] = model.base[c];
  if (has_valid) {
    vmargin.resize(valid_x->rows * k);
    for (size_t i = 0; i < valid_x->rows; ++i)
      for (int c = 0; c < k; ++c) vmargin[i * k + c] = model.base[c];
  }
  TrainLog local;
  TrainLog& lg = log ? *log : local;
  lg = TrainLog{};
  double best = std::numeric_limits<double>::infinity();
  Rng rng(p.seed);
  std::vector<double> g, h, resid, lossbuf;
  std::vector<uint32_t> rows;
  std::vector<char> use(m, 1);
  std::vector<int> perm(m);
  for (int round = 0; round < p.rounds; ++round) {
    g.resize(n * k);
    h.resize(n * k);
    for_rows(pool, n, [&](size_t b, size_t e) {
      double gi[256], hi[256];
      for (size_t i = b; i < e; ++i) {
        grad_hess(p, &margin[i * k], y[i], gi, hi);
        for (int c = 0; c < k; ++c) {
          g[c * n + i] = gi[c];
          h[c * n + i] = hi[c];
        }
      }
    });
    rows.clear();
    for (size_t i = 0; i < n; ++i)
      if (p.subsample >= 1.0 || rng.uniform() < p.subsample) rows.push_back(static_cast<uint32_t>(i));
    if (rows.empty()) rows.push_back(static_cast<uint32_t>(rng.below(n)));
    if (p.colsample < 1.0) {
      size_t want = std::max<size_t>(1, static_cast<size_t>(std::ceil(p.colsample * static_cast<double>(m))));
      for (size_t f = 0; f < m; ++f) perm[f] = static_cast<int>(f);
      for (size_t f = 0; f < want; ++f) std::swap(perm[f], perm[f + rng.below(m - f)]);
      std::fill(use.begin(), use.end(), 0);
      for (size_t f = 0; f < want; ++f) use[perm[f]] = 1;
    }
    double eta = (round == 0 && planted(kPlantNoShrinkFirstTree)) ? 1.0 : p.eta;
    for (int c = 0; c < k; ++c) {
      GrowResult gr = grow_tree(*eng, p, eta, rows, &g[c * n], &h[c * n], use);
      if (p.objective == Objective::Quantile) {
        // Newton steps are meaningless for the pinball loss (zero Hessian), so each leaf is
        // refitted to the alpha-quantile of its residuals, as in LightGBM.
        for (size_t id = 0; id < gr.tree.nodes.size(); ++id) {
          if (!gr.tree.nodes[id].leaf() || gr.leaf_rows[id].empty()) continue;
          resid.clear();
          for (uint32_t r : gr.leaf_rows[id]) resid.push_back(y[r] - margin[r * k + c]);
          double q = std::clamp(quantile_of(resid, p.quantile_alpha), gr.lo[id], gr.hi[id]);
          gr.tree.nodes[id].value = eta * q;
        }
      }
      const Tree& tree = gr.tree;
      for_rows(pool, n, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) margin[i * k + c] += tree.predict(x.row(i));
      });
      if (has_valid)
        for_rows(pool, valid_x->rows, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) vmargin[i * k + c] += tree.predict(valid_x->row(i));
        });
      model.trees.push_back(std::move(gr.tree));
    }
    lg.train_metric.push_back(metric_par(pool, p, margin, y, lossbuf));
    if (has_valid) {
      double vm = metric_par(pool, p, vmargin, *valid_y, lossbuf);
      lg.valid_metric.push_back(vm);
      if (p.early_stopping > 0) {
        if (vm < best) {
          best = vm;
          lg.best_round = round;
        } else if (round - lg.best_round >= p.early_stopping) {
          break;
        }
      }
    }
  }
  if (p.early_stopping > 0 && lg.best_round >= 0) model.trees.resize(static_cast<size_t>(lg.best_round + 1) * k);
  return model;
}

// ---- text format (docs/FORMAT.md) ----

namespace {

std::string num(double v) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

}  // namespace

void Model::save(std::ostream& out) const {
  out << "thornwood-model 1\n";
  out << "objective " << objective_name(params.objective) << "\n";
  out << "num_class " << classes() << "\n";
  out << "quantile_alpha " << num(params.quantile_alpha) << "\n";
  out << "num_feature " << num_feature << "\n";
  out << "base";
  for (double b : base) out << " " << num(b);
  out << "\n";
  out << "trees " << trees.size() << "\n";
  for (size_t t = 0; t < trees.size(); ++t) {
    const Tree& tr = trees[t];
    out << "tree " << t << " nodes " << tr.nodes.size() << "\n";
    for (size_t i = 0; i < tr.nodes.size(); ++i) {
      const Node& n = tr.nodes[i];
      out << i << " " << n.left << " " << n.right << " " << n.feature << " " << num(n.threshold) << " "
          << (n.default_left ? 1 : 0) << " " << num(n.value) << " " << num(n.gain) << " " << num(n.cover) << "\n";
    }
  }
  out << "end\n";
}

Model Model::load(std::istream& in) {
  Model m;
  std::string line;
  int lineno = 0;
  auto fail = [&](const std::string& why) {
    throw std::runtime_error("model line " + std::to_string(lineno) + ": " + why);
  };
  auto next = [&](const std::string& key) {
    if (!std::getline(in, line)) fail("unexpected end of file, wanted " + key);
    ++lineno;
    std::istringstream ss(line);
    std::string word;
    ss >> word;
    if (word != key) fail("expected '" + key + "'");
    std::string rest;
    std::getline(ss, rest);
    return rest;
  };
  auto to_d = [&](const std::string& s) {
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0') fail("not a number: " + s);
    return v;
  };
  auto to_i = [&](const std::string& s) {
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0') fail("not an integer: " + s);
    return v;
  };
  auto words = [](const std::string& s) {
    std::istringstream ss(s);
    std::vector<std::string> w;
    std::string x;
    while (ss >> x) w.push_back(x);
    return w;
  };
  auto one = [&](const std::string& key) {
    std::vector<std::string> w = words(next(key));
    if (w.size() != 1) fail("expected one value after '" + key + "'");
    return w[0];
  };
  if (one("thornwood-model") != "1") fail("unsupported version");
  std::string err = m.params.set("objective", one("objective"));
  if (!err.empty()) fail(err);
  long nc = to_i(one("num_class"));
  bool softmax = m.params.objective == Objective::Softmax;
  if (softmax ? nc < 2 || nc > 256 : nc != 1) fail("num_class must be 1, or 2 to 256 for multi:softmax");
  m.params.num_class = static_cast<int>(nc);
  m.params.quantile_alpha = to_d(one("quantile_alpha"));
  long nf = to_i(one("num_feature"));
  if (nf < 0 || nf > (1L << 30)) fail("bad num_feature");
  m.num_feature = static_cast<int>(nf);
  int k = m.classes();
  for (const std::string& w : words(next("base"))) m.base.push_back(to_d(w));
  if (static_cast<int>(m.base.size()) != k) fail("base needs one value per class");
  long nt = to_i(one("trees"));
  if (nt < 0 || nt % k != 0) fail("tree count must be a multiple of the class count");
  for (long t = 0; t < nt; ++t) {
    std::vector<std::string> hw = words(next("tree"));
    if (hw.size() != 3 || to_i(hw[0]) != t || hw[1] != "nodes") fail("bad tree header");
    long nn = to_i(hw[2]);
    if (nn < 1 || nn > (1L << 30)) fail("bad node count");
    Tree tr;
    for (long i = 0; i < nn; ++i) {  // grown line by line: a corrupt count cannot allocate
      if (!std::getline(in, line)) fail("unexpected end of file in tree");
      ++lineno;
      std::vector<std::string> w = words(line);
      if (w.size() != 9 || to_i(w[0]) != i) fail("bad node line");
      Node& n = tr.nodes.emplace_back();
      n.left = static_cast<int>(to_i(w[1]));
      n.right = static_cast<int>(to_i(w[2]));
      n.feature = static_cast<int>(to_i(w[3]));
      n.threshold = to_d(w[4]);
      n.default_left = to_i(w[5]) != 0;
      n.value = to_d(w[6]);
      n.gain = to_d(w[7]);
      n.cover = to_d(w[8]);
      bool leaf = n.left < 0;
      if (leaf != (n.right < 0)) fail("node has one child");
      if (!leaf && (n.left <= i || n.right <= i || n.left >= nn || n.right >= nn || n.feature < 0 ||
                    n.feature >= m.num_feature))
        fail("bad child or feature index");
      if (!leaf && !(n.cover > 0)) fail("internal node needs a positive cover");
    }
    m.trees.push_back(std::move(tr));
  }
  next("end");
  return m;
}

}  // namespace tw
