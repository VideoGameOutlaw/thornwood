// Edge cases found in review: missing-only splits, the Poisson step limit, corrupt model files,
// CSV quoting, and parameter bounds.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "harness.hpp"
#include "thornwood/data.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/model.hpp"

using namespace tw;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string write_temp(const std::string& name, const std::string& body) {
  std::filesystem::path p = std::filesystem::temp_directory_path() / ("thornwood-test-" + name);
  std::ofstream(p, std::ios::binary) << body;
  return p.string();
}

// The message of the exception fn throws, or "" if it throws nothing (any other type: "?").
template <class E, class F>
std::string thrown(F fn) {
  try {
    fn();
  } catch (const E& e) {
    return e.what();
  } catch (...) {
    return "?";
  }
  return "";
}

}  // namespace

// A column that is 1 or missing carries all its information in the missingness. Every row
// with a value has the same value, so the only possible split is missing against present.
TEST(missing_against_present_is_a_split) {
  const size_t n = 40;
  Matrix x(n, 1);
  std::vector<double> y(n);
  for (size_t i = 0; i < n; ++i) {
    bool miss = i % 4 == 0;
    x.at(i, 0) = miss ? kNaN : 1.0;
    y[i] = miss ? 10.0 : 0.0;
  }
  for (Method method : {Method::Exact, Method::Hist}) {
    Params p;
    p.method = method;
    p.rounds = 1;
    p.eta = 1;
    p.lambda = 0;
    p.max_depth = 1;
    Model m = train(p, x, y);
    const Tree& t = m.trees[0];
    CHECK(t.nodes.size() == 3);
    if (t.nodes.size() != 3) continue;
    CHECK(t.nodes[0].feature == 0 && t.nodes[0].default_left);
    // Hand values: base 2.5, missing leaf 10 - 2.5, present leaf 0 - 2.5; gain 0.5 * (G_L^2/H_L
    // + G_R^2/H_R - G^2/H) with G_L = -75 (10 rows), G_R = 75 (30 rows), G = 0.
    CHECK_NEAR(t.nodes[0].gain, 0.5 * (75.0 * 75.0 / 10.0 + 75.0 * 75.0 / 30.0), 1e-9);
    double miss_row = kNaN, one_row = 1.0, other_row = -1e300, out = 0;
    m.margin(&miss_row, &out);
    CHECK_NEAR(out, 10.0, 1e-12);
    m.margin(&one_row, &out);
    CHECK_NEAR(out, 0.0, 1e-12);
    m.margin(&other_row, &out);  // any value, seen in training or not, is "present"
    CHECK_NEAR(out, 0.0, 1e-12);
    std::stringstream a, b;
    m.save(a);
    Model::load(a).save(b);
    CHECK(a.str() == b.str());
  }
}

// Ten rows with counts of 1000 among 990 zeros: without a step limit the first tree moves
// their log-mean by about +29 (predictions of about 10^13) and 20 rounds do not recover.
TEST(poisson_leaf_steps_are_limited) {
  const size_t n = 1000;
  Matrix x(n, 1);
  std::vector<double> y(n);
  for (size_t i = 0; i < n; ++i) {
    x.at(i, 0) = static_cast<double>(i);
    y[i] = i < 10 ? 1000.0 : 0.0;
  }
  Params p;
  p.objective = Objective::Poisson;
  p.rounds = 20;
  p.max_depth = 2;
  CHECK_NEAR(p.delta_limit(), 0.7, 0);
  TrainLog log;
  Model m = train(p, x, y, &x, &y, &log);
  double start = metric(p, std::vector<double>(n, m.base[0]), y);
  for (size_t r = 0; r < log.train_metric.size(); ++r) {
    CHECK(log.train_metric[r] < start);
    if (r > 0) CHECK(log.train_metric[r] <= log.train_metric[r - 1]);
  }
  // Each tree moves a margin by at most eta * 0.7.
  for (const Tree& t : m.trees)
    for (const Node& nd : t.nodes)
      if (nd.leaf()) CHECK(std::fabs(nd.value) <= p.eta * 0.7 + 1e-15);
  double top = 0;
  for (double v : m.predict(x)) top = std::max(top, v);
  CHECK(top > 10 && top < 1000);  // rising towards the counts of 1000 without overshooting
  // max_delta_step=0 turns the limit off and shows the blow-up the limit prevents.
  p.max_delta_step = 0;
  TrainLog unlimited;
  Model wild = train(p, x, y, &x, &y, &unlimited);
  CHECK(unlimited.train_metric[0] > start + 1e9);
  top = 0;
  for (double v : wild.predict(x)) top = std::max(top, v);
  CHECK(top > 1e9);
}

TEST(softmax_class_count_is_bounded) {
  Params p;
  p.objective = Objective::Softmax;
  p.num_class = 300;  // gradients use fixed 256-entry buffers
  p.rounds = 0;
  Matrix x(300, 1);
  std::vector<double> y(300);
  for (size_t i = 0; i < y.size(); ++i) y[i] = static_cast<double>(i);
  CHECK(!thrown<std::invalid_argument>([&] { train(p, x, y); }).empty());
  p.num_class = 256;
  CHECK(thrown<std::invalid_argument>([&] { p.validate(1); }).empty());
}

TEST(corrupt_model_files_fail_with_line_numbers) {
  const std::string head =
      "thornwood-model 1\nobjective reg:squared\nnum_class 1\nquantile_alpha 0.5\nnum_feature 1\nbase 0\n";
  auto load_error = [](const std::string& text) {
    return thrown<std::runtime_error>([&] {
      std::istringstream in(text);
      Model::load(in);
    });
  };
  // A node count far beyond the file must not try to allocate it.
  CHECK(load_error(head + "trees 1\ntree 0 nodes 999999999999\n").find("model line 8") == 0);
  CHECK(load_error(head + "trees 1\ntree 0 nodes 5000000\n0 -1 -1 -1 0 0 1 0 1\n").find("model line 9") == 0);
  CHECK(load_error("thornwood-model 1\nobjective\n").find("model line 2") == 0);
  CHECK(load_error("thornwood-model 1\nobjective multi:softmax\nnum_class 1\nquantile_alpha 0.5\n"
                   "num_feature 1\nbase 0\ntrees 0\nend\n")
            .find("model line 3") == 0);
  CHECK(load_error(head + "trees 1\ntree 0 nodes 3\n0 1 2 0 0.5 0 0 1 0\n1 -1 -1 -1 0 0 1 0 0\n"
                          "2 -1 -1 -1 0 0 2 0 0\nend\n")
            .find("model line 9") == 0);  // zero cover on a split (SHAP divides by it)
  CHECK(load_error(head + "trees 0\nend\n").empty());
}

TEST(csv_quotes_bom_crlf_and_clean_errors) {
  Matrix x;
  std::vector<double> y;
  // Byte order mark, no header, quoted numbers, CRLF, an empty quoted field (missing).
  std::string ok = write_temp("ok.csv", "\xEF\xBB\xBF" "1,\"2.5\",3\r\n0, \"\" ,-4\r\n");
  CHECK(thrown<std::exception>([&] { read_csv(ok, 0, x, y); }).empty());
  CHECK(x.rows == 2 && x.cols == 2 && y.size() == 2);
  if (x.rows == 2 && x.cols == 2) {
    CHECK(y[0] == 1 && y[1] == 0);
    CHECK(x.at(0, 0) == 2.5 && x.at(0, 1) == 3 && std::isnan(x.at(1, 0)) && x.at(1, 1) == -4);
  }
  // A quoted header with a comma inside a name is still one header line.
  std::string hdr = write_temp("hdr.csv", "\"y\",\"a, b\"\n1,2\n");
  CHECK(thrown<std::exception>([&] { read_csv(hdr, 0, x, y); }).empty());
  CHECK(x.rows == 1 && x.cols == 1 && x.at(0, 0) == 2);
  auto err = [&](const std::string& name, const std::string& body) {
    std::string path = write_temp(name, body);
    std::string e = thrown<std::runtime_error>([&] { read_csv(path, 0, x, y); });
    std::filesystem::remove(path);
    return e;
  };
  CHECK(err("hdronly.csv", "y,a,b\r\n").find("no rows") != std::string::npos);
  CHECK(err("cols.csv", "y,a\n1,2\n3,4,5\n").find(":3: expected 2 fields") != std::string::npos);
  CHECK(err("quote.csv", "1,2\n1,\"2\n").find(":2: unterminated quote") != std::string::npos);
  CHECK(err("word.csv", "1,2\n1,x\n").find(":2: not a number") != std::string::npos);
  CHECK(err("label.csv", "1,2\n,2\n").find(":2: missing label") != std::string::npos);
  std::filesystem::remove(ok);
  std::filesystem::remove(hdr);
}
