// Benchmarks on generated data: train time and held-out quality for exact vs histogram split
// finding and depth-wise vs leaf-wise growth. Usage: thornwood-bench [scale] [threads]
// scale 1 = 20k/50k/20k training rows (default), smaller for a quick run (e.g. 0.1).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "datasets.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/model.hpp"

using namespace tw;

namespace {

struct Config {
  const char* name;
  Method method;
  Growth growth;
  int threads;
};

void run(const char* dataset, const data::Set& tr, const data::Set& te, Params base, const std::vector<Config>& cfgs) {
  for (const Config& c : cfgs) {
    Params p = base;
    p.method = c.method;
    p.growth = c.growth;
    p.threads = c.threads;
    if (c.growth == Growth::LeafWise) {
      p.max_depth = -1;
      p.max_leaves = 31;
    }
    auto t0 = std::chrono::steady_clock::now();
    Model m = train(p, tr.x, tr.y);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<double> pr = m.predict(te.x);
    std::vector<double> raw = m.predict(te.x, true);
    std::string quality;
    char buf[160];
    if (p.objective == Objective::Squared) {
      double se = 0;
      for (size_t i = 0; i < pr.size(); ++i) se += (pr[i] - te.y[i]) * (pr[i] - te.y[i]);
      std::snprintf(buf, sizeof buf, "RMSE %.4f", std::sqrt(se / pr.size()));
    } else if (p.objective == Objective::Logistic) {
      std::snprintf(buf, sizeof buf, "AUC %.4f, log-loss %.4f", auc(pr, te.y), metric(p, raw, te.y));
    } else {
      int k = p.num_class, right = 0;
      for (size_t i = 0; i < te.y.size(); ++i) {
        int best = 0;
        for (int j = 1; j < k; ++j)
          if (pr[i * k + j] > pr[i * k + best]) best = j;
        right += best == static_cast<int>(te.y[i]);
      }
      std::snprintf(buf, sizeof buf, "log-loss %.4f, accuracy %.4f", metric(p, raw, te.y),
                    static_cast<double>(right) / te.y.size());
    }
    quality = buf;
    std::printf("| %s | %s | %d | %.2f | %s |\n", dataset, c.name, c.threads, secs, quality.c_str());
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  int threads = argc > 2 ? std::atoi(argv[2]) : 4;
  auto n = [&](double v) { return static_cast<size_t>(v * scale); };
  std::vector<Config> cfgs = {
      {"exact, depth-wise", Method::Exact, Growth::DepthWise, threads},
      {"hist, depth-wise", Method::Hist, Growth::DepthWise, threads},
      {"hist, depth-wise", Method::Hist, Growth::DepthWise, 1},
      {"hist, leaf-wise 31", Method::Hist, Growth::LeafWise, threads},
  };
  std::printf("| data | method | threads | train s | held-out |\n|---|---|---|---|---|\n");
  Params p;
  p.rounds = 200;
  p.eta = 0.1;
  p.max_depth = 6;

  data::Set f = data::friedman1(n(20000) + n(5000), 1);
  run("Friedman #1", data::slice(f, 0, n(20000)), data::slice(f, n(20000), f.y.size()), p, cfgs);

  data::Set h = data::higgs_like(n(50000) + n(10000), 2);
  p.objective = Objective::Logistic;
  run("Higgs-like", data::slice(h, 0, n(50000)), data::slice(h, n(50000), h.y.size()), p, cfgs);

  data::Set b = data::blobs(n(20000) + n(5000), 5, 10, 3);
  p.objective = Objective::Softmax;
  p.num_class = 5;
  p.rounds = 100;
  run("Blobs (5 classes)", data::slice(b, 0, n(20000)), data::slice(b, n(20000), b.y.size()), p, cfgs);
  return 0;
}
