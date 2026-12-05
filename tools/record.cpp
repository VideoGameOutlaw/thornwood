// Records models trained by the native library on small 2D datasets as JSON for the web page,
// which replays them and checks its own JavaScript trainer against them.
// Usage: thornwood-record > web/src/recorded.json
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "thornwood/mathx.hpp"
#include "thornwood/model.hpp"

using namespace tw;

namespace {

struct Preset {
  std::string name;
  Matrix x;
  std::vector<double> y;
};

double clamp01(double v) { return v < 0.02 ? 0.02 : v > 0.98 ? 0.98 : v; }

Preset make(const std::string& name, size_t n, uint64_t seed) {
  Rng r(seed);
  Preset p{name, Matrix(n, 2), std::vector<double>(n)};
  const double pi = 3.14159265358979323846;
  for (size_t i = 0; i < n; ++i) {
    int c = static_cast<int>(i % 2);
    double a = r.uniform();
    double zx = r.normal();
    double zy = r.normal();
    double x, y;
    if (name == "moons") {
      double t = pi * a;
      x = c ? 1.0 - std::cos(t) : std::cos(t);
      y = c ? 0.45 - std::sin(t) : std::sin(t);
      x = 0.5 + 0.22 * (x - 0.5) + 0.03 * zx;
      y = 0.45 + 0.3 * (y - 0.0) + 0.03 * zy;
    } else if (name == "circles") {
      double rad = c ? 0.12 : 0.34;
      x = 0.5 + rad * std::cos(2 * pi * a) + 0.04 * zx;
      y = 0.5 + rad * std::sin(2 * pi * a) + 0.04 * zy;
    } else {  // xor
      double u = r.uniform();
      x = a;
      y = u;
      c = (x < 0.5) != (y < 0.5) ? 1 : 0;
      x += 0.0 * zx;
    }
    p.x.at(i, 0) = clamp01(x);
    p.x.at(i, 1) = clamp01(y);
    p.y[i] = c;
  }
  return p;
}

void num(double v) { std::printf("%.17g", v); }

}  // namespace

int main() {
  Params p;
  p.objective = Objective::Logistic;
  p.method = Method::Exact;
  p.max_depth = 3;
  p.eta = 0.3;
  p.lambda = 1;
  p.rounds = 40;
  p.threads = 1;
  std::vector<Preset> presets = {make("moons", 160, 1), make("circles", 160, 2), make("xor", 160, 3)};
  std::printf("{\"params\":{\"max_depth\":%d,\"eta\":", p.max_depth);
  num(p.eta);
  std::printf(",\"lambda\":");
  num(p.lambda);
  std::printf(",\"gamma\":0,\"min_child_weight\":1,\"rounds\":%d},\"presets\":[", p.rounds);
  for (size_t k = 0; k < presets.size(); ++k) {
    const Preset& s = presets[k];
    Model m = train(p, s.x, s.y);
    std::printf("%s\n{\"name\":\"%s\",\"points\":[", k ? "," : "", s.name.c_str());
    for (size_t i = 0; i < s.y.size(); ++i) {
      std::printf("%s[", i ? "," : "");
      num(s.x.at(i, 0));
      std::printf(",");
      num(s.x.at(i, 1));
      std::printf(",%d]", static_cast<int>(s.y[i]));
    }
    std::printf("],\n\"base\":");
    num(m.base[0]);
    std::printf(",\"trees\":[");
    for (size_t t = 0; t < m.trees.size(); ++t) {
      std::printf("%s\n[", t ? "," : "");
      const Tree& tr = m.trees[t];
      for (size_t i = 0; i < tr.nodes.size(); ++i) {
        const Node& n = tr.nodes[i];
        std::printf("%s[%d,%d,%d,", i ? "," : "", n.left, n.right, n.feature);
        num(n.threshold);
        std::printf(",");
        num(n.value);
        std::printf(",%.0f,", n.cover);
        num(n.gain);
        std::printf("]");
      }
      std::printf("]");
    }
    std::printf("]}");
  }
  std::printf("]}\n");
  return 0;
}
