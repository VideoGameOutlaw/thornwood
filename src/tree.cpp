#include "thornwood/tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "thornwood/plants.hpp"

namespace tw {

int Tree::leaf_index(const double* x) const {
  int i = 0;
  while (!nodes[i].leaf()) {
    const Node& n = nodes[i];
    double v = x[n.feature];
    bool left;
    if (std::isnan(v)) left = planted(kPlantMissingIgnoredAtPredict) ? false : n.default_left;
    else left = v < n.threshold;
    i = left ? n.left : n.right;
  }
  return i;
}

int Tree::depth() const {
  std::vector<int> d(nodes.size(), 0);
  int best = 0;
  for (size_t i = 0; i < nodes.size(); ++i) {  // children always come after their parent
    best = std::max(best, d[i]);
    if (!nodes[i].leaf()) d[nodes[i].left] = d[nodes[i].right] = d[i] + 1;
  }
  return best;
}

int Tree::leaves() const {
  int n = 0;
  for (const Node& x : nodes) n += x.leaf();
  return n;
}

std::string Tree::dump(const std::vector<std::string>* names) const {
  std::string out;
  char buf[256];
  // Depth-first with an explicit stack: (node, depth).
  std::vector<std::pair<int, int>> stack{{0, 0}};
  while (!stack.empty()) {
    auto [i, d] = stack.back();
    stack.pop_back();
    const Node& n = nodes[i];
    out.append(static_cast<size_t>(d) * 2, ' ');
    if (n.leaf()) {
      std::snprintf(buf, sizeof buf, "%d: leaf=%.6g cover=%.0f\n", i, n.value, n.cover);
    } else {
      std::string fname = names && n.feature < static_cast<int>(names->size()) ? (*names)[n.feature]
                                                                              : "f" + std::to_string(n.feature);
      std::snprintf(buf, sizeof buf, "%d: [%s < %.6g] yes=%d no=%d missing=%d gain=%.6g cover=%.0f\n", i,
                    fname.c_str(), n.threshold, n.left, n.right, n.default_left ? n.left : n.right, n.gain,
                    n.cover);
    }
    out += buf;
    if (!n.leaf()) {
      stack.push_back({n.right, d + 1});
      stack.push_back({n.left, d + 1});
    }
  }
  return out;
}

}  // namespace tw
