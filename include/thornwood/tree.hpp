#pragma once
// A binary regression tree: internal nodes test x[feature] < threshold, missing values follow
// the learned default direction; leaves hold the (already shrunk) output value.
#include <cstddef>
#include <string>
#include <vector>

namespace tw {

struct Node {
  int left = -1, right = -1;  // -1 on leaves
  int feature = -1;
  double threshold = 0.0;
  bool default_left = false;
  double value = 0.0;  // leaf output (weight times eta); on internal nodes the would-be value
  double gain = 0.0;   // split gain (internal nodes)
  double cover = 0.0;  // number of training rows that reached the node
  bool leaf() const { return left < 0; }
};

struct Tree {
  std::vector<Node> nodes;
  int leaf_index(const double* x) const;
  double predict(const double* x) const { return nodes[leaf_index(x)].value; }
  int depth() const;
  int leaves() const;
  // Human-readable indented dump.
  std::string dump(const std::vector<std::string>* names = nullptr) const;
};

}  // namespace tw
