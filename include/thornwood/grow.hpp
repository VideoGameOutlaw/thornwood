#pragma once
// Tree growth shared by the two split finders. The grower owns the policy (depth-wise or
// leaf-wise, depth and leaf limits, monotone bounds); an engine owns the rows of each open
// node and finds its best split (exact greedy over sorted values, or over histograms).
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "thornwood/data.hpp"
#include "thornwood/params.hpp"
#include "thornwood/pool.hpp"
#include "thornwood/sketch.hpp"
#include "thornwood/tree.hpp"

namespace tw {

struct Stats {
  double g = 0, h = 0, c = 0;  // gradient sum, Hessian sum, row count
};

struct Split {
  double gain = -std::numeric_limits<double>::infinity();
  int feature = -1;
  double threshold = 0;
  int bin = -1;  // histogram engine only
  bool default_left = false;
  Stats left, right;
  double wl = 0, wr = 0;  // child weights under the parent's bounds
  bool valid() const { return feature >= 0; }
};

// Regularised leaf algebra (Chen and Guestrin 2016, eq. 5-7, with L1 and bounds).
struct Reg {
  double lambda, alpha, gamma, min_child_weight, max_delta;
  explicit Reg(const Params& p)
      : lambda(p.lambda), alpha(p.alpha), gamma(p.gamma), min_child_weight(p.min_child_weight),
        max_delta(p.delta_limit()) {}
  double weight(double g, double h, double lo, double hi) const;
  // Objective reduction of using weight w: -(2gw + (h+lambda)w^2 + 2 alpha |w|).
  double score(double g, double h, double w) const;
};

struct NodeCtx {
  Stats s;
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  double parent_score = 0;
};

// Scores one candidate partition and keeps it in best if it is better (strictly).
void consider(const Reg& reg, const NodeCtx& n, int mono, const Stats& l, const Stats& r, int feature,
              double threshold, int bin, bool default_left, Split& best);

class Engine {
 public:
  virtual ~Engine() = default;
  // Starts a tree over the given (sampled) rows; returns the root slot.
  virtual int root(const std::vector<uint32_t>& rows, const double* g, const double* h) = 0;
  virtual Split find(int slot, const NodeCtx& n, const std::vector<char>& use_feature,
                     const std::vector<int>& mono, const Reg& reg) = 0;
  // Splits the slot's rows; returns {left slot, right slot}. need_find=false when the children
  // will not be split further (their histograms can be skipped).
  virtual std::pair<int, int> apply(int slot, const Split& s, bool need_find) = 0;
  virtual const std::vector<uint32_t>& rows(int slot) const = 0;
  virtual void release(int slot) = 0;
};

class ExactEngine : public Engine {
 public:
  ExactEngine(const Matrix& x, ThreadPool& pool);
  int root(const std::vector<uint32_t>& rows, const double* g, const double* h) override;
  Split find(int slot, const NodeCtx& n, const std::vector<char>& use_feature, const std::vector<int>& mono,
             const Reg& reg) override;
  std::pair<int, int> apply(int slot, const Split& s, bool need_find) override;
  const std::vector<uint32_t>& rows(int slot) const override { return slots_[slot].rows; }
  void release(int slot) override;

 private:
  struct Slot {
    std::vector<uint32_t> rows;
    std::vector<std::vector<uint32_t>> sorted;  // per feature, non-missing rows by (value, row)
  };
  int new_slot();
  const Matrix& x_;
  ThreadPool& pool_;
  std::vector<std::vector<uint32_t>> order_;  // global presort
  std::vector<Slot> slots_;
  std::vector<int> free_;
  std::vector<char> mark_;
  const double* g_ = nullptr;
  const double* h_ = nullptr;
};

class HistEngine : public Engine {
 public:
  HistEngine(const Matrix& x, int max_bin, ThreadPool& pool);
  int root(const std::vector<uint32_t>& rows, const double* g, const double* h) override;
  Split find(int slot, const NodeCtx& n, const std::vector<char>& use_feature, const std::vector<int>& mono,
             const Reg& reg) override;
  std::pair<int, int> apply(int slot, const Split& s, bool need_find) override;
  const std::vector<uint32_t>& rows(int slot) const override { return slots_[slot].rows; }
  void release(int slot) override;
  static constexpr size_t kChunk = 2048;  // rows per partial histogram, fixed for determinism

 private:
  struct Slot {
    std::vector<uint32_t> rows;
    std::vector<Stats> hist;
  };
  int new_slot();
  void build(const std::vector<uint32_t>& rows, std::vector<Stats>& out);
  const Matrix& x_;
  ThreadPool& pool_;
  Cuts cuts_;
  std::vector<uint16_t> bins_;  // row-major, kMissing for NaN
  std::vector<Slot> slots_;
  std::vector<int> free_;
  std::vector<std::vector<Stats>> partial_;
  const double* g_ = nullptr;
  const double* h_ = nullptr;
  static constexpr uint16_t kMissing = 0xFFFF;
};

struct GrowResult {
  Tree tree;
  std::vector<std::vector<uint32_t>> leaf_rows;  // per node id (empty for internal nodes)
  std::vector<double> lo, hi;                    // monotone bounds per node
};

// Grows one tree on gradients g, h over rows. Leaf values are weights times eta.
GrowResult grow_tree(Engine& eng, const Params& p, double eta, const std::vector<uint32_t>& rows,
                     const double* g, const double* h, const std::vector<char>& use_feature);

}  // namespace tw
