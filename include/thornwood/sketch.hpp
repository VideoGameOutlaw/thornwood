#pragma once
// Weighted quantile summary (Chen and Guestrin 2016, appendix): entries carry a value with
// lower and upper bounds on its rank. Summaries are merged and pruned, which bounds memory
// while keeping the rank error small. Histogram cut points come from the final summary.
#include <cstddef>
#include <vector>

namespace tw {

struct SketchEntry {
  double rmin, rmax, w, value;
  double rmin_next() const { return rmin + w; }
  double rmax_prev() const { return rmax - w; }
};

struct Summary {
  std::vector<SketchEntry> e;
  // Exact summary of sorted values (unit weights, duplicates merged).
  static Summary from_sorted(const std::vector<double>& sorted);
  static Summary merge(const Summary& a, const Summary& b);
  Summary prune(size_t max_size) const;
  double total() const { return e.empty() ? 0.0 : e.back().rmax; }
};

struct Cuts {
  // Per feature, increasing thresholds t_0 < t_1 < ...; bin(x) = #{t <= x}, so bin <= b means
  // x < t_b. Up to max_bin bins per feature.
  std::vector<std::vector<double>> thr;
  std::vector<int> offset;  // first histogram slot of each feature
  int total = 0;
  int bin(int f, double x) const;
};

// Builds cut points for every column of a row-major matrix. Columns with at most max_bin
// distinct values get the midpoints between them (the same thresholds exact greedy uses);
// others get the values of a summary built in blocks, merged and pruned to max_bin entries.
Cuts make_cuts(const double* x, size_t rows, size_t cols, int max_bin, class ThreadPool& pool);

}  // namespace tw
