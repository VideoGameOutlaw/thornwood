#include "thornwood/sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "thornwood/plants.hpp"
#include "thornwood/pool.hpp"

namespace tw {

Summary Summary::from_sorted(const std::vector<double>& sorted) {
  Summary s;
  double rank = 0;
  size_t i = 0;
  while (i < sorted.size()) {
    size_t j = i;
    while (j < sorted.size() && sorted[j] == sorted[i]) ++j;
    double w = static_cast<double>(j - i);
    s.e.push_back({rank, rank + w, w, sorted[i]});
    rank += w;
    i = j;
  }
  return s;
}

// Merge: an entry of one summary gets, from the other summary, the rank bounds of the gap it
// falls into (the paper's r~min/r~max of a value absent from that summary).
Summary Summary::merge(const Summary& a, const Summary& b) {
  Summary out;
  out.e.reserve(a.e.size() + b.e.size());
  size_t i = 0, j = 0;
  double aprev_rmin = 0, bprev_rmin = 0;
  while (i < a.e.size() && j < b.e.size()) {
    const SketchEntry& x = a.e[i];
    const SketchEntry& y = b.e[j];
    if (x.value == y.value) {
      out.e.push_back({x.rmin + y.rmin, x.rmax + y.rmax, x.w + y.w, x.value});
      aprev_rmin = x.rmin_next();
      bprev_rmin = y.rmin_next();
      ++i;
      ++j;
    } else if (x.value < y.value) {
      out.e.push_back({x.rmin + bprev_rmin, x.rmax + y.rmax_prev(), x.w, x.value});
      aprev_rmin = x.rmin_next();
      ++i;
    } else {
      out.e.push_back({y.rmin + aprev_rmin, y.rmax + x.rmax_prev(), y.w, y.value});
      bprev_rmin = y.rmin_next();
      ++j;
    }
  }
  double btotal = b.total(), atotal = a.total();
  for (; i < a.e.size(); ++i) {
    const SketchEntry& x = a.e[i];
    out.e.push_back({x.rmin + bprev_rmin, x.rmax + btotal, x.w, x.value});
  }
  for (; j < b.e.size(); ++j) {
    const SketchEntry& y = b.e[j];
    out.e.push_back({y.rmin + aprev_rmin, y.rmax + atotal, y.w, y.value});
  }
  return out;
}

// Prune: keep the first and last entries and, for each of max_size-2 evenly spaced target
// ranks, the entry whose rank interval is closest to it.
Summary Summary::prune(size_t max_size) const {
  if (e.size() <= max_size || max_size < 2) return *this;
  Summary out;
  double begin = e.front().rmax;
  double range = e.back().rmin - e.front().rmax;
  size_t n = max_size - 1;
  out.e.push_back(e.front());
  size_t i = 1, last = 0;
  for (size_t k = 1; k < n; ++k) {
    double dx2 = 2.0 * ((static_cast<double>(k) * range) / static_cast<double>(n) + begin);
    while (i < e.size() - 1 && dx2 >= e[i + 1].rmax + e[i + 1].rmin) ++i;
    if (i == e.size() - 1) break;
    if (dx2 < e[i].rmin_next() + e[i + 1].rmax_prev()) {
      if (i != last) {
        out.e.push_back(e[i]);
        last = i;
      }
    } else if (i + 1 != last) {
      out.e.push_back(e[i + 1]);
      last = i + 1;
    }
  }
  if (last != e.size() - 1) out.e.push_back(e.back());
  return out;
}

int Cuts::bin(int f, double x) const {
  const std::vector<double>& t = thr[f];
  auto it = planted(kPlantBinLowerBound) ? std::lower_bound(t.begin(), t.end(), x)
                                         : std::upper_bound(t.begin(), t.end(), x);
  return static_cast<int>(it - t.begin());
}

Cuts make_cuts(const double* x, size_t rows, size_t cols, int max_bin, ThreadPool& pool) {
  const size_t kBlock = 4096;
  const size_t limit = static_cast<size_t>(max_bin) * 8;
  Cuts c;
  c.thr.assign(cols, {});
  pool.run(cols, [&](size_t f) {
    Summary s;
    bool exact = true;  // no entry has been dropped yet
    std::vector<double> block;
    for (size_t start = 0; start < rows; start += kBlock) {
      size_t end = std::min(rows, start + kBlock);
      block.clear();
      for (size_t i = start; i < end; ++i) {
        double v = x[i * cols + f];
        if (!std::isnan(v)) block.push_back(v);
      }
      std::sort(block.begin(), block.end());
      s = Summary::merge(s, Summary::from_sorted(block));
      if (s.e.size() > limit) {
        s = s.prune(limit);
        exact = false;
      }
    }
    std::vector<double>& t = c.thr[f];
    if (exact && s.e.size() <= static_cast<size_t>(max_bin)) {
      // Few distinct values: thresholds halfway between neighbours, like exact greedy.
      for (size_t k = 0; k + 1 < s.e.size(); ++k) {
        double a = s.e[k].value, b = s.e[k + 1].value;
        double mid = a + (b - a) / 2.0;
        t.push_back(mid > a ? mid : b);
      }
    } else {
      Summary p = s.prune(static_cast<size_t>(max_bin));
      for (size_t k = 1; k < p.e.size(); ++k) t.push_back(p.e[k].value);
    }
  });
  c.offset.resize(cols);
  c.total = 0;
  for (size_t f = 0; f < cols; ++f) {
    c.offset[f] = c.total;
    c.total += static_cast<int>(c.thr[f].size()) + 1;
  }
  return c;
}

}  // namespace tw
