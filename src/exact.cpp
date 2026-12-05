// Exact greedy split finding (Chen and Guestrin 2016, Algorithms 1 and 3): every feature's
// non-missing rows are kept sorted by value; a scan tries every boundary between distinct
// values, once with the missing rows on the right and once with them on the left.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "thornwood/grow.hpp"

namespace tw {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
}  // namespace

ExactEngine::ExactEngine(const Matrix& x, ThreadPool& pool) : x_(x), pool_(pool), order_(x.cols), mark_(x.rows, 0) {
  pool_.run(x.cols, [&](size_t f) {
    std::vector<uint32_t>& o = order_[f];
    for (size_t i = 0; i < x.rows; ++i)
      if (!std::isnan(x.at(i, f))) o.push_back(static_cast<uint32_t>(i));
    std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) {
      double va = x.at(a, f), vb = x.at(b, f);
      return va < vb || (va == vb && a < b);
    });
  });
}

int ExactEngine::new_slot() {
  if (!free_.empty()) {
    int s = free_.back();
    free_.pop_back();
    return s;
  }
  slots_.emplace_back();
  return static_cast<int>(slots_.size()) - 1;
}

void ExactEngine::release(int slot) {
  slots_[slot].rows.clear();
  slots_[slot].sorted.clear();
  free_.push_back(slot);
}

int ExactEngine::root(const std::vector<uint32_t>& rows, const double* g, const double* h) {
  g_ = g;
  h_ = h;
  slots_.clear();
  free_.clear();
  int s = new_slot();
  std::fill(mark_.begin(), mark_.end(), 0);
  for (uint32_t r : rows) mark_[r] = 1;
  Slot& sl = slots_[s];
  sl.rows = rows;
  sl.sorted.assign(x_.cols, {});
  pool_.run(x_.cols, [&](size_t f) {
    for (uint32_t r : order_[f])
      if (mark_[r]) sl.sorted[f].push_back(r);
  });
  return s;
}

Split ExactEngine::find(int slot, const NodeCtx& n, const std::vector<char>& use_feature, const std::vector<int>& mono,
                        const Reg& reg) {
  const Slot& sl = slots_[slot];
  std::vector<Split> per(x_.cols);
  pool_.run(x_.cols, [&](size_t f) {
    if (!use_feature[f] || sl.sorted.empty()) return;
    const std::vector<uint32_t>& lst = sl.sorted[f];
    Stats present;
    for (uint32_t r : lst) {
      present.g += g_[r];
      present.h += h_[r];
      present.c += 1;
    }
    Stats miss{n.s.g - present.g, n.s.h - present.h, n.s.c - present.c};
    if (miss.c == 0) miss = Stats{};
    for (int pass = 0; pass < (miss.c > 0 ? 2 : 1); ++pass) {
      bool missing_left = pass == 1;
      Stats acc;
      for (size_t j = 0; j + 1 < lst.size(); ++j) {
        uint32_t r = lst[j];
        acc.g += g_[r];
        acc.h += h_[r];
        acc.c += 1;
        double v = x_.at(r, f), nv = x_.at(lst[j + 1], f);
        if (v == nv) continue;
        double mid = v + (nv - v) / 2.0;
        double thr = mid > v ? mid : nv;
        Stats left = acc;
        if (missing_left) {
          left.g += miss.g;
          left.h += miss.h;
          left.c += miss.c;
        }
        Stats right{n.s.g - left.g, n.s.h - left.h, n.s.c - left.c};
        bool dl = miss.c == 0 ? left.c >= right.c : missing_left;
        consider(reg, n, mono[f], left, right, static_cast<int>(f), thr, -1, dl, per[f]);
      }
    }
    // Missing rows against all present rows (threshold -inf sends every value right). It is
    // the only split a feature that is constant where present can make; tried last, so a
    // value boundary with the same gain wins.
    if (miss.c > 0 && present.c > 0)
      consider(reg, n, mono[f], miss, present, static_cast<int>(f), -kInf, -1, true, per[f]);
  });
  Split best;
  for (const Split& s : per)
    if (s.valid() && s.gain > best.gain) best = s;
  return best;
}

std::pair<int, int> ExactEngine::apply(int slot, const Split& s, bool need_find) {
  int ls = new_slot();
  int rs = new_slot();
  Slot& p = slots_[slot];
  Slot& l = slots_[ls];
  Slot& r = slots_[rs];
  for (uint32_t row : p.rows) {
    double v = x_.at(row, s.feature);
    bool left = std::isnan(v) ? s.default_left : v < s.threshold;
    mark_[row] = left ? 1 : 2;
    (left ? l.rows : r.rows).push_back(row);
  }
  if (need_find) {
    l.sorted.assign(x_.cols, {});
    r.sorted.assign(x_.cols, {});
    pool_.run(x_.cols, [&](size_t f) {
      for (uint32_t row : p.sorted[f]) (mark_[row] == 1 ? l.sorted[f] : r.sorted[f]).push_back(row);
    });
  }
  release(slot);
  return {ls, rs};
}

}  // namespace tw
