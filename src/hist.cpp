// Histogram split finding (LightGBM; XGBoost "hist"): features are bucketed once into at most
// max_bin bins; each node sums gradients per bin; a node's larger child gets its histogram as
// parent minus the smaller child (the subtraction trick). Histograms are built over fixed
// row chunks and summed in chunk order, so the result is the same for any thread count.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "thornwood/grow.hpp"
#include "thornwood/plants.hpp"

namespace tw {

HistEngine::HistEngine(const Matrix& x, int max_bin, ThreadPool& pool) : x_(x), pool_(pool) {
  cuts_ = make_cuts(x.v.data(), x.rows, x.cols, max_bin, pool);
  bins_.assign(x.rows * x.cols, kMissing);
  size_t chunks = (x.rows + kChunk - 1) / kChunk;
  pool_.run(chunks, [&](size_t c) {
    size_t end = std::min(x.rows, (c + 1) * kChunk);
    for (size_t i = c * kChunk; i < end; ++i)
      for (size_t f = 0; f < x.cols; ++f) {
        double v = x.at(i, f);
        if (!std::isnan(v)) bins_[i * x.cols + f] = static_cast<uint16_t>(cuts_.bin(static_cast<int>(f), v));
      }
  });
}

int HistEngine::new_slot() {
  if (!free_.empty()) {
    int s = free_.back();
    free_.pop_back();
    return s;
  }
  slots_.emplace_back();
  return static_cast<int>(slots_.size()) - 1;
}

void HistEngine::release(int slot) {
  slots_[slot].rows.clear();
  slots_[slot].hist.clear();
  free_.push_back(slot);
}

void HistEngine::build(const std::vector<uint32_t>& rows, std::vector<Stats>& out) {
  const size_t m = x_.cols;
  auto accumulate = [&](size_t begin, size_t end, std::vector<Stats>& dst) {
    for (size_t k = begin; k < end; ++k) {
      uint32_t r = rows[k];
      const uint16_t* br = &bins_[static_cast<size_t>(r) * m];
      double gr = g_[r], hr = h_[r];
      for (size_t f = 0; f < m; ++f) {
        if (br[f] == kMissing) continue;
        Stats& s = dst[cuts_.offset[f] + br[f]];
        s.g += gr;
        s.h += hr;
        s.c += 1;
      }
    }
  };
  out.assign(cuts_.total, Stats{});
  size_t chunks = (rows.size() + kChunk - 1) / kChunk;
  if (chunks <= 1) {
    accumulate(0, rows.size(), out);
    return;
  }
  if (partial_.size() < chunks) partial_.resize(chunks);
  pool_.run(chunks, [&](size_t c) {
    partial_[c].assign(cuts_.total, Stats{});
    accumulate(c * kChunk, std::min(rows.size(), (c + 1) * kChunk), partial_[c]);
  });
  // Fixed reduction order: every slot sums chunk 0, 1, 2, ... whatever thread does the work.
  const size_t kSpan = 512;
  size_t spans = (static_cast<size_t>(cuts_.total) + kSpan - 1) / kSpan;
  pool_.run(spans, [&](size_t sp) {
    size_t end = std::min(static_cast<size_t>(cuts_.total), (sp + 1) * kSpan);
    for (size_t b = sp * kSpan; b < end; ++b) {
      Stats acc;
      for (size_t c = 0; c < chunks; ++c) {
        acc.g += partial_[c][b].g;
        acc.h += partial_[c][b].h;
        acc.c += partial_[c][b].c;
      }
      out[b] = acc;
    }
  });
}

int HistEngine::root(const std::vector<uint32_t>& rows, const double* g, const double* h) {
  g_ = g;
  h_ = h;
  slots_.clear();
  free_.clear();
  int s = new_slot();
  slots_[s].rows = rows;
  build(slots_[s].rows, slots_[s].hist);
  return s;
}

Split HistEngine::find(int slot, const NodeCtx& n, const std::vector<char>& use_feature, const std::vector<int>& mono,
                       const Reg& reg) {
  const Slot& sl = slots_[slot];
  std::vector<Split> per(x_.cols);
  pool_.run(x_.cols, [&](size_t f) {
    if (!use_feature[f] || sl.hist.empty()) return;
    const Stats* hs = &sl.hist[cuts_.offset[f]];
    int nb = static_cast<int>(cuts_.thr[f].size()) + 1;
    Stats present;
    for (int b = 0; b < nb; ++b) {
      present.g += hs[b].g;
      present.h += hs[b].h;
      present.c += hs[b].c;
    }
    Stats miss{n.s.g - present.g, n.s.h - present.h, n.s.c - present.c};
    if (miss.c == 0) miss = Stats{};
    for (int pass = 0; pass < (miss.c > 0 ? 2 : 1); ++pass) {
      bool missing_left = pass == 1;
      Stats acc;
      for (int b = 0; b + 1 < nb; ++b) {
        acc.g += hs[b].g;
        acc.h += hs[b].h;
        acc.c += hs[b].c;
        if (acc.c == 0) continue;
        if (present.c - acc.c == 0) break;
        Stats left = acc;
        if (missing_left) {
          left.g += miss.g;
          left.h += miss.h;
          left.c += miss.c;
        }
        Stats right{n.s.g - left.g, n.s.h - left.h, n.s.c - left.c};
        bool dl = miss.c == 0 ? left.c >= right.c : missing_left;
        consider(reg, n, mono[f], left, right, static_cast<int>(f), cuts_.thr[f][b], b, dl, per[f]);
      }
    }
    // Missing rows against all present rows: bin -1, threshold -inf (as in exact.cpp).
    if (miss.c > 0 && present.c > 0)
      consider(reg, n, mono[f], miss, present, static_cast<int>(f), -std::numeric_limits<double>::infinity(), -1,
               true, per[f]);
  });
  Split best;
  for (const Split& s : per)
    if (s.valid() && s.gain > best.gain) best = s;
  return best;
}

std::pair<int, int> HistEngine::apply(int slot, const Split& s, bool need_find) {
  int ls = new_slot();
  int rs = new_slot();
  {
    Slot& p = slots_[slot];
    for (uint32_t row : p.rows) {
      uint16_t b = bins_[static_cast<size_t>(row) * x_.cols + s.feature];
      bool left = b == kMissing ? s.default_left : b <= s.bin;
      (left ? slots_[ls].rows : slots_[rs].rows).push_back(row);
    }
  }
  if (need_find) {
    bool left_small = slots_[ls].rows.size() <= slots_[rs].rows.size();
    Slot& small = slots_[left_small ? ls : rs];
    Slot& large = slots_[left_small ? rs : ls];
    const Slot& p = slots_[slot];
    build(small.rows, small.hist);
    large.hist.resize(p.hist.size());
    for (size_t b = 0; b < p.hist.size(); ++b) {
      large.hist[b].g = p.hist[b].g - small.hist[b].g;
      large.hist[b].h = p.hist[b].h - small.hist[b].h;
      large.hist[b].c = p.hist[b].c - small.hist[b].c;
    }
    if (planted(kPlantHistSubtractWrongChild)) std::swap(small.hist, large.hist);
  }
  release(slot);
  return {ls, rs};
}

}  // namespace tw
