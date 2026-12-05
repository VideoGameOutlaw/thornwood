#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "thornwood/grow.hpp"

namespace tw {

double Reg::weight(double g, double h, double lo, double hi) const {
  double denom = h + lambda;
  if (!(denom > 0)) return 0.0;
  double t = 0;  // soft threshold of g by alpha
  if (g > alpha) t = g - alpha;
  else if (g < -alpha) t = g + alpha;
  double w = -t / denom;
  if (max_delta > 0) w = std::clamp(w, -max_delta, max_delta);
  return std::clamp(w, lo, hi);
}

double Reg::score(double g, double h, double w) const {
  return -(2.0 * g * w + (h + lambda) * w * w + 2.0 * alpha * std::fabs(w));
}

void consider(const Reg& reg, const NodeCtx& n, int mono, const Stats& l, const Stats& r, int feature,
              double threshold, int bin, bool default_left, Split& best) {
  if (l.c < 1 || r.c < 1) return;
  if (l.h < reg.min_child_weight || r.h < reg.min_child_weight) return;
  double wl = reg.weight(l.g, l.h, n.lo, n.hi);
  double wr = reg.weight(r.g, r.h, n.lo, n.hi);
  if ((mono > 0 && wl > wr) || (mono < 0 && wl < wr)) return;
  double gain = 0.5 * (reg.score(l.g, l.h, wl) + reg.score(r.g, r.h, wr) - n.parent_score) - reg.gamma;
  if (gain > best.gain) {
    best.gain = gain;
    best.feature = feature;
    best.threshold = threshold;
    best.bin = bin;
    best.default_left = default_left;
    best.left = l;
    best.right = r;
    best.wl = wl;
    best.wr = wr;
  }
}

namespace {

struct Open {
  int node, slot, depth;
  NodeCtx ctx;
  Split split;
  bool searched = false;
};

}  // namespace

GrowResult grow_tree(Engine& eng, const Params& p, double eta, const std::vector<uint32_t>& rows, const double* g,
                     const double* h, const std::vector<char>& use_feature) {
  Reg reg(p);
  std::vector<int> mono = p.monotone;
  mono.resize(use_feature.size(), 0);
  GrowResult res;
  Tree& t = res.tree;
  auto add_node = [&](const NodeCtx& ctx) {
    Node n;
    double w = reg.weight(ctx.s.g, ctx.s.h, ctx.lo, ctx.hi);
    n.value = eta * w;
    n.cover = ctx.s.c;
    t.nodes.push_back(n);
    res.leaf_rows.emplace_back();
    res.lo.push_back(ctx.lo);
    res.hi.push_back(ctx.hi);
    return static_cast<int>(t.nodes.size()) - 1;
  };
  auto make_ctx = [&](const Stats& s, double lo, double hi) {
    NodeCtx c;
    c.s = s;
    c.lo = lo;
    c.hi = hi;
    c.parent_score = reg.score(s.g, s.h, reg.weight(s.g, s.h, lo, hi));
    return c;
  };
  auto can_split = [&](int depth) { return p.max_depth < 0 || depth < p.max_depth; };
  const int limit = p.max_leaves > 0 ? p.max_leaves : INT_MAX;
  auto accept = [](const Split& s, const NodeCtx& c) {
    return s.valid() && s.gain > 1e-12 * (1.0 + std::fabs(c.parent_score));
  };

  Stats root;
  for (uint32_t r : rows) {
    root.g += g[r];
    root.h += h[r];
    root.c += 1;
  }
  Open o0;
  o0.ctx = make_ctx(root, -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
  o0.node = add_node(o0.ctx);
  o0.slot = eng.root(rows, g, h);
  o0.depth = 0;
  int leaves = 1;

  auto search = [&](Open& o) {
    o.searched = true;
    if (can_split(o.depth)) o.split = eng.find(o.slot, o.ctx, use_feature, mono, reg);
  };
  auto finish_leaf = [&](const Open& o) {
    res.leaf_rows[o.node] = eng.rows(o.slot);
    eng.release(o.slot);
  };
  // Splits o; returns its two children (not yet searched).
  auto split = [&](Open& o, std::vector<Open>& out) {
    const Split& s = o.split;
    auto [ls, rs] = eng.apply(o.slot, s, can_split(o.depth + 1));
    double llo = o.ctx.lo, lhi = o.ctx.hi, rlo = o.ctx.lo, rhi = o.ctx.hi;
    int m = mono[s.feature];
    if (m != 0) {
      double mid = (s.wl + s.wr) / 2.0;
      if (m > 0) {
        lhi = mid;
        rlo = mid;
      } else {
        llo = mid;
        rhi = mid;
      }
    }
    Open l, r;
    l.ctx = make_ctx(s.left, llo, lhi);
    r.ctx = make_ctx(s.right, rlo, rhi);
    l.node = add_node(l.ctx);
    r.node = add_node(r.ctx);
    l.slot = ls;
    r.slot = rs;
    l.depth = r.depth = o.depth + 1;
    Node& n = t.nodes[o.node];
    n.feature = s.feature;
    n.threshold = s.threshold;
    n.default_left = s.default_left;
    n.gain = s.gain;
    n.left = l.node;
    n.right = r.node;
    ++leaves;
    out.push_back(l);
    out.push_back(r);
  };

  if (p.growth == Growth::DepthWise) {
    std::vector<Open> level{o0};
    while (!level.empty()) {
      std::vector<Open> next;
      for (Open& o : level) {
        if (leaves < limit) search(o);
        if (leaves < limit && accept(o.split, o.ctx)) split(o, next);
        else finish_leaf(o);
      }
      level.swap(next);
    }
  } else {
    std::vector<Open> open{o0};
    search(open[0]);
    while (leaves < limit) {
      int best = -1;
      for (size_t i = 0; i < open.size(); ++i) {
        if (!accept(open[i].split, open[i].ctx)) continue;
        if (best < 0 || open[i].split.gain > open[best].split.gain) best = static_cast<int>(i);
      }
      if (best < 0) break;
      Open o = open[best];
      open.erase(open.begin() + best);
      std::vector<Open> kids;
      split(o, kids);
      for (Open& k : kids) {
        search(k);
        open.push_back(k);
      }
    }
    for (const Open& o : open) finish_leaf(o);
  }
  return res;
}

}  // namespace tw
