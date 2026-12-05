// TreeSHAP (Lundberg, Erion and Lee 2018, "Consistent individualized feature attribution for
// tree ensembles", Algorithm 2). A path holds, per unique feature on it, the fraction of
// "zero" (feature unknown: follow cover) and "one" (feature known: follow x) paths, and the
// weights of all subset sizes; EXTEND grows the path by one feature, UNWIND removes one, and
// the leaf contribution of a feature is the unwound weight sum times (one - zero) fractions.
#include "thornwood/shap.hpp"

#include <bit>
#include <cmath>
#include <vector>

#include "thornwood/plants.hpp"

namespace tw {

namespace {

struct PathElem {
  int d;
  double z, o, w;
};

void extend(PathElem* m, int l, double pz, double po, int pi) {
  m[l] = {pi, pz, po, l == 0 ? 1.0 : 0.0};
  const double off = planted(kPlantShapPathWeight) ? 2.0 : 1.0;
  for (int i = l - 1; i >= 0; --i) {
    m[i + 1].w += po * m[i].w * (i + off) / static_cast<double>(l + 1);
    m[i].w = pz * m[i].w * (l - i) / static_cast<double>(l + 1);
  }
}

// Removes element i from a path whose last index is l.
void unwind(PathElem* m, int l, int i) {
  double n = m[l].w;
  const double o = m[i].o, z = m[i].z;
  for (int j = l - 1; j >= 0; --j) {
    if (o != 0) {
      double t = m[j].w;
      m[j].w = n * (l + 1) / ((j + 1) * o);
      n = t - m[j].w * z * (l - j) / static_cast<double>(l + 1);
    } else {
      m[j].w = (m[j].w * (l + 1)) / (z * (l - j));
    }
  }
  for (int j = i; j < l; ++j) {
    m[j].d = m[j + 1].d;
    m[j].z = m[j + 1].z;
    m[j].o = m[j + 1].o;
  }
}

// Total weight of the path with element i unwound (without modifying it).
double unwound_sum(const PathElem* m, int l, int i) {
  const double o = m[i].o, z = m[i].z;
  double n = m[l].w, total = 0;
  for (int j = l - 1; j >= 0; --j) {
    if (o != 0) {
      double t = n * (l + 1) / ((j + 1) * o);
      total += t;
      n = m[j].w - t * z * ((l - j) / static_cast<double>(l + 1));
    } else {
      total += (m[j].w / z) / ((l - j) / static_cast<double>(l + 1));
    }
  }
  return total;
}

void recurse(const Tree& t, const double* x, double* phi, int j, PathElem* parent, int plen, double pz, double po,
             int pi) {
  PathElem* m = parent + plen + 1;  // this level's copy lives after the parent's
  for (int i = 0; i < plen; ++i) m[i] = parent[i];
  extend(m, plen, pz, po, pi);
  int last = plen;  // index of the last element
  const Node& n = t.nodes[j];
  if (n.leaf()) {
    for (int i = 1; i <= last; ++i) {
      double w = unwound_sum(m, last, i);
      phi[m[i].d] += w * (m[i].o - m[i].z) * n.value;
    }
    return;
  }
  double v = x[n.feature];
  bool go_left = std::isnan(v) ? n.default_left : v < n.threshold;
  int hot = go_left ? n.left : n.right;
  int cold = go_left ? n.right : n.left;
  double iz = 1, io = 1;
  for (int k = 1; k <= last; ++k) {
    if (m[k].d == n.feature) {
      iz = m[k].z;
      io = m[k].o;
      unwind(m, last, k);
      --last;
      break;
    }
  }
  double cover = n.cover;
  recurse(t, x, phi, hot, m, last + 1, iz * t.nodes[hot].cover / cover, io, n.feature);
  recurse(t, x, phi, cold, m, last + 1, iz * t.nodes[cold].cover / cover, 0.0, n.feature);
}

double expected(const Tree& t, int j) {
  const Node& n = t.nodes[j];
  if (n.leaf()) return n.value;
  return (t.nodes[n.left].cover * expected(t, n.left) + t.nodes[n.right].cover * expected(t, n.right)) / n.cover;
}

double conditional(const Tree& t, int j, const double* x, const std::vector<char>& in_s) {
  const Node& n = t.nodes[j];
  if (n.leaf()) return n.value;
  if (in_s[n.feature]) {
    double v = x[n.feature];
    bool left = std::isnan(v) ? n.default_left : v < n.threshold;
    return conditional(t, left ? n.left : n.right, x, in_s);
  }
  return (t.nodes[n.left].cover * conditional(t, n.left, x, in_s) +
          t.nodes[n.right].cover * conditional(t, n.right, x, in_s)) /
         n.cover;
}

}  // namespace

void tree_shap(const Tree& t, const double* x, double* phi) {
  int d = t.depth() + 2;
  std::vector<PathElem> buf(static_cast<size_t>(d) * (d + 1) + 4);
  recurse(t, x, phi, 0, buf.data(), 0, 1.0, 1.0, -1);
}

double tree_expected(const Tree& t) { return expected(t, 0); }

double tree_conditional(const Tree& t, const double* x, const std::vector<char>& in_s) {
  return conditional(t, 0, x, in_s);
}

std::vector<double> shap_values(const Model& m, const double* x) {
  int k = m.classes(), f = m.num_feature;
  std::vector<double> out(static_cast<size_t>(k) * (f + 1), 0.0);
  for (int c = 0; c < k; ++c) out[c * (f + 1) + f] = m.base[c];
  for (size_t t = 0; t < m.trees.size(); ++t) {
    int c = static_cast<int>(t % k);
    tree_shap(m.trees[t], x, &out[c * (f + 1)]);
    out[c * (f + 1) + f] += tree_expected(m.trees[t]);
  }
  return out;
}

std::vector<double> brute_force_shap(const Model& m, const double* x) {
  int k = m.classes(), f = m.num_feature;
  std::vector<double> out(static_cast<size_t>(k) * (f + 1), 0.0);
  // Shapley weights |S|! (M - |S| - 1)! / M!
  std::vector<double> fact(f + 1, 1.0);
  for (int i = 1; i <= f; ++i) fact[i] = fact[i - 1] * i;
  std::vector<char> in_s(f);
  for (int c = 0; c < k; ++c) {
    // v(S) for every subset, summed over the class's trees.
    std::vector<double> v(size_t{1} << f, 0.0);
    for (size_t s = 0; s < v.size(); ++s) {
      for (int i = 0; i < f; ++i) in_s[i] = (s >> i) & 1;
      for (size_t t = c; t < m.trees.size(); t += k) v[s] += tree_conditional(m.trees[t], x, in_s);
    }
    for (int i = 0; i < f; ++i) {
      double phi = 0;
      for (size_t s = 0; s < v.size(); ++s) {
        if ((s >> i) & 1) continue;
        int size = std::popcount(s);
        phi += fact[size] * fact[f - size - 1] / fact[f] * (v[s | (size_t{1} << i)] - v[s]);
      }
      out[c * (f + 1) + i] = phi;
    }
    out[c * (f + 1) + f] = m.base[c] + v[0];
  }
  return out;
}

}  // namespace tw
