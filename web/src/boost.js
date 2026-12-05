// A JavaScript port of Thornwood's exact greedy trainer for two features and the logistic
// loss, used when you paint your own points. It follows the C++ code step for step (same
// deterministic exp and log, same summation order), so on the recorded datasets it grows the
// same trees as the native program; web/test/port.test.mjs checks that.

const view = new DataView(new ArrayBuffer(8));

function pow2i(k) {
  view.setBigUint64(0, BigInt(k + 1023) << 52n);
  return view.getFloat64(0);
}

const EXP_C = (() => {
  const c = [];
  let fact = 1;
  for (let i = 0; i < 14; i++) {
    if (i > 0) fact *= i;
    c.push(1 / fact);
  }
  return c;
})();

export function expDet(x) {
  if (x !== x) return x;
  if (x > 709) return Infinity;
  if (x < -745) return 0;
  const ln2hi = 6.93147180369123816490e-01;
  const ln2lo = 1.90821492927058770002e-10;
  const invln2 = 1.44269504088896338700e+00;
  const kd = x * invln2;
  const k = Math.trunc(kd >= 0 ? kd + 0.5 : kd - 0.5);
  const r = (x - k * ln2hi) - k * ln2lo;
  let s = EXP_C[13];
  for (let i = 12; i >= 0; i--) s = s * r + EXP_C[i];
  const k1 = Math.trunc(k / 2);
  const k2 = k - k1;
  return s * pow2i(k1) * pow2i(k2);
}

export function logDet(x) {
  if (x !== x || x < 0) return NaN;
  if (x === 0) return -Infinity;
  if (x === Infinity) return x;
  let e = 0;
  view.setFloat64(0, x);
  if ((view.getBigUint64(0) >> 52n) === 0n) {
    x *= pow2i(54);
    e -= 54;
    view.setFloat64(0, x);
  }
  const bits = view.getBigUint64(0);
  e += Number(bits >> 52n) - 1022;
  view.setBigUint64(0, (bits & 0x000FFFFFFFFFFFFFn) | 0x3FE0000000000000n);
  let m = view.getFloat64(0);
  if (m < 0.70710678118654752440) {
    m *= 2;
    e -= 1;
  }
  const f = m - 1;
  const s = f / (2 + f);
  const s2 = s * s;
  let sum = 0;
  for (let i = 25; i >= 3; i -= 2) sum = sum * s2 + 1 / i;
  sum = sum * s2 + 1;
  const atanh2 = 2 * s * sum;
  const ln2hi = 6.93147180369123816490e-01;
  const ln2lo = 1.90821492927058770002e-10;
  return e * ln2hi + (atanh2 + e * ln2lo);
}

export const sigmoid = (x) => 1 / (1 + expDet(-x));

// A tree is an array of nodes [left, right, feature, threshold, value, cover, gain]
// (left = -1 on leaves), the same layout the recorder writes.
export function predictTree(tree, x, y) {
  let i = 0;
  while (tree[i][0] >= 0) {
    const n = tree[i];
    const v = n[2] === 0 ? x : y;
    i = v < n[3] ? n[0] : n[1];
  }
  return tree[i][4];
}

export function baseScore(points) {
  let sum = 0;
  for (const p of points) sum += p[2];
  const mean = points.length ? sum / points.length : 0.5;
  const q = Math.min(Math.max(mean, 1e-7), 1 - 1e-7);
  return logDet(q / (1 - q));
}

// Incremental trainer: step() adds one tree and returns it.
export class Booster {
  constructor(points, params) {
    this.points = points;
    this.p = params;
    this.base = baseScore(points);
    this.trees = [];
    this.margin = points.map(() => this.base);
    this.order = [0, 1].map((f) =>
      points.map((_, i) => i).sort((a, b) => points[a][f] - points[b][f] || a - b));
  }

  weight(g, h) {
    const denom = h + this.p.lambda;
    if (!(denom > 0)) return 0;
    return -g / denom;
  }

  score(g, h, w) {
    return -(2 * g * w + (h + this.p.lambda) * w * w);  // alpha (L1) is 0 here
  }

  step() {
    const { points, p } = this;
    const n = points.length;
    const g = new Float64Array(n), h = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const q = sigmoid(this.margin[i]);
      g[i] = q - points[i][2];
      h[i] = q * (1 - q);
    }
    const tree = [];
    const ctx = (s) => {
      const w = this.weight(s.g, s.h);
      return { s, parent: this.score(s.g, s.h, w), w };
    };
    const addNode = (c) => {
      tree.push([-1, -1, -1, 0, p.eta * c.w, c.s.c, 0]);
      return tree.length - 1;
    };
    const root = { g: 0, h: 0, c: 0 };
    for (let i = 0; i < n; i++) {
      root.g += g[i];
      root.h += h[i];
      root.c += 1;
    }
    const rc = ctx(root);
    let level = [{ node: addNode(rc), ctx: rc, depth: 0, sorted: this.order, rows: n }];
    while (level.length) {
      const next = [];
      for (const o of level) {
        if (o.depth >= p.max_depth || n === 0) continue;
        const best = this.find(o, g, h);
        if (!best || !(best.gain > 1e-12 * (1 + Math.abs(o.ctx.parent)))) continue;
        const left = new Uint8Array(n);
        for (const r of o.sorted[best.f]) left[r] = points[r][best.f] < best.thr ? 1 : 0;
        const ls = [0, 1].map((f) => o.sorted[f].filter((r) => left[r]));
        const rs = [0, 1].map((f) => o.sorted[f].filter((r) => !left[r]));
        const lc = ctx(best.l), rcx = ctx(best.r);
        const li = addNode(lc), ri = addNode(rcx);
        const nd = tree[o.node];
        nd[0] = li;
        nd[1] = ri;
        nd[2] = best.f;
        nd[3] = best.thr;
        nd[6] = best.gain;
        next.push({ node: li, ctx: lc, depth: o.depth + 1, sorted: ls });
        next.push({ node: ri, ctx: rcx, depth: o.depth + 1, sorted: rs });
      }
      level = next;
    }
    for (let i = 0; i < n; i++) this.margin[i] += predictTree(tree, points[i][0], points[i][1]);
    this.trees.push(tree);
    return tree;
  }

  find(o, g, h) {
    const { p, points } = this;
    const S = o.ctx.s;
    let best = null;
    for (let f = 0; f < 2; f++) {
      const lst = o.sorted[f];
      if (lst.length < 2) continue;
      let ag = 0, ah = 0, ac = 0;
      for (let j = 0; j + 1 < lst.length; j++) {
        const r = lst[j];
        ag += g[r];
        ah += h[r];
        ac += 1;
        const v = points[r][f], nv = points[lst[j + 1]][f];
        if (v === nv) continue;
        const mid = v + (nv - v) / 2;
        const thr = mid > v ? mid : nv;
        const l = { g: ag, h: ah, c: ac };
        const rr = { g: S.g - ag, h: S.h - ah, c: S.c - ac };
        if (l.c < 1 || rr.c < 1) continue;
        if (l.h < p.min_child_weight || rr.h < p.min_child_weight) continue;
        const wl = this.weight(l.g, l.h), wr = this.weight(rr.g, rr.h);
        const gain = 0.5 * (this.score(l.g, l.h, wl) + this.score(rr.g, rr.h, wr) - o.ctx.parent) - p.gamma;
        if (!best || gain > best.gain) best = { gain, f, thr, l, r: rr };
      }
    }
    return best;
  }
}

export function margin(base, trees, x, y, rounds = trees.length) {
  let m = base;
  for (let t = 0; t < rounds; t++) m += predictTree(trees[t], x, y);
  return m;
}

// E[f(x) | x_S] over the tree's cover; S is a bitmask over the two features.
function conditional(tree, i, x, y, S) {
  const n = tree[i];
  if (n[0] < 0) return n[4];
  if (S & (1 << n[2])) {
    const v = n[2] === 0 ? x : y;
    return conditional(tree, v < n[3] ? n[0] : n[1], x, y, S);
  }
  const l = tree[n[0]], r = tree[n[1]];
  return (l[5] * conditional(tree, n[0], x, y, S) + r[5] * conditional(tree, n[1], x, y, S)) / n[5];
}

// Brute-force Shapley values for two features: phi_0 = ((v{0}-v{}) + (v{0,1}-v{1})) / 2, and
// so on. Used by the tests to check treeShap.
export function shapBrute(base, trees, x, y, rounds = trees.length) {
  const v = [0, 0, 0, 0];
  for (let t = 0; t < rounds; t++) for (let S = 0; S < 4; S++) v[S] += conditional(trees[t], 0, x, y, S);
  return {
    bias: base + v[0],
    phi: [((v[1] - v[0]) + (v[3] - v[2])) / 2, ((v[2] - v[0]) + (v[3] - v[1])) / 2],
    margin: base + v[3],
  };
}

// TreeSHAP (Lundberg, Erion and Lee 2018, Algorithm 2), a port of src/shap.cpp. A path element
// is { d: feature, z: zero fraction, o: one fraction, w: subset weight }.
function extend(m, l, pz, po, pi) {
  m[l] = { d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 };
  for (let i = l - 1; i >= 0; i--) {
    m[i + 1].w += po * m[i].w * (i + 1) / (l + 1);
    m[i].w = pz * m[i].w * (l - i) / (l + 1);
  }
}

function unwind(m, l, i) {
  let n = m[l].w;
  const { o, z } = m[i];
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const t = m[j].w;
      m[j].w = n * (l + 1) / ((j + 1) * o);
      n = t - m[j].w * z * (l - j) / (l + 1);
    } else {
      m[j].w = (m[j].w * (l + 1)) / (z * (l - j));
    }
  }
  for (let j = i; j < l; j++) m[j] = { ...m[j + 1], w: m[j].w };
}

function unwoundSum(m, l, i) {
  const { o, z } = m[i];
  let n = m[l].w, total = 0;
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const t = n * (l + 1) / ((j + 1) * o);
      total += t;
      n = m[j].w - t * z * ((l - j) / (l + 1));
    } else {
      total += (m[j].w / z) / ((l - j) / (l + 1));
    }
  }
  return total;
}

function recurse(tree, xy, phi, j, parent, pz, po, pi) {
  const m = parent.map((e) => ({ ...e }));
  extend(m, parent.length, pz, po, pi);
  let last = parent.length;
  const n = tree[j];
  if (n[0] < 0) {
    for (let i = 1; i <= last; i++) phi[m[i].d] += unwoundSum(m, last, i) * (m[i].o - m[i].z) * n[4];
    return;
  }
  const goLeft = xy[n[2]] < n[3];
  const hot = goLeft ? n[0] : n[1], cold = goLeft ? n[1] : n[0];
  let iz = 1, io = 1;
  for (let k = 1; k <= last; k++) {
    if (m[k].d === n[2]) {
      iz = m[k].z;
      io = m[k].o;
      unwind(m, last, k);
      last--;
      break;
    }
  }
  const path = m.slice(0, last + 1);
  recurse(tree, xy, phi, hot, path, iz * tree[hot][5] / n[5], io, n[2]);
  recurse(tree, xy, phi, cold, path, iz * tree[cold][5] / n[5], 0, n[2]);
}

function expected(tree, j) {
  const n = tree[j];
  if (n[0] < 0) return n[4];
  return (tree[n[0]][5] * expected(tree, n[0]) + tree[n[1]][5] * expected(tree, n[1])) / n[5];
}

// SHAP values of the first `rounds` trees at (x, y) by TreeSHAP, in O(leaves * depth^2) per
// tree; the bias is the base plus every tree's cover-weighted mean.
export function shap(base, trees, x, y, rounds = trees.length) {
  const phi = [0, 0];
  let bias = base;
  for (let t = 0; t < rounds; t++) {
    recurse(trees[t], [x, y], phi, 0, [], 1, 1, -1);
    bias += expected(trees[t], 0);
  }
  return { bias, phi, margin: margin(base, trees, x, y, rounds) };
}
