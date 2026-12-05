#!/usr/bin/env python3
"""Independent check of `thornwood explain`: reads a saved model (docs/FORMAT.md) and the CSV,
computes Shapley values by enumerating every feature subset in pure Python, and compares.

usage: shap_ref.py MODEL DATA.csv EXPLAIN_OUTPUT.csv [label_column]
"""
import math
import sys
from itertools import combinations


def load_model(path):
    lines = [l.split() for l in open(path)]
    head = {l[0]: l[1:] for l in lines[:7]}
    k = int(head["num_class"][0])
    nf = int(head["num_feature"][0])
    base = [float(v) for v in head["base"]]
    trees, i = [], 7
    while lines[i][0] == "tree":
        n = int(lines[i][3])
        nodes = []
        for row in lines[i + 1:i + 1 + n]:
            left, right, feat = int(row[1]), int(row[2]), int(row[3])
            nodes.append((left, right, feat, float(row[4]), row[5] == "1", float(row[6]), float(row[8])))
        trees.append(nodes)
        i += 1 + n
    assert lines[i][0] == "end"
    return k, nf, base, trees


def cond(tree, j, x, s):
    left, right, feat, thr, dleft, value, cover = tree[j]
    if left < 0:
        return value
    if feat in s:
        v = x[feat]
        go_left = dleft if math.isnan(v) else v < thr
        return cond(tree, left if go_left else right, x, s)
    return (tree[left][6] * cond(tree, left, x, s) + tree[right][6] * cond(tree, right, x, s)) / cover


def shapley(k, nf, base, trees, x):
    out = []
    for c in range(k):
        mine = trees[c::k]
        v = {}
        for size in range(nf + 1):
            for s in combinations(range(nf), size):
                v[frozenset(s)] = sum(cond(t, 0, x, frozenset(s)) for t in mine)
        for i in range(nf):
            phi = 0.0
            for s, val in v.items():
                if i in s:
                    continue
                w = math.factorial(len(s)) * math.factorial(nf - len(s) - 1) / math.factorial(nf)
                phi += w * (v[s | {i}] - val)
            out.append(phi)
        out.append(base[c] + v[frozenset()])
    return out


def main():
    model, data, explained = sys.argv[1:4]
    label = int(sys.argv[4]) if len(sys.argv) > 4 else -1
    k, nf, base, trees = load_model(model)
    rows = []
    for line in open(data):
        f = line.strip().split(",")
        try:
            vals = [float("nan") if t in ("", "NA", "nan") else float(t) for t in f]
        except ValueError:
            continue  # header
        if label >= 0:
            del vals[label]
        rows.append(vals)
    got = [[float(t) for t in l.split(",")] for l in open(explained) if l.strip()]
    assert len(got) == len(rows), (len(got), len(rows))
    worst = 0.0
    for x, g in zip(rows, got):
        ref = shapley(k, nf, base, trees, x)
        worst = max(worst, max(abs(a - b) for a, b in zip(ref, g)))
    print(f"{len(rows)} rows, largest difference from brute-force Shapley values: {worst:.3g}")
    # explain prints 10 significant digits, so allow print rounding.
    sys.exit(0 if worst < 1e-8 * max(1.0, max(abs(v) for r in got for v in r)) else 1)


if __name__ == "__main__":
    main()
