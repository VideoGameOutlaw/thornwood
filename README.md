# Thornwood

Thornwood is a gradient-boosted decision tree library in dependency-free C++20, written from the XGBoost, LightGBM and TreeSHAP papers, with exact and histogram split finding, five losses, monotone constraints and exact SHAP values.

[Open the live demo](https://videogameoutlaw.github.io/thornwood/)

![The demo page: a decision surface on the circles dataset, the tenth tree as a diagram, and a SHAP waterfall for the selected point](docs/screenshot.png)

> Built by Claude Opus 5.5, published as an experiment.

## Features

- Losses with first and second derivatives: squared error, logistic, softmax (multiclass),
  Poisson and pinball (quantile).
- Regularised leaf weights: L2 `lambda`, L1 `alpha`, minimum split gain `gamma`, minimum child
  Hessian `min_child_weight`, a leaf step limit `max_delta_step`. Shrinkage, per-tree row and column subsampling, early stopping on
  a validation set.
- Two split finders: exact greedy over sorted feature values, and histograms over at most 256
  bins cut from a mergeable weighted quantile summary, with the histogram subtraction trick.
- Missing values (NaN) get a learned default direction at every split, and "missing against
  present" is itself a candidate split.
- Depth-wise growth, or leaf-wise (best-first) growth with a leaf budget.
- Monotone constraints per feature (+1, -1 or 0).
- Multithreaded training (default 4 threads) that produces byte-identical models for any thread
  count.
- A documented text model format ([docs/FORMAT.md](docs/FORMAT.md)) that round-trips exactly.
- SHAP values with TreeSHAP, checked against brute-force Shapley values.
- A command-line tool: `thornwood train`, `predict`, `explain`, `dump`.
- A web page where you paint two classes, add boosting rounds one at a time, and inspect a tree
  and a SHAP waterfall.

## How it works

**Boosting.** The model is a base margin plus a sum of trees. Each round computes, for every
row, the gradient `g` and Hessian `h` of the loss at the current margin and fits a tree to them
by a second-order Taylor expansion (Chen and Guestrin 2016). For a leaf with sums `G` and `H`
the optimal weight is `w = -T(G) / (H + lambda)`, where `T` soft-thresholds `G` by `alpha`, and
the objective falls by `-(2Gw + (H + lambda) w^2 + 2 alpha |w|)`. A split's gain is half the
children's reduction minus the parent's, minus `gamma`. Leaf values are multiplied by the
learning rate `eta` before they are stored. The base margin is the best constant for the loss
(mean, log-odds, log of the mean, log class frequencies, or the sample quantile).

Poisson leaves are limited to `|w| <= max_delta_step`, 0.7 by default as in XGBoost (there
it inflates the Hessian; here it clamps the weight, the other meaning XGBoost gives the
name). Without the limit, ten rows with a count of 1000 among 990 zeros move their log-mean
by about +29 in the first round, and after 20 rounds predictions are still above 10^9 (tested).
`gamma` is applied when a split is chosen (a split must gain more than `gamma`), not by
pruning afterwards as XGBoost does, so a weak split is never kept for the sake of a strong
one below it.

For the pinball loss the Hessian is zero almost everywhere, so Thornwood uses `h = 1` to choose
splits and then sets each leaf to the alpha-quantile of the residuals that reach it, as
LightGBM does. Softmax uses the diagonal of the Hessian, `p_k (1 - p_k)`, with one tree per
class per round.

**Exact greedy.** Every feature's non-missing rows are sorted once. Each node keeps its rows in
that order per feature, so finding a split is one scan per feature: try every boundary between
two distinct values, once with the node's missing rows added to the left side and once with
them on the right (the sparsity-aware algorithm). The threshold is the midpoint between the two
values. If the node has missing rows, one more candidate puts them alone on the left and every
present value on the right (threshold `-inf`); without it a column that is either 1 or
missing could never be split. The histogram method tries the same candidate.

**Histograms.** Each feature is cut into at most `max_bin` bins once. The cuts come from a
weighted quantile summary (the appendix of the XGBoost paper): rows are read in blocks, each
block gives an exact summary with lower and upper rank bounds per value, summaries are merged
and pruned to a fixed size, and the final summary is pruned to `max_bin` entries. If a feature
has no more than `max_bin` distinct values, the cuts are the midpoints between them, which are
the thresholds exact greedy would try; a test checks that both methods then grow the same
trees. A node's histogram holds `G`, `H` and a row count per bin. After a split only the smaller
child is summed from its rows; the larger child's histogram is the parent's minus the smaller
one.

**Deterministic threads.** Histograms are built over fixed chunks of 2048 rows into separate
partial histograms, then every bin sums the chunks in chunk order. Split search runs one feature
per task and picks the best in feature order. Gradients, margin updates and metrics run over
fixed row chunks. No floating-point sum depends on which thread finished first, so 1, 3 and 4
threads give byte-identical model files (tested). Exponentials and logarithms use Thornwood's
own `+ - * /` implementations, so results do not depend on the platform's `libm`.

**Growth policies.** Depth-wise growth splits every node of a level before going deeper.
Leaf-wise growth keeps all open leaves with their best split and always splits the one with the
largest gain until the leaf budget is used.

**Monotone constraints.** Each node carries bounds on its weight. Leaf weights are clamped to
the bounds, a split on a constrained feature is rejected if the children's weights are in the
wrong order, and the children's bounds meet at the midpoint of their weights. Every leaf left of
such a split stays at or below every leaf on the right, so each tree, and the sum, is monotone.

**TreeSHAP.** SHAP values use the conditional expectation `E[f(x) | x_S]` where unknown features
follow the training cover. TreeSHAP (Lundberg, Erion and Lee 2018, Algorithm 2) computes the
exact Shapley values of this game in `O(L D^2)` per tree by tracking, along each root-to-leaf
path, the proportion of feature subsets of each size that reach it (`EXTEND`, `UNWIND`). The
tests compare it with enumerating all `2^M` subsets on models with up to five features, deep
trees with repeated features, missing values and three classes: the largest difference is below
`1e-9`, and SHAP values plus the bias add up to the raw margin.

## Build, test, use

```sh
sh build.sh                # build/release/: thornwood, thornwood-tests, thornwood-bench, ...
build/release/thornwood-tests
sh tools/planted.sh        # each planted bug must be caught
sh tools/cli_test.sh       # end to end, with a pure-Python Shapley check
# or with CMake:
cmake -B build/cmake && cmake --build build/cmake -j 4 && ctest --test-dir build/cmake
```

Command line (CSV in, label in column 0 by default; empty, `NA`, `nan` or `?` is missing;
fields may be double-quoted; CRLF and a UTF-8 byte order mark are accepted; a first line that
does not parse is taken as a header):

```sh
thornwood train data=train.csv valid=valid.csv model=model.txt \
  objective=binary:logistic rounds=500 eta=0.1 max_depth=6 early_stopping=20
thornwood predict model=model.txt data=x.csv            # probabilities
thornwood explain model=model.txt data=x.csv            # SHAP values, then the bias
thornwood dump model=model.txt                          # trees as indented text
```

Every training parameter is a `key=value` pair: `objective`, `num_class`, `quantile_alpha`,
`rounds`, `eta`, `lambda`, `alpha`, `gamma`, `min_child_weight`, `max_depth`, `max_leaves`,
`growth=depthwise|leafwise`, `method=exact|hist`, `max_bin`, `subsample`, `colsample`, `seed`,
`threads`, `early_stopping`, `monotone=1,0,-1`, `max_delta_step`, `base_score` (a raw margin; by default the
best constant is fitted).

The web page lives in `web/`: `sh web/build.sh [build/release/thornwood-record]` writes
`web/dist`, and `cd web && npm ci && npm test` runs the port check and the browser checks.

## Tests

The unit tests check known answers rather than "it runs":

- A single tree on six rows equals the tree worked out by hand (threshold 3.5, gain 38/7, leaves
  0.5 and 2.0 with `eta = 0.5`), and `gamma`, `alpha` and `min_child_weight` change it as the
  formulas say.
- Gradients and Hessians of every loss match central finite differences.
- With single-leaf trees from a zero start, Poisson reaches `log(mean)`, pinball the sample
  quantile, squared error the mean, logistic the log-odds and softmax the class frequencies,
  to `1e-9`.
- Logistic boosting separates separable data (AUC 1, no errors).
- Histogram and exact training agree to `1e-9` when the bins cover every distinct value, for
  both growth policies, with missing values.
- The quantile summary brackets every value's true rank; bins are balanced and `bin(x) <= b`
  exactly when `x < t_b`.
- Monotone constraints hold at every step of a 401-point grid through 40 rows (the same data
  without constraints violates them).
- Leaf-wise growth with a budget of 8 leaves and depth 3 grows the same trees as depth-wise
  growth with depth 3.
- TreeSHAP matches brute-force Shapley values and additivity to `1e-9`.
- Thread count does not change the model file; save and load round-trip exactly; early stopping
  keeps the best round.
- Edge cases: a column that is 1 or missing splits on missingness with the hand-computed gain
  in both methods; Poisson steps stay within the limit and the loss falls every round;
  corrupt model files (a node count of 10^12, a missing value, a softmax `num_class` of 1, a
  zero cover) fail with the right line number instead of allocating or crashing; quoted CSV
  fields, CRLF, a byte order mark and malformed CSV give the expected rows or a clean error
  with a line number; `num_class` above 256 is rejected.

**Planted bugs.** `thornwood-tests-planted` is the same suite built with six bugs that an
environment variable switches on. `tools/planted.sh` runs each and expects a named test to fail:
the logistic Hessian with the wrong sign, the histogram subtraction result stored on the wrong
child, missing values sent right at prediction regardless of the learned default, the TreeSHAP
path weight off by one, no shrinkage on the first tree, and binning with `lower_bound` (a value
equal to a cut lands one bin low). All six are caught on every run; nothing about them depends
on timing.

The web page's JavaScript trainer is a port of the exact greedy, depth-wise, logistic code path.
`web/test/port.test.mjs` replays the recordings made by `thornwood-record` and requires every
tree to be identical, thresholds and leaf values included, bit for bit. The page's SHAP
waterfall runs a JavaScript port of TreeSHAP; the same test compares it with brute-force
Shapley values at several round counts and on a grid of points (to `1e-9`), and fails with
the EXTEND weight off by one.

## Benchmarks

`build/release/thornwood-bench` trains on generated data and scores a held-out set: Friedman #1
(20,000 training rows, 10 features, noise with standard deviation 1, so the best possible RMSE
is about 1.0), a synthetic Higgs-like classification (50,000 rows, 28 features; see
`bench/datasets.hpp`, it is not physics data) and five Gaussian blobs in 10 dimensions (20,000
rows). 200 rounds (100 for blobs), `eta = 0.1`, depth 6, `lambda = 1`. One run each on an Intel
Xeon E5-1680 v2 (8 cores) that was busy with other work at the time (load average about 8), so
times are rough.

| data | method | threads | train s | held-out |
|---|---|---|---|---|
| Friedman #1 | exact, depth-wise | 4 | 4.98 | RMSE 1.0847 |
| Friedman #1 | hist, depth-wise | 4 | 1.00 | RMSE 1.0835 |
| Friedman #1 | hist, depth-wise | 1 | 1.34 | RMSE 1.0835 |
| Friedman #1 | hist, leaf-wise 31 | 4 | 0.96 | RMSE 1.0902 |
| Higgs-like | exact, depth-wise | 4 | 31.84 | AUC 0.8371, log-loss 0.4966 |
| Higgs-like | hist, depth-wise | 4 | 2.95 | AUC 0.8371, log-loss 0.4967 |
| Higgs-like | hist, depth-wise | 1 | 5.42 | AUC 0.8371, log-loss 0.4967 |
| Higgs-like | hist, leaf-wise 31 | 4 | 2.53 | AUC 0.8398, log-loss 0.4934 |
| Blobs (5 classes) | exact, depth-wise | 4 | 11.36 | log-loss 0.1081, accuracy 0.9610 |
| Blobs (5 classes) | hist, depth-wise | 4 | 2.26 | log-loss 0.1069, accuracy 0.9626 |
| Blobs (5 classes) | hist, depth-wise | 1 | 2.86 | log-loss 0.1069, accuracy 0.9626 |
| Blobs (5 classes) | hist, leaf-wise 31 | 4 | 2.57 | log-loss 0.1121, accuracy 0.9588 |

What the numbers say: on these sets the histogram method is 5 to 11 times faster than exact
greedy with the same held-out quality (the bins cover the data finely enough). Leaf-wise growth
with 31 leaves is about as fast and slightly better on the Higgs-like set, slightly worse on
the others. Four threads are 1.3 to 1.8 times faster than one, well short of 4: node
partitioning and split bookkeeping are serial. A review tried parallel row partitioning,
feature-parallel histograms for nodes under 2048 rows and a parallel subtraction (all three
bit-identical to the serial result); on the Higgs-like set they changed four-thread time by
less than run-to-run noise (1.51 against 1.48 to 1.54 s), so they were not kept.

## Limitations

- It is a single-machine, in-memory library. The quantile summary is the mergeable one from the
  paper, but it is only used inside one process.
- Speed is far from XGBoost and LightGBM: no SIMD, no column blocks, no cache-aware
  prefetching, and the exact method partitions every feature's sorted list at each split.
  Threads help less than they could (1.3 to 1.8 times with four) because row partitioning
  is serial.
- The pinball loss uses a unit Hessian for split finding and then refits leaves to residual
  quantiles; with `lambda` or `alpha` the refitted leaves ignore the penalty.
- Softmax uses the diagonal Hessian only.
- SHAP values use the cover-weighted ("path-dependent") expectation, not interventional SHAP.
  `explain` does not compute interaction values.
- Byte-identical results across thread counts are tested on each CI platform; identical results
  across compilers and operating systems are likely (no `libm`, `-ffp-contract=off`, no
  unstable sorts) but not tested. The g++ CI jobs have not been run locally: the machine it
  was written on has no g++.
- Monotone constraints treat a missing-against-present split like any other, so on a
  constrained feature the missing rows are held below (or above) the present ones.
- No categorical splits, no sample weights, no GPU, no Python bindings.
- The web page trains only the logistic, exact, depth-wise case in JavaScript (no missing
  values). Emscripten was not available, so the native code itself does not run in the
  browser.

## License

MIT, see [LICENSE](LICENSE).
