# Thornwood model text format, version 1

A model file is plain ASCII, one record per line, fields separated by single spaces.
Floating-point numbers are written with `%.17g`, so a save and load round-trips every value
exactly.

```
thornwood-model 1
objective <reg:squared | binary:logistic | multi:softmax | count:poisson | reg:quantile>
num_class <K>                 1 unless multi:softmax
quantile_alpha <a>            used only by reg:quantile
num_feature <M>
base <b_0> ... <b_{K-1}>      starting margin per class
trees <T>                     a multiple of K; tree t belongs to class t mod K
tree <t> nodes <N>            then N node lines, ids 0..N-1, node 0 is the root
<id> <left> <right> <feature> <threshold> <default_left> <value> <gain> <cover>
...
end
```

Node fields:

- `left`, `right`: child ids, both `-1` on a leaf. Children always have larger ids than their
  parent.
- `feature`, `threshold`: a row goes left when `x[feature] < threshold`. If `x[feature]` is
  missing (NaN) it goes left when `default_left` is `1`, right when `0`. A split of missing
  against present values is written with threshold `-inf` and `default_left` `1`.
- `value`: on a leaf, the amount added to the margin (the regularised weight already
  multiplied by the learning rate). On internal nodes it is the weight the node would have as
  a leaf; prediction ignores it.
- `gain`: the split's loss reduction, `(score(L) + score(R) - score(P)) / 2 - gamma`.
- `cover`: the number of training rows (after row subsampling) that reached the node. SHAP
  uses covers as the distribution of unknown features, so `cover(parent) = cover(left) +
  cover(right)` must hold.

The raw margin of a row for class `c` is `base[c]` plus the leaf values of every tree of
class `c`. Predictions apply the link: sigmoid for `binary:logistic`, softmax across classes
for `multi:softmax`, `exp` for `count:poisson`, identity otherwise.

Loading checks the header (`num_class` is 1, or 2 to 256 for `multi:softmax`), the node
count, child ids, feature ids and positive covers on internal nodes, and reports the line
number of the first problem.
