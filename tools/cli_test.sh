#!/bin/sh
# End-to-end check of the command-line tool: train, predict, explain (checked against a
# pure-Python brute-force Shapley computation), dump, and error handling.
# Usage: tools/cli_test.sh [path/to/thornwood]
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
bin=${1:-$here/build/release/thornwood}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# A small dataset: y = 2*a - b + (c > 0.5), with some missing values. Plain awk, fixed seed.
awk 'BEGIN { srand(42); print "y,a,b,c";
  for (i = 0; i < 400; i++) { a = rand(); b = rand(); c = rand();
    y = 2 * a - b + (c > 0.5 ? 1 : 0) + 0.1 * (rand() - 0.5);
    sb = (i % 9 == 0) ? "" : b; printf "%.6f,%.6f,%s,%.6f\n", y, a, sb, c } }' > "$tmp/train.csv"
head -n 31 "$tmp/train.csv" | tail -n 30 | cut -d, -f2- > "$tmp/x.csv"
"$bin" train data="$tmp/train.csv" model="$tmp/m.txt" rounds=30 max_depth=4 eta=0.3 2> "$tmp/log"
grep -q "trained 30 rounds" "$tmp/log"
"$bin" predict model="$tmp/m.txt" data="$tmp/x.csv" > "$tmp/pred.csv"
[ "$(wc -l < "$tmp/pred.csv")" -eq 30 ]
# Predictions should be close to the labels on training rows.
head -n 31 "$tmp/train.csv" | tail -n 30 | cut -d, -f1 | paste -d, - "$tmp/pred.csv" |
  awk -F, '{ d = $1 - $2; s += d * d } END { r = sqrt(s / NR); if (r > 0.25) { print "rmse " r; exit 1 } }'
"$bin" explain model="$tmp/m.txt" data="$tmp/x.csv" > "$tmp/shap.csv"
python3 "$here/tools/shap_ref.py" "$tmp/m.txt" "$tmp/x.csv" "$tmp/shap.csv"
# SHAP values plus bias add up to the raw prediction.
"$bin" predict model="$tmp/m.txt" data="$tmp/x.csv" raw=1 | paste -d, "$tmp/shap.csv" - |
  awk -F, '{ s = $1 + $2 + $3 + $4; d = s - $5; if (d < 0) d = -d; if (d > 1e-8) { print "additivity " NR; exit 1 } }'
"$bin" dump model="$tmp/m.txt" | grep -q "^tree 29"
# Errors: unknown parameter, malformed model.
if "$bin" train data="$tmp/train.csv" model="$tmp/m2.txt" bogus=1 2> /dev/null; then exit 1; fi
echo "garbage" > "$tmp/bad.txt"
if "$bin" predict model="$tmp/bad.txt" data="$tmp/x.csv" 2> "$tmp/err"; then exit 1; fi
grep -q "model line 1" "$tmp/err"
# Multiclass with early stopping on a validation file.
awk 'BEGIN { srand(7); for (i = 0; i < 600; i++) { c = i % 3; printf "%d,%.5f,%.5f\n", c, c + rand() * 1.5, rand() } }' > "$tmp/mc.csv"
head -n 400 "$tmp/mc.csv" > "$tmp/mc_train.csv"
tail -n 200 "$tmp/mc.csv" > "$tmp/mc_valid.csv"
"$bin" train data="$tmp/mc_train.csv" valid="$tmp/mc_valid.csv" model="$tmp/mc.txt" objective=multi:softmax \
  num_class=3 rounds=300 early_stopping=5 method=exact growth=leafwise max_depth=-1 max_leaves=6 2> "$tmp/log"
grep -q "best round" "$tmp/log"
cut -d, -f2- "$tmp/mc_valid.csv" | head -n 20 > "$tmp/mc_x.csv"
"$bin" explain model="$tmp/mc.txt" data="$tmp/mc_x.csv" > "$tmp/mc_shap.csv"
python3 "$here/tools/shap_ref.py" "$tmp/mc.txt" "$tmp/mc_x.csv" "$tmp/mc_shap.csv"
echo "cli checks passed"
