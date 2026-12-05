#!/bin/sh
# Runs the test binary built with planted bugs once per bug and checks that each is caught by
# the test named here, then checks that the binary passes with no bug selected.
# Usage: tools/planted.sh [path/to/thornwood-tests-planted]
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
bin=${1:-$here/build/release/thornwood-tests-planted}
missed=0
expect_caught() {
  plant=$1 test=$2 what=$3
  if out=$(THORNWOOD_PLANT=$plant "$bin" "$test" 2>&1); then
    echo "MISSED  plant $plant ($what): $test passed"
    missed=$((missed + 1))
  else
    echo "caught  plant $plant ($what) by $test"
  fi
}
expect_caught 1 gradients_match_finite_differences "logistic Hessian sign"
expect_caught 1 logistic_separates_separable_data "logistic Hessian sign"
expect_caught 2 hist_equals_exact "histogram subtraction on the wrong child"
expect_caught 3 missing_values_follow_learned_default "missing default ignored at predict"
expect_caught 4 tree_shap_matches_brute_force "TreeSHAP path weight off by one"
expect_caught 5 single_tree_equals_hand_computed "no shrinkage on the first tree"
expect_caught 6 histogram_bins_are_balanced_and_consistent "binning with lower_bound"
if "$bin" > /dev/null 2>&1; then
  echo "clean   no plant: all tests pass"
else
  echo "FAILED  the planted build fails with no plant selected"
  missed=$((missed + 1))
fi
[ "$missed" -eq 0 ] || { echo "$missed problem(s)"; exit 1; }
echo "all planted bugs caught"
