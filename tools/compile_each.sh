#!/bin/sh
# Compiles every header and source file on its own (include what you use).
# Usage: tools/compile_each.sh [CXX]
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cxx=${1:-${CXX:-c++}}
n=0
flags="-std=c++20 -Wall -Wextra -Wshadow -Werror -ffp-contract=off -I$here/include -I$here/bench -I$here/tests -fsyntax-only"
for f in $(find "$here/include" "$here/src" "$here/tests" "$here/tools" "$here/bench" -name '*.hpp' -o -name '*.cpp' | sort); do
  case "$f" in
    *.hpp) printf '#include "%s"\n' "$f" | $cxx $flags -x c++ - ;;
    *) $cxx $flags "$f" ;;
  esac
  n=$((n + 1))
done
for f in "$here"/src/*.cpp; do $cxx $flags -DTHORNWOOD_PLANTS "$f"; done
echo "$n files compile on their own with $cxx"
