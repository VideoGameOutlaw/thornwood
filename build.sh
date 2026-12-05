#!/bin/sh
# Builds Thornwood without CMake. Usage: ./build.sh [release|debug|asan] [CXX]
# Output in build/<mode>/: thornwood (CLI), thornwood-tests, thornwood-tests-planted,
# thornwood-bench, thornwood-record. Works from any directory.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mode=${1:-release}
cxx=${2:-${CXX:-c++}}
out="$here/build/$mode"
common="-std=c++20 -Wall -Wextra -Wshadow -ffp-contract=off -I$here/include -I$here/bench -pthread"
case "$mode" in
  release) flags="-O2" ;;
  debug) flags="-O0 -g" ;;
  asan) flags="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer" ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
mkdir -p "$out/obj" "$out/obj-plants"
objs=""
pobjs=""
for src in "$here"/src/*.cpp; do
  base=$(basename "$src" .cpp)
  # shellcheck disable=SC2086
  $cxx $common $flags -c "$src" -o "$out/obj/$base.o"
  # shellcheck disable=SC2086
  $cxx $common $flags -DTHORNWOOD_PLANTS -c "$src" -o "$out/obj-plants/$base.o"
  objs="$objs $out/obj/$base.o"
  pobjs="$pobjs $out/obj-plants/$base.o"
done
# shellcheck disable=SC2086
$cxx $common $flags "$here"/tests/*.cpp $objs -o "$out/thornwood-tests"
# shellcheck disable=SC2086
$cxx $common $flags "$here"/tests/*.cpp $pobjs -o "$out/thornwood-tests-planted"
# shellcheck disable=SC2086
$cxx $common $flags "$here/tools/cli.cpp" $objs -o "$out/thornwood"
# shellcheck disable=SC2086
$cxx $common $flags "$here/bench/bench.cpp" $objs -o "$out/thornwood-bench"
# shellcheck disable=SC2086
$cxx $common $flags "$here/tools/record.cpp" $objs -o "$out/thornwood-record"
echo "built $mode binaries in $out"
