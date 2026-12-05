#!/bin/sh
# Copies the static page into web/dist (the folder Pages serves). If a native build is given,
# the preset recordings are regenerated first. Usage: web/build.sh [path/to/thornwood-record]
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ $# -ge 1 ]; then "$1" > "$here/src/recorded.json"; fi
rm -rf "$here/dist"
mkdir -p "$here/dist/src"
cp "$here/index.html" "$here/style.css" "$here/app.js" "$here/dist/"
cp "$here/src/boost.js" "$here/src/recorded.json" "$here/dist/src/"
echo "page in $here/dist"
