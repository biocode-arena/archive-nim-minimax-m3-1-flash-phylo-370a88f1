#!/bin/sh
# Build Treelik.  Runs inside the copied treebuild/ directory.
set -e
cd "$(dirname "$0")"
CXX=${CXX:-g++}
$CXX -std=c++17 -O3 -funroll-loops -fno-math-errno -pthread -o treelik src/tb.cpp
echo "built treelik"
