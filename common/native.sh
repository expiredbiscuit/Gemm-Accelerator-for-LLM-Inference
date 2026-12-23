#!/bin/bash
# Native C++ check of src/kernel.cpp (no FPGA tools needed beyond the Vitis HLS headers):
# the 9 graded cases, the cosim cases, edge shapes, and (v2.1+) the block-floating-point range check.
#   ./test/native.sh            (from a version folder)
set -uo pipefail
cd "$(dirname "$0")/.."
I=${VITIS_INCLUDE:-/home/Xilinx/2025.1/Vitis/include}
mkdir -p build/test
CXX="g++ -O2 -std=c++17 -I$I"
$CXX src/kernel_tb.cpp src/kernel.cpp -o build/test/tb -lpthread 2>&1 | grep -iE "error"
$CXX test/edge_tb.cpp  src/kernel.cpp -o build/test/edge -lpthread 2>&1 | grep -iE "error"
echo "== graded";      build/test/tb full | grep -E "M=|===.*(PASS|FAIL)"
echo "== cosim cases"; build/test/tb      | grep -E "M=|===.*(PASS|FAIL)"
echo "== edge";        build/test/edge    | grep -v INFO
if [ -f test/range_tb.cpp ]; then
    $CXX test/range_tb.cpp src/kernel.cpp -o build/test/range -lpthread 2>&1 | grep -iE "error"
    echo "== range";   build/test/range
fi
