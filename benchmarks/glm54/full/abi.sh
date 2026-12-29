#!/bin/bash
set -eo pipefail
here=$(dirname "$(realpath "$0")")
mk=$(realpath "$here/../../../3rdparty/megakernel")
out=$(realpath "$2")
cd "$1"
source bin/env.sh
/usr/bin/c++ -std=c++17 -DENABLE_PLATFORM_A5 -I"$mk/blade/builder/include" \
 -I"$mk/blade/runtime/include" -I"$mk/examples/callbacks" \
 -I"$ASCEND_TOOLKIT_HOME/include" -I"$ASCEND_TOOLKIT_HOME/pkg_inc" \
 -o "$out/abi" "$here/abi.cpp"
"$out/abi" | tee "$out/abi.json"
