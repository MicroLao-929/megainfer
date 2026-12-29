#!/bin/bash
# Build only the CPU-side launch observer. No NPU code or torch imports.
set -eo pipefail
envdir=$(realpath "$1")
base=$(realpath "$2")
out=$(realpath "$3")
mk=$(realpath "$(dirname "$0")/../../../3rdparty/megakernel")
cd "$envdir"
source bin/env.sh
cmp "$mk/blade/runtime/core/native_launch_capture.cpp" "$base/blade/runtime/core/native_launch_capture.cpp"
mkdir -p "$out/output"
cp -a "$base/output/." "$out/output/"
flags=$(sed -n 's/^CXX_INCLUDES = //p' "$base/build/blade/runtime/CMakeFiles/mk_capture.dir/flags.make")
/usr/bin/c++ -std=c++17 -O3 -DNDEBUG -fPIC -shared $flags "$mk/blade/runtime/core/native_launch_capture.cpp" \
   -Wl,-soname,libmk_capture.so -o "$out/output/lib/libmk_capture.so" \
   -L"$ASCEND_TOOLKIT_HOME/aarch64-linux/lib64" -ldl -lc_sec
cd "$out/output"
sha256sum -c manifest.sha256
sha256sum lib/libmk_capture.so >>manifest.sha256
nm -D lib/libmk_capture.so | grep ' T mkLaunchCapture' |head -10
