#!/usr/bin/env bash
# Incremental recompile of just the vector node in a private build.
set -eo pipefail
: "${NPU_POOL_HOST:?use the pool}"
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../../../3rdparty/megakernel")
env_dir=$(realpath "$1")
out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
[[ $6 =~ ^router\.[a-zA-Z0-9]+$ ]]
base=$out/$6
test -e "$base/src/output/manifest.sha256"
run=$(mktemp -d "$out/routing.XXXXXXXX")
echo "RUN $run"
exec > >(tee -a "$run/build.log") 2>&1
export HOME=$run/home
mkdir -p "$HOME"
cd "$env_dir"
source bin/env.sh
cd "$base/src"
export PATH="$env_dir/stack/usr/local/python3.12.13/lib/python3.12/site-packages/cmake/data/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF ENABLE_PRE_DISPATCH=ON
op=glm54_router_fp32
src=examples/operators/moe_gating_topk/register/op_kernel/moe_gating_topk.h
cp "$repo/$src" "$run/"
cp "$run/moe_gating_topk.h" "$src"
cp -a output "$run/"
cmake --build build --target build_glm54_router_fp32_kernel -j4
cp "build/examples/operators/$op/register/$op.o" "$run/output/examples/operators/$op/"
(cd "$run/output";sha256sum lib/*.so examples/operators/*/*.o >manifest.sha256)
bash "$here/device.sh" "$1" "$2" "$3" "$4" routes_probe "$run/output"
date -Is > "$run/complete"
