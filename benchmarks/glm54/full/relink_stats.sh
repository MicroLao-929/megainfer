#!/usr/bin/env bash
# Incremental repair of a private, completed AOT build. No shared OPP writes.
set -eo pipefail
: "${NPU_POOL_HOST:?use the pool}"
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../../../3rdparty/megakernel")
env_dir=$(realpath "$1")
out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
[[ $6 =~ ^stats\.[a-zA-Z0-9]+$ ]]
run=$out/$6
exec > >(tee -a "$run/relink.log") 2>&1
export HOME=$run/home
cd "$env_dir"
source bin/env.sh
cd "$run/src"
export PATH="$env_dir/stack/usr/local/python3.12.13/lib/python3.12/site-packages/cmake/data/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF ENABLE_PRE_DISPATCH=ON
reg=examples/operators/kv_quant_sparse_flash_attention/register
cp "$repo/$reg/register_glm54_qsfa_stats.h" "$reg/"
sha256sum "$reg/register_glm54_qsfa_stats.h" > "$run/update.sha256"
cmake --build build -j12 --target glm54_ops
find build/blade -name '*.so' -type f -exec cp -f {} output/lib/ \;
(cd output;sha256sum lib/*.so examples/operators/*/*.o >manifest.sha256)
bash "$here/device.sh" "$1" "$2" "$3" "$4" bank "$run/src/output"
date -Is > "$run/relinked"
