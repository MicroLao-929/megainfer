#!/usr/bin/env bash
# Relink the private runtime from a complete set of compiled operator objects.
set -eo pipefail
: "${NPU_POOL_HOST:?use the pool}"
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../../../3rdparty/megakernel")
env_dir=$(realpath "$1")
out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
[[ $6 =~ ^model\.[a-zA-Z0-9]+$ ]]
base=$out/$6
test -e "$base/src/build/CMakeCache.txt"
grep -q 'Built target glm54_ops' "$base/build.log"
run=$(mktemp -d "$out/synced.XXXXXXXX")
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
export GLM54_NORM_ARCH35="$env_dir/vllm-ascend/csrc/moe/add_rms_norm_bias/op_kernel/arch35"
export MK_KERNEL_CACHE_DIR="$run/cache"
cp "$repo/blade/runtime/CMakeLists.txt" blade/runtime/CMakeLists.txt
cp -a output "$run/"
git -C "$repo" rev-parse HEAD > "$run/revision"
cmake -S . -B build -DMK_STATIC_SYNC_SLOTS=384
for f in build/blade/runtime/CMakeFiles/build_libmega.dir/build.make build/blade/builder/src/CMakeFiles/mk_system_builder.dir/flags.make;do
    grep -q -- '-DMK_STATIC_SYNC_SLOTS=384' "$f" || exit 2
    echo "SYNC_SLOTS 384 $f"
done
cmake --build build --target build_libmega build_aicpu_manager_lib -j8
find build/blade -name '*.so' -type f -exec cp -f {} "$run/output/lib/" \;
cp build/blade/runtime/libaicpu_manager.so "$run/output/"
count=0
for dir in build/examples/operators/*/register;do
    op=$(basename "$(dirname "$dir")")
    if [[ -s $dir/$op.o ]];then
        mkdir -p "$run/output/examples/operators/$op"
        cp "$dir/$op.o" "$run/output/examples/operators/$op/"
        count=$((count+1))
    fi
done
test "$count" = 32
(cd "$run/output";sha256sum lib/*.so examples/operators/*/*.o >manifest.sha256)
export MEGA_KERNEL_DIR=$PWD MEGA_KERNEL_HOME=$run/output
export PYTHONPATH=$PWD/python:$PYTHONPATH LD_LIBRARY_PATH=$run/output/lib:$LD_LIBRARY_PATH
"$PY" -B "$here/../blockrt_smoke.py"
date -Is > "$run/complete"
