#!/usr/bin/env bash
# Pool job. Build the runtime and the GLM vector operators in a private export.
set -eo pipefail
: "${NPU_POOL_HOST:?use the Ascend pool}"
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../../../3rdparty/megakernel")
env_dir=$(realpath "$1")
out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
test -f "$SHMEM_HOME_PATH/shmem/lib/libshmem.so"
variant=${5:-build}
case "$variant" in
    build) prefix=blockrt ;;
    stats|merge|indexed|bias|router|mx|index|model) prefix=$variant ;;
    *) echo "unexpected build type"; exit 2 ;;
esac
run=$(mktemp -d "$out/$prefix.XXXXXXXX")
echo "BUILD $run"
exec > >(tee -a "$run/build.log") 2>&1
export HOME="$run/home"
mkdir -p "$HOME" "$run/src"
cd "$env_dir"
source bin/env.sh
# Some A5 containers lack the jsoncpp ABI required by /usr/bin/cmake.
export PATH="$env_dir/stack/usr/local/python3.12.13/lib/python3.12/site-packages/cmake/data/bin:/usr/bin:$PATH"
cmake --version
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF ENABLE_PRE_DISPATCH=ON
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export MK_KERNEL_CACHE_DIR="$run/cache"
git -C "$repo" rev-parse HEAD >"$run/revision"
git -C "$repo" submodule status >"$run/submodules"
project=$(realpath "$here/../../..")
git -C "$project" rev-parse HEAD > "$run/project-revision"
git -C "$repo" archive HEAD | tar -x -C "$run/src"
cd "$run/src"
for sub in catlass catlass_a5;do
    rmdir "3rdparty/$sub"
    ln -s "$repo/3rdparty/$sub" "3rdparty/$sub"
done
export GLM_OPS="add add_rms_norm rms_norm glm54_mrope mask_embedding masked_fill gather_v2 all_reduce moe_gating_topk glm54_local_routes swiglu dynamic_mx_quant matmul_mxfp8"
if [[ $variant = bias || $variant = model ]]; then
    export GLM54_NORM_ARCH35="$env_dir/vllm-ascend/csrc/moe/add_rms_norm_bias/op_kernel/arch35"
    sha256sum "$GLM54_NORM_ARCH35/deps/reduce_common_regbase.h" > "$run/reference.sha256"
fi
if [[ $variant = model ]];then
    GLM_OPS+=" glm54_add_norm_bias glm54_mx_linear glm54_router_fp32 glm54_loop_indices glm54_index_split"
    GLM_OPS+=" kv_quant_sparse_flash_attention glm54_qsfa_stats glm54_merge_banks"
    GLM_OPS+=" glm54_damp_gate glm54_damp_norm glm54_damp_apply glm54_dispatch_fp4 glm54_restore_routes glm54_combine glm54_shared_add glm54_shared_add_b"
    GLM_OPS+=" matmulA5 indexer_rope layer_norm_v4_a5 scatter_update glm54_rotate_store glm54_pack_query"
elif [[ $variant = index ]];then
    export GLM_OPS="add add_rms_norm glm54_loop_indices glm54_index_split"
elif [[ $variant = mx ]];then
    export GLM_OPS="add add_rms_norm rms_norm dynamic_mx_quant swiglu matmul_mxfp8 glm54_mx_linear all_reduce"
elif [[ $variant = router ]]; then
    export GLM_OPS="add add_rms_norm moe_gating_topk glm54_router_fp32 glm54_local_routes"
elif [[ $variant = bias ]]; then
    export GLM_OPS="add add_rms_norm rms_norm glm54_add_norm_bias"
elif [[ $variant != build ]]; then
    export GLM_OPS="add add_rms_norm kv_quant_sparse_flash_attention glm54_qsfa_stats"
    if [[ $variant != stats ]];then GLM_OPS+=" glm54_merge_banks";fi
    if [[ $variant = indexed ]];then GLM_OPS+=" glm54_loop_indices glm54_mrope";fi
fi
export GLM_EXTRA_MANIFEST="$run/extra-ops.json"
"$PY" -B "$here/register_external.py" "$project" "$PWD" "$GLM_EXTRA_MANIFEST"
extra=$("$PY" -c 'import os,json;print(" ".join(json.load(open(os.environ["GLM_EXTRA_MANIFEST"]))))')
if [[ -n "$extra" ]];then GLM_OPS+=" $extra";fi
"$PY" - <<'PY'
import os,json
from pathlib import Path
p=Path("examples/operators/CMakeLists.txt")
s=p.read_text()
a=s.index('if (DEFINED ENV{ENABLE_PLATFORM_A5}',s.index('target_link_libraries(ascendmk_rt'))
b=s.index('# _ALL_OPERATOR_INCLUDES is populated',a)
# One required build target also depends on matmulA5's registration.
names=os.environ["GLM_OPS"].split()
extra=json.load(open(os.environ["GLM_EXTRA_MANIFEST"]))
def kind(n):
    if n in extra:return extra[n]["kind"]
    return {"kv_quant_sparse_flash_attention":"mix", "glm54_qsfa_stats":"mix kv_quant_sparse_flash_attention",
            "glm54_mx_linear":"cube matmul_mxfp8","glm54_router_fp32":"vec moe_gating_topk","glm54_add_norm_bias":"vec add_rms_norm","matmulA5":"cube","matmul_mxfp8":"cube"}.get(n,"vec")
ops="".join(f'mk_add_operator({n} {kind(n)})\n' for n in names)
if "matmulA5" not in names:
    ops+="mk_add_operator(matmulA5 cube)\n"
p.write_text(s[:a]+ops+s[b:])
with Path("CMakeLists.txt").open("a") as cm:
    cm.write("\nadd_custom_target(glm54_ops DEPENDS ascendmk_rt ascendmk_dp blockrt_ops mk_capture build_aicpu_manager_lib "+" ".join("build_"+n+"_kernel" for n in names)+")\n")
Path("examples/CMakeLists.txt").write_text("add_subdirectory(callbacks)\nadd_subdirectory(operators)\n")
PY
cmake -S . -B build -DMK_STATIC_SYNC_SLOTS=384 -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PY" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.10 -DAICORE_ARCH=c310 -DBUILD_BLOCKRT=ON -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
for f in build/blade/runtime/CMakeFiles/build_libmega.dir/build.make build/blade/builder/src/CMakeFiles/mk_system_builder.dir/flags.make;do
    grep -q -- '-DMK_STATIC_SYNC_SLOTS=384' "$f" || { echo "wrong SHMEM ABI $f"; exit 2; }
done
cmake --build build -j14 --target glm54_ops
mkdir -p output/lib
find build/blade -name '*.so' -type f -exec cp -f {} output/lib/ \;
cp build/blade/runtime/libaicpu_manager.so output/
for op in $GLM_OPS;do
    mkdir -p "output/examples/operators/$op"
    cp "build/examples/operators/$op/register/$op.o" "output/examples/operators/$op/"
done
if [[ ! -s output/lib/libmk_capture.so ]]; then
    cp "$out/output/lib/libmk_capture.so" output/lib/
fi
(cd output;sha256sum lib/*.so examples/operators/*/*.o >manifest.sha256)
export MEGA_KERNEL_DIR=$PWD MEGA_KERNEL_HOME=$PWD/output
export PYTHONPATH=$PWD/python:$PYTHONPATH LD_LIBRARY_PATH=$PWD/output/lib:$LD_LIBRARY_PATH
"$PY" -B "$here/../blockrt_smoke.py"
if [[ $variant = index ]];then
    bash "$here/device.sh" "$1" "$2" "$3" "$4" index_probe "$run/src/output" "$6"
elif [[ $variant = router ]]; then
    bash "$here/device.sh" "$1" "$2" "$3" "$4" routes_probe "$run/src/output"
elif [[ $variant = bias ]]; then
    bash "$here/device.sh" "$1" "$2" "$3" "$4" norm_probe "$run/src/output" --bias
elif [[ $variant = indexed ]]; then
    bash "$here/device.sh" "$1" "$2" "$3" "$4" bank "$run/src/output" --merge --indices
    bash "$here/device.sh" "$1" "$2" "$3" "$4" mrope_probe "$run/src/output"
fi
date -Is > "$run/complete"
