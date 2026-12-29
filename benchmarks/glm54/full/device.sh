#!/bin/bash
# Device checks under a pool allocation. Never install artifacts into the shared OPP.
set -eo pipefail
: "${NPU_POOL_HOST:?pool allocation required}"
here=$(dirname "$(realpath "$0")")
project=$(realpath "$here/../../..")
envdir=$(realpath "$1")
out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
testcase=$5; shift 5
run=$(mktemp -d "$out/$testcase.XXXXXXXX")
echo "RUN $run"
exec > >(tee -a "$run/driver.log") 2>&1
cd "$envdir"
source bin/env.sh
export WEIGHT
cd "$run"
export HOME="$run/home"
mkdir -p home opp/static_kernel/ai_core
for entry in "$ASCEND_OPP_PATH"/*;do
    [ "$(basename "$entry")" = static_kernel ] || ln -s "$entry" opp/
done
# op_compiler discovers platform_config relative to the OPP parent.
mkdir -p "$run/aarch64-linux"
ln -s "$ASCEND_HOME_PATH/aarch64-linux/data" "$run/aarch64-linux/data"
ln -s "$ASCEND_HOME_PATH/aarch64-linux/tikcpp" "$run/aarch64-linux/tikcpp"
export GLM_STATIC_OPP="$run/opp"
export ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3
export MEGA_KERNEL_DIR="$project/3rdparty/megakernel"
export MEGA_KERNEL_HOME="$run/output"
if [[ ${1:-} = /*/output ]];then GLM_MK_OUTPUT=$1;shift;fi
cp -a "${GLM_MK_OUTPUT:-$out/output}" "$MEGA_KERNEL_HOME"
if [[ ${1:-} = /*/opp/static_kernel/ai_core ]];then
    cp -a "$1/." "$GLM_STATIC_OPP/static_kernel/ai_core/"
    shift
fi
cp "$here"/*.py .
export PYTHONPATH="$MEGA_KERNEL_DIR/python:$project/3rdparty/HybridInfer:$PYTHONPATH"
export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export SCHEDULING_MODE=static SHAPE_STATUS=static BLOCKRT_ASCENDC_ONLY=1 MK_STATIC_AUTOTUNE=0
export MK_DISABLE_SINGLE_OP_EAGER=1 MK_BYPASS_SERIAL_TWO_OP=0 MK_BYPASS_SMALL_NO_OVERLAP=0
export MK_KERNEL_CACHE_DIR="$run/cache" INDUCTOR_MK_BLOCKRT_FALLBACK_DEBUG=1
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF ENABLE_PRE_DISPATCH=ON
export LD_PRELOAD="$MEGA_KERNEL_HOME/lib/libmk_capture.so${LD_PRELOAD:+:$LD_PRELOAD}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HI_PYTHON="$PY"
export OMP_NUM_THREADS=1
"$PY" -B -u "$testcase.py" "$@"
date -Is > complete
