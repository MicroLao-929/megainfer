#!/bin/bash
# Always run through the Ascend pool. Isolate the checkout per attempt.
set -eo pipefail
: "${NPU_POOL_HOST:?use the machine pool}"
here=$(dirname "$(realpath "$0")")
project=$(realpath "$here/../../..")
env_dir=$(realpath "$1");data=$(realpath "$2");out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
kind=$5
shift 5
run=$(mktemp -d "$out/$kind.XXXXXXXX")
echo "GLM_RUN $run"
cd "$env_dir"
source bin/env.sh
if [[ "$kind" = inventory ]];then
    "$PY" -B "$here/../workload.py" --check-reference "$data"
fi
export WEIGHT ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=600
export VLLM_HOST_IP=127.0.0.1
export SCHEDULING_MODE=static SHAPE_STATUS=static BLOCKRT_ASCENDC_ONLY=1 MK_STATIC_AUTOTUNE=0 MK_DISABLE_SINGLE_OP_EAGER=1 MK_BYPASS_SERIAL_TWO_OP=0 MK_BYPASS_SMALL_NO_OVERLAP=0
export MEGA_KERNEL_HOME="$out/output" MEGA_KERNEL_DIR="$project/3rdparty/megakernel"
if [[ "$kind" = entry || "$kind" = moe || "$kind" = prefix || "$kind" = output || "$kind" = regions || "$kind" = dense || "$kind" = attention || "$kind" = prolog ]];then
    export MEGA_KERNEL_HOME=$(realpath "$1")
    shift
fi
(cd "$MEGA_KERNEL_HOME";sha256sum -c manifest.sha256)
cp "$MEGA_KERNEL_HOME/manifest.sha256" "$run/manifest.sha256"
cp "$data/inputs.json" "$run/"
mkdir "$run/source"
cp "$here/../probe.py" "$here/../compare.py" "$here/../workload.py" "$here"/*.py "$run/source/"
cp -r "$project/3rdparty/HybridInfer/hybridinfer" "$run/source/"
cp -r "$MEGA_KERNEL_DIR/python/"{blockrt,megakernel} "$run/source/"
cd "$run"
for d in "$project" "$project/3rdparty/HybridInfer" "$MEGA_KERNEL_DIR" "$env_dir/vllm" "$env_dir/vllm-ascend"; do git -C "$d" rev-parse HEAD; done >versions
find source -name '*.py' -print0 |sort -z|xargs -0 sha256sum >sha256.txt
sha256sum inputs.json >>sha256.txt
export PYTHONPATH="$run/source:$PYTHONPATH"
export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export LD_PRELOAD="$MEGA_KERNEL_HOME/lib/libmk_capture.so${LD_PRELOAD:+:$LD_PRELOAD}"
export GLM_INSPECT="$kind"
if [[ "$kind" == prefix || "$kind" == attention || "$kind" == prolog || "$kind" == output ]];then
    export GLM_PROLOG=$(realpath "$1")
    shift
    test -s "$GLM_PROLOG/linear.json"
fi
if [[ "$kind" == moe || "$kind" == expert || "$kind" == takeover ]]; then
    export GLM_EXPERT_OPP=$(realpath "$1")
    shift
    test -s "$GLM_EXPERT_OPP/report.json"
fi
if [[ "$kind" == moe ]];then
    export GLM_GATE=$(realpath "$1")
    shift
    test -s "$GLM_GATE/linear.json"
fi
export PATH="/usr/bin:$PATH"
# Parse the entire final block before starting a long observation.
finish_run() {
"$PY" -B -u source/probe.py "$run/inputs.json" "$run" --count 16 --mtp 7 "$@"
date -Is >complete
if [[ "$kind" = inventory ]];then
    # Stage output separately so a failed evaluation never becomes an acceptance.
    "$PY" -B source/compare.py "$data" "$run" > token-parity.json
    "$PY" -B source/census.py "$run" > census.log
    date -Is > audited
elif [[ "$kind" = dense || "$kind" = moe || "$kind" = prefix || "$kind" = output || "$kind" = regions || "$kind" = entry || "$kind" = attention || "$kind" = prolog ]];then
    "$PY" -B "$here/audit_segments.py" "$run" "$data/native-tp8.iETyyswu"
    date -Is > audited
elif [[ "$kind" = addresses ]];then
    "$PY" -B source/addresses.py "$run"
    date -Is > audited
elif [[ "$kind" = takeover ]];then
    "$PY" -B source/audit_takeover.py "$run" "$data/native-tp8.iETyyswu"
    date -Is > audited
elif [[ "$kind" = expert ]];then
    "$PY" -B "$here/audit_expert.py" "$run"
    date -Is > audited
fi
}
finish_run "$@"
