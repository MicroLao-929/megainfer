#!/bin/bash
# Always run through the Ascend pool. Isolate the checkout per attempt.
set -eo pipefail
: "${NPU_POOL_HOST:?use the machine pool}"
here=$(dirname "$(realpath "$0")")
project=$(realpath "${GLM_RSI_PROJECT:-$here/../../..}")
env_dir=$(realpath "$1");data=$(realpath "$2");out=$(realpath "$3")
export SHMEM_HOME_PATH=$(realpath "$4")
kind=$5
shift 5
run=$(mktemp -d "$out/$kind.XXXXXXXX")
echo "GLM_RUN $run"
cd "$env_dir"
source bin/env.sh
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export ROOT PY WEIGHT ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=600
export VLLM_HOST_IP=127.0.0.1
export SCHEDULING_MODE=static SHAPE_STATUS=static BLOCKRT_ASCENDC_ONLY=1 MK_STATIC_AUTOTUNE=0 MK_DISABLE_SINGLE_OP_EAGER=1 MK_BYPASS_SERIAL_TWO_OP=0 MK_BYPASS_SMALL_NO_OVERLAP=0
export MEGA_KERNEL_DIR="$project/3rdparty/megakernel"
export MEGA_KERNEL_HOME=$(realpath "$1")
export GLM_PROLOG=$(realpath "$2")
export GLM_EXPERT_OPP=$(realpath "$3")
export GLM_GATE=$(realpath "$4")
if [[ -f "$(dirname "$4")/rms/linear.json" ]];then export GLM_ENTRY_RMS=$(realpath "$(dirname "$4")/rms");fi
if [[ -f "$(dirname "$4")/damp/linear.json" ]];then export GLM_DAMP=$(realpath "$(dirname "$4")/damp");fi
export GLM_TARGET_END=$5
samples=$6
formal=$("$PY" -B "$here/../workload.py")
case $# in
    7) length=$formal; index_k=$7 ;;
    8) length=$7; index_k=$8 ;;
    *) echo "expected END COUNT [OUTPUT_TOKENS] INDEX_K" >&2; exit 2 ;;
esac
reference=$data
if [[ "$GLM_TARGET_END" == 106 && "$samples" == 16 ]]; then
    [[ "$length" == "$formal" ]] || { echo "formal Target requires $formal output tokens" >&2; exit 2; }
    "$PY" -B "$here/../workload.py" --check-reference "$reference"
elif [[ ! -f "$reference/c1.json" && "$length" -le 128 ]]; then
    # Short, explicitly requested diagnostic probes may use the old prefix.
    reference="$data/native-tp8.iETyyswu"
fi
export GLM_INDEX_K=$(realpath "$index_k")
test -s "$GLM_INDEX_K/linear.json"
export MK_BINARY_RECEIPTS=1
export MK_AIC_IDENTITY=1 MK_ALLREDUCE_ONEHOT=0 MK_ALLREDUCE_RSAG=0 MK_IO_REPLICAS=1
test -s "$GLM_PROLOG/linear.json" && test -s "$GLM_EXPERT_OPP/report.json" && test -s "$GLM_GATE/linear.json"
(cd "$MEGA_KERNEL_HOME";sha256sum -c manifest.sha256)
cp "$MEGA_KERNEL_HOME/manifest.sha256" "$run/manifest.sha256"
cp "$data/inputs.json" "$run/"
if [[ -n ${GLM_RSI_MODE:-} ]];then cp "$data/glm.jsonl" "$run/";fi
mkdir "$run/source"
cp "$here/../progress.py" "$here/../verify.py" "$here/../probe.py" "$here/../compare.py" "$here/../workload.py" "$here"/*.py "$run/source/"
cp -r "$project/3rdparty/HybridInfer/hybridinfer" "$run/source/"
if [[ -d "$project/models" ]];then cp -r "$project/models" "$run/source/";fi
for service in stream_rank.py stream_server.py stream.py; do
    if [[ -f "$project/benchmarks/glm54/full/$service" ]];then
        cp "$project/benchmarks/glm54/full/$service" "$run/source/"
    fi
done
cp -r "$MEGA_KERNEL_DIR/python/"{blockrt,megakernel} "$run/source/"
cd "$run"
if [[ -n "${GLM_RESIDENT_SPEC:-}" ]];then
    "$PY" -B source/graph_recipes.py "$GLM_RESIDENT_SPEC" "$run/source"
    export PYTHONPYCACHEPREFIX="$run/empty-pycache" PYTHONDONTWRITEBYTECODE=1
fi
for d in "$project" "$project/3rdparty/HybridInfer" "$MEGA_KERNEL_DIR" "$env_dir/vllm" "$env_dir/vllm-ascend"; do git -C "$d" rev-parse HEAD; done >versions
find source -name '*.py' -print0 |sort -z|xargs -0 sha256sum >sha256.txt
sha256sum inputs.json >>sha256.txt
export PYTHONPATH="$run/source:$PYTHONPATH"
export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$SHMEM_HOME_PATH/shmem/lib:$LD_LIBRARY_PATH"
export LD_PRELOAD="$MEGA_KERNEL_HOME/lib/libmk_capture.so${LD_PRELOAD:+:$LD_PRELOAD}"
export PATH="/usr/bin:$PATH"
export GLM_INSPECT=target
if [[ ${GLM_RSI_MODE:-} == hot || -n ${GLM_RESIDENT_SPEC:-} ]];then
    cp "$reference/c1.json" "$run/reference.json"
    if [[ -n ${GLM_HOT_STRATEGY:-} ]];then cp "$GLM_HOT_STRATEGY" "$run/strategy.json";fi
fi
unset GLM_REGION_WITNESS
if [[ "$kind" == witness ]];then
    [[ "$GLM_TARGET_END" == 106 && "$samples" == 1 && "$length" == 32 ]]
    export GLM_REGION_WITNESS=1
fi
export GLM_SHMEM_LIB="${GLM_SHMEM_LIB:-$out/libglm54_shmem.so}"
sha256sum "$GLM_SHMEM_LIB" "$GLM_PROLOG/linear.json" "$GLM_EXPERT_OPP/report.json" "$GLM_GATE/linear.json" "$GLM_INDEX_K/linear.json" > artifacts.sha256
if [[ -n ${GLM_DAMP:-} ]];then sha256sum "$GLM_DAMP/linear.json" >>artifacts.sha256;fi
if [[ -n ${GLM_ENTRY_RMS:-} ]]; then sha256sum "$GLM_ENTRY_RMS/linear.json" >>artifacts.sha256;fi
run_target() {
    if [[ ${GLM_RSI_MODE:-} == stream ]];then
        export GLM_HTTP_PORT=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
        "$PY" -B -u source/probe.py "$run/inputs.json" "$run" --count 16 --tokens 1024 --mtp 7 --backend megakernel_target &
        pid=$!; local base="http://127.0.0.1:$GLM_HTTP_PORT"
        trap 'if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid"; wait "$pid" || :; fi' EXIT
        for i in {1..480};do
            kill -0 "$pid" || return 1
            if [[ -s listening ]] && curl --noproxy '*' -fsS --max-time 3 "$base/health" >/dev/null;then break;fi
            sleep 3
        done
        test -s listening
        if [[ -n ${GLM_RESIDENT_SPEC:-} ]];then
            printf '%s\n' "$run" > "$GLM_RESIDENT_HOME/service"
            wait "$pid"
            trap - EXIT
            date -Is >complete
            return
        fi
        if [[ "$kind" == stream_probe ]];then
            "$PY" -B source/stream_check.py "$base" "$run" "$data"
        else
            audit_args=()
            count=${GLM_RSI_SEARCH_COUNT:-16}
            source_arm=${GLM_RSI_WIRE_SOURCE:--}
            if [[ "$count" == 4 ]];then
                audit_args=(--screen "$source_arm")
            elif [[ "$count" == 16 && "$source_arm" != "-" ]];then
                audit_args=(--reuse "$source_arm")
            elif [[ "$count" != 16 ]];then
                exit 2
            fi
            if [[ "$source_arm" == "-" ]];then
                "$PY" -B source/verify.py "$base" "$run/inputs.json" "$run/c1.json" --check-text "$run/glm.jsonl"
                "$PY" -B source/audit_stream.py "$run" "$reference" --wire-only
            else
                "$PY" -B source/audit_stream.py "$source_arm" "$reference" --wire-only
            fi
            bash "$here/official.sh" "$base" "$run" "$count"
        fi
        curl --noproxy '*' -fsS -X POST -d '{}' "$base/shutdown"
        wait "$pid"
        trap - EXIT
        if [[ "$kind" == stream_probe ]];then
            "$PY" -B source/stream_check.py audit "$run" "$data"
            date -Is >diagnostic_only
            return
        fi
        date -Is >complete
        "$PY" -B source/audit_stream.py "$run" "$reference" "${audit_args[@]}"
        date -Is >audited
        return
    fi
    "$PY" -B -u source/probe.py "$run/inputs.json" "$run" --count "$samples" --tokens "$length" --mtp 7 --backend megakernel_target
    if [[ ${GLM_RSI_MODE:-} == delta ]];then date -Is >diagnostic_only;return;fi
    date -Is >complete
    if [[ ${GLM_RSI_MODE:-} == hot ]];then
        "$PY" -B source/audit_hot.py "$run" "$reference"
        date -Is >audited;return
    fi
    "$PY" -B source/audit_target.py "$run" "$reference" "$GLM_TARGET_END" "$samples" "$length"
    date -Is >audited
    if [[ "$GLM_TARGET_END" == 106 && "$samples" == 16 && "$length" == "$formal" ]];then
        "$PY" -B source/performance.py "$run" "$reference"
    fi
}
run_target
