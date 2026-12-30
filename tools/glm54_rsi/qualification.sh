#!/usr/bin/env bash
# A complete lease. Use trusted entrypoints, not a shell command from an agent.
set -eo pipefail
: "${NPU_POOL_HOST:?pool only}" "${NPU_POOL_RESERVATION_ID:?missing receipt}"
envdir=$1
data=$2
out=$3
shmem=$4
fx=$5
repo=$6
bins=$7
policy=$8
plan=${9:-base}
case "$plan" in base|stagger) ;; *) exit 2;; esac
base=$(dirname "$(realpath "$0")")
run=$(mktemp -d "$out/set.XXXXXXXX")
echo "GLM_VALIDATION $run"
printf '%s\n' "$NPU_POOL_HOST" > "$run/host"
printf '%s\n' "$NPU_POOL_RESERVATION_ID" "$NPU_POOL_ATTEMPT" > "$run/receipt"
export GLM_RSI_PROJECT="$repo"
export GLM_SHMEM_LIB="$fx/libglm54_shmem.so"
export GLM_HOT_STRATEGY="$policy" GLM54_QUEUE_PLAN=base
kinds=(hot delta)
if [[ ${10:-} == sample || ${10:-} == delta-only ]];then kinds=(delta);fi
if [[ ${10:-} == delta-only ]];then echo "delta" > "$run/scope";fi
for kind in "${kinds[@]}";do
    export GLM_RSI_MODE="$kind"
    if [[ "$kind" == delta ]];then
        export GLM54_QUEUE_PLAN="$plan"
        if [[ ${10:-} == sample || -f "$bins/examples/operators/glm54_combine_shared_add/glm54_combine_shared_add.o" ]];then
            export RSI_DIAGNOSTIC_SAMPLE=1
        fi
    fi
    if [[ "$kind" == delta ]];then export DELTA_CASE=8 DELTA_STRIDE=8;fi
    bash "$repo/benchmarks/glm54/full/target.sh" "$envdir" "$data" "$run" "$shmem" "$kind" \
        "$bins" "$fx/compile_linear.pCPQhwFt" "$fx/compile_gmm.qDeTfkt5" \
        "$fx/compile_linear.fOGL3AQu" 106 16 1024 "$fx/compile_linear.rRlnQz2R"
done
printf '%s\n' "$plan" > "$run/plan"
if [[ ${10:-} == sample ]];then
    date -Is >"$run/sample-only"
else
    python3 -B "$base/qualification.py" "$run" "$data" "$repo" "$bins"
fi
date -Is >"$run/complete"
