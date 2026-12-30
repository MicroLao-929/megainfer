#!/bin/bash
# Input arms are immutable bundles of checkout, runtime and declared plan.
# The pool holds one lease throughout each complete, sequential set.
set -eo pipefail
: "${NPU_POOL_HOST:?pool only}"
env_dir=$(realpath "$1");data=$(realpath "$2");out=$(realpath "$3");shmem=$(realpath "$4")
fx=$(realpath "$5"); shift 5
me=$(realpath "$(dirname "$0")/../../..")
test -s "$data/c1.json" && test -f "$data/complete"
group=$(mktemp -d "$out/set.XXXXXXXX")
echo "GLM_SET $group"
cd "$group"
printf '%s\n' "$NPU_POOL_HOST" > host
printf '%s\n' "${NPU_POOL_RESERVATION_ID:-unknown}" "${NPU_POOL_ATTEMPT:-unknown}" > receipt
arm=${GLM_ARM_OFFSET:-0}
while (( $# )); do
    (( $# >= 4 ))
    kind=$1; repo=$(realpath "$2"); bins=$(realpath "$3"); plan=$4; shift 4
    arm=$((arm+1))
    unset GLM_RSI_PROGRESS_FILE
    mode=off
    case "$plan" in
      base+on|stagger+on) mode=on; plan=${plan%+on}
        : "${NPU_POOL_RESERVATION_ID:?}" "${NPU_POOL_ATTEMPT:?}"
        export GLM_RSI_PROGRESS_FILE="${GLM_PROGRESS_PARENT:-$out}/progress-${NPU_POOL_RESERVATION_ID}-${NPU_POOL_ATTEMPT}.jsonl";;
      base|stagger) ;;
      *) exit 2;;
    esac
    export GLM_RSI_OBSERVE="$mode"
    printf '%s %s %s %s\n' "$arm" "$kind" "$plan" "$mode" >> "$group/settings"
    export GLM_RSI_PROJECT="$repo"
    export GLM_RSI_ARM="$arm" GLM_RSI_ROLE="$kind"
    echo "ARM $kind $repo $bins $plan" |tee -a order
    case $kind in
        native)
            GLM_OFFICIAL=1 bash "$me/benchmarks/glm54/run.sh" "$env_dir" "$data" "$group" native ;;
        stream|hot|offline)
            case "$plan" in base|stagger) ;; *) exit 2;; esac
            export GLM_SHMEM_LIB="$fx/libglm54_shmem.so"
            export GLM_RSI_MODE="$kind" GLM54_QUEUE_PLAN="$plan"
            if [[ "$kind" == offline ]];then unset GLM_RSI_MODE;fi
            bash "$me/benchmarks/glm54/full/target.sh" "$env_dir" "$data" "$group" "$shmem" "$kind" \
               "$bins" "$fx/compile_linear.pCPQhwFt" "$fx/compile_gmm.qDeTfkt5" \
               "$fx/compile_linear.fOGL3AQu" 106 16 1024 "$fx/compile_linear.rRlnQz2R"
            unset GLM_RSI_MODE GLM54_QUEUE_PLAN GLM_SHMEM_LIB ;;
        *) exit 2;;
    esac
done
date -Is > complete
echo "GLM_SET_DONE $group"
