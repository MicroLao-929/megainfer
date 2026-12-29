#!/usr/bin/env bash
# Invoke via pool, e.g. bash run.sh <GLM environment> <frozen dataset> <output parent> direct
set -eo pipefail
: "${NPU_POOL_HOST:?dispatch via the Ascend pool}"
here=$(dirname "$(realpath "$0")")
project=$(realpath "$here/../..")
env_dir=$(realpath "$1")
data=$(realpath "$2")
out=$(realpath "$3")
mode=$4
shift 4
case "$mode" in
    native|direct) ;;
    *) echo "expected native or direct, got $mode" >&2; exit 2 ;;
esac
cd "$env_dir"
source bin/env.sh
export ROOT WEIGHT PY ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 VLLM_HOST_IP=127.0.0.1
run=$(mktemp -d "$out/$mode-tp8.XXXXXXXX")
echo "START run=$run host=$NPU_POOL_HOST"
cp "$data/inputs.json" "$run/inputs.json"
mkdir "$run/source"
cp "$here/"{probe,verify,compare,workload,progress}.py "$run/source/"
"$PY" -B "$run/source/workload.py" --stage-text "$data/glm.jsonl" "$run/glm.jsonl"
cp -r "$project/3rdparty/HybridInfer/hybridinfer" "$run/source/"
printf '%q ' "$mode" "$@" > "$run/flags"
(cd "$run" && sha256sum inputs.json glm.jsonl source/*.py source/hybridinfer/backends/vllm_ascend/glm54/*.py >sha256.txt)
for path in "$project" "$project/3rdparty/HybridInfer" "$env_dir/vllm" "$env_dir/vllm-ascend"; do
    git -C "$path" rev-parse HEAD
done > "$run/revisions"
date -Is >"$run/start"
if [ "$mode" = direct ]; then
    export PYTHONPATH="$run/source:$PYTHONPATH"
    cd "$run"
    "$PY" -u "$run/source/probe.py" "$run/inputs.json" "$run" --count 16 --mtp 7 "$@"
else
    port=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    base="http://127.0.0.1:$port"
    args=(--served-model-name glm54 --host 127.0.0.1 --port "$port"
        --tensor-parallel-size 8 --data-parallel-size 1 --data-parallel-size-local 1
        --api-server-count 1 --pipeline-parallel-size 1 --distributed-executor-backend mp
        --enable-expert-parallel --dtype bfloat16 --quantization ascend --kv-cache-dtype fp8
        --language-model-only --no-async-scheduling --enable-chunked-prefill --no-enable-prefix-caching
        --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 4 --gpu-memory-utilization 0.90
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,24,32]}'
        --speculative-config '{"method":"mtp","num_speculative_tokens":7,"enforce_eager":false,"quantization":"ascend"}'
        --reasoning-parser glm47 --seed 42)
    printf '%q ' "$PY" "$ROOT/bin/serve.py" serve "$WEIGHT" "${args[@]}" >"$run/command.sh"
    "$PY" "$ROOT/bin/serve.py" serve "$WEIGHT" "${args[@]}" >"$run/server.log" 2>&1 &
    pid=$!
    shutdown() {
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" || true
            for i in {1..45}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
            if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid"; wait "$pid" || :; return 1; fi
        fi
        local rc=0
        wait "$pid" || rc=$?
        [[ $rc = 0 || $rc = 143 ]]
    }
    trap shutdown EXIT
    trap 'exit 130' INT TERM HUP
    for i in {1..240}; do
        kill -0 "$pid" 2>/dev/null || exit 1
        if curl --noproxy '*' -fsS --max-time 3 "$base/health" >/dev/null 2>&1; then
            date -Is >"$run/ready"
            break
        fi
        sleep 5
    done
    test -f "$run/ready"
    "$PY" "$run/source/verify.py" "$base" "$run/inputs.json" "$run/c1.json" --check-text "$run/glm.jsonl"
    if [[ ${GLM_OFFICIAL:-0} == 1 ]];then
        cp "$here/full/official.py" "$run/source/"
        bash "$here/full/official.sh" "$base" "$run"
    fi
    trap - EXIT
    shutdown
fi
date -Is >"$run/complete"
