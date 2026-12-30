#!/bin/bash
# Called in the same pool attempt as exactly one C1 endpoint.
set -eo pipefail
: "${NPU_POOL_HOST:?pool only}"
base=$1; out=$2
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
# Keep the official client single-threaded for tokenization on AArch64.
# Avoid Rayon TLS allocation after the Ascend plugin and tokenizer are loaded.
unset LD_PRELOAD
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# The HTTP client has no device role. Do not load NPU/torch backend DSOs
# in this client. The server above remains configured for Ascend.
export VLLM_PLUGINS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONUNBUFFERED=1
here=$(dirname "$(realpath "$0")")
count=${3:-16}
dataset="$out/glm.jsonl"
case "$count" in
    4) "$PY" -B "$out/source/official.py" "$out" --prepare-screen
       dataset="$out/screen.jsonl" ;;
    16) ;;
    *) exit 2 ;;
esac
PYTHONPATH="$out/source:$PYTHONPATH" "$PY" -B "$here/bench_local.py" bench serve --backend openai \
    --model glm54 --tokenizer "$WEIGHT" --base-url "$base" --endpoint /v1/completions \
    --dataset-name custom --dataset-path "$dataset" --custom-output-len 1024 \
    --skip-chat-template --disable-shuffle --no-oversample --ignore-eos \
    --disable-tqdm --num-prompts "$count" --num-warmups 1 --ready-check-timeout-sec 0 --max-concurrency 1 \
    --extra-body '{"temperature":0,"add_special_tokens":false,"return_token_ids":true}' \
    --save-result --save-detailed --result-dir "$out" --result-filename official.json \
    >"$out/benchmark.log" 2>&1 || { tail -n 15 "$out/benchmark.log" | cut -c1-240; exit 1; }
"$PY" -B "$out/source/official.py" "$out" "$count"
