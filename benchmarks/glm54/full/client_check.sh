#!/bin/bash
# Transport contract only. No engine, no completed arm, never eligible for metrics.
set -eo pipefail
: "${NPU_POOL_HOST:?run through authorized pool}"
here=$(dirname "$(realpath "$0")")
data=$(realpath "$2")
out=$(realpath "$3")
tmp=$(mktemp -d "$out/wire.XXXXXXXX")
echo "WIRE_TEST $tmp"
cd "$1"
set +u
source bin/env.sh
export ROOT PY WEIGHT
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
mkdir "$tmp/source"
cp "$here/official.py" "$tmp/source/"
cp "$data/glm.jsonl" "$tmp/"
cd "$tmp"
printf 'Transport-only replay. Not an engine measurement.\n' > TRANSPORT_TEST
"$PY" -B "$here/client_check.py" "$data" > wire.log 2>&1 &
pid=$!
trap 'kill -TERM "$pid" || true;wait "$pid" || true' EXIT
for i in {1..30};do kill -0 "$pid"; test ! -f port || break; sleep 1; done
base="http://127.0.0.1:$(cat port)"
bash "$here/official.sh" "$base" "$tmp" >check.log 2>&1 || { tail -n12 check.log |cut -c1-165; exit 1; }
mv metrics.json transport-only.json
mv official.json transport-raw.json
test "$(grep -c '^C1' wire.log)" -eq 17
echo "C1_WIRE_OK 17"
