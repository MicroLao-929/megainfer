#!/bin/bash
set -eo pipefail
: "${NPU_POOL_HOST:?pool only}" "${NPU_POOL_RESERVATION_ID:?missing lease}" "${NPU_POOL_ATTEMPT:?}"
base=$(dirname "$(realpath "$0")")
cd "$1"
source bin/env.sh
export PY WEIGHT ROOT PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
exec python3 -B -u "$base/batch.py" "$2" "$3"
