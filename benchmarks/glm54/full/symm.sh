#!/bin/bash
set -eo pipefail
here=$(dirname "$(realpath "$0")")
shmem=$(realpath "$2")/shmem
out=$(realpath "$3")
cd "$1"
source bin/env.sh
/usr/bin/c++ -O2 -fPIC -std=c++17 -shared "$here/symm.cpp" \
 -I"$shmem/include" -I"$shmem/include/host_device" -I"$shmem/include/host" \
 -I"$ASCEND_TOOLKIT_HOME/include" -I"$ASCEND_TOOLKIT_HOME/aarch64-linux/include" \
 -L"$ASCEND_TOOLKIT_HOME/aarch64-linux/lib64" -L"$shmem/lib" \
 -Wl,-z,defs -lshmem -lascendcl -o "$out/libglm54_shmem.so"
LD_LIBRARY_PATH="$shmem/lib:$LD_LIBRARY_PATH" ldd "$out/libglm54_shmem.so"
