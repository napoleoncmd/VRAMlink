#!/usr/bin/env bash
set -eu
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
target=$(python3 -m vramlink.worker)
bin=${LLAMA_BUILD:-${LLAMA_ROOT:-$HOME/.local/share/inference-build}/vramlink-build}/bin
tool=${1:-llama-server}
if (( $# )); then shift; else set -- --list-devices; fi
port=50052
printf -v worker_build_arg '%q' "${LLAMA_WORKER_BUILD:-}"
coproc LINK { ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=8 -L 127.0.0.1:$port:127.0.0.1:$port "$target" 'bash -c '"'"'
set -eu
build=${1:-$HOME/.local/share/inference-build/vramlink-build}
cd -- "$build/bin"
export LD_LIBRARY_PATH=$PWD
./ggml-rpc-server -H 127.0.0.1 -p 50052 --device CUDA0 >&2 &
pid=$!
trap "kill $pid 2>/dev/null || true" EXIT
for i in {1..100}; do
    kill -0 "$pid" || exit 1
    if ss -ltnp "sport = :50052" | grep -q "pid=$pid,"; then
        echo ready
        read -r done || true
        exit
    fi
    sleep .1
done
exit 1
'"'"'' -- "$worker_build_arg"; }
pid=$LINK_PID
fd=${LINK[1]}
trap 'exec {fd}>&-; wait "$pid" || true' EXIT
read -rt 20 status <&"${LINK[0]}"
[[ $status == ready ]]
"$bin/$tool" --rpc 127.0.0.1:$port "$@"
