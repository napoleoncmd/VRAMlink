#!/usr/bin/env bash
set -eu
target=$(python3 "$(dirname "$0")/worker.py")
bin=$HOME/.local/share/inference-build/build/bin
tool=${1:-llama-server}
if (( $# )); then shift; else set -- --list-devices; fi
port=50052
coproc LINK { ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=8 -L 127.0.0.1:$port:127.0.0.1:$port "$target" 'bash -c '"'"'
set -eu
cd ~/.local/share/inference-fd36a77c/bin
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
'"'"''; }
pid=$LINK_PID
fd=${LINK[1]}
trap 'exec {fd}>&-; wait "$pid" || true' EXIT
read -rt 20 status <&"${LINK[0]}"
[[ $status == ready ]]
"$bin/$tool" --rpc 127.0.0.1:$port "$@"
