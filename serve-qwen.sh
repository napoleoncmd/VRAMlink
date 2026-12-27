#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
model=${INFERENCE_MODEL:-Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf}
split=60,40
cache=f16
if [[ $model == Qwen3-32B-Q4_K_M.gguf ]]; then
    split=48,52
    cache=q8_0
fi
echo "Loading $model on CUDA0,RPC0 with layer split $split and KV cache $cache" >&2
python3 registry.py "$model" &
exec bash with-worker.sh llama-server -m "$HOME/models/$model" \
  --alias qwen3-coder --host 127.0.0.1 --port 8080 --jinja \
  --device CUDA0,RPC0 --split-mode layer --tensor-split "$split" -ctk "$cache" -ctv "$cache" -ngl 99 -fa on \
  -c 32768 -np 2 "$@"
