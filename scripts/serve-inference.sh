#!/usr/bin/env bash
set -eu
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
read -r alias_name default_model < <(python3 -c 'from vramlink import MODEL_ALIAS, DEFAULT_MODEL; print(MODEL_ALIAS, DEFAULT_MODEL)')
read -r context slots < <(python3 -c 'from vramlink import CONTEXT_PER_SLOT, PARALLEL_SLOTS; print(CONTEXT_PER_SLOT * PARALLEL_SLOTS, PARALLEL_SLOTS)')
model=${INFERENCE_MODEL:-$default_model}
split=50,50
cache=q8_0
if [[ $model == Qwen3-32B-Q4_K_M.gguf ]]; then
    split=48,52
    cache=q8_0
fi
echo "Loading $model on CUDA0,RPC0 with layer split $split and KV cache $cache" >&2
python3 -m vramlink.registry "$model" &
exec bash "$PROJECT_ROOT/scripts/with-worker.sh" llama-server -m "$HOME/models/$model" \
  --alias "$alias_name" --host 127.0.0.1 --port 8080 --jinja \
  --device CUDA0,RPC0 --split-mode layer --tensor-split "$split" -ctk "$cache" -ctv "$cache" -ngl 99 -fa on \
  -c "$context" -np "$slots" "$@"
