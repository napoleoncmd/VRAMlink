# VRAMlink

VRAMlink runs one GGUF language model across two NVIDIA GPUs on separate Linux machines.
The primary runs llama.cpp and serves a local OpenAI-compatible API. A worker
runs the RPC backend over an SSH tunnel. The browser console manages downloads,
model switching, GPU telemetry, logs and throughput measurements.

This targets two trusted Ubuntu hosts with one GPU each, a direct IPv4 link
and key-based SSH. The starting profiles were developed on two 16 GiB GPUs.
Memory needs vary with model, context and split. This is an inference tool,
not a general-purpose cluster scheduler.

## Prepare both hosts

Install compatible NVIDIA drivers, CUDA toolkit (including nvcc), a compatible
C++ compiler, Git, CMake, Ninja, Bash, OpenSSH and iproute2. The primary also
needs Python 3.10+ (standard library only), curl for the example and a systemd
user session. Enable the SSH server on the worker. Check both machines with
`nvidia-smi` and `nvcc --version`.

Build the same llama.cpp revision **on each host**. Start with a fresh build
directory. The example targets the GPU present on each machine.

```bash
mkdir -p ~/.local/share/inference-build
cd ~/.local/share/inference-build
git clone https://github.com/ggml-org/llama.cpp.git source
git -C source checkout fd36a77cf9f29abaabf0ab43dbd0667110077e15
cmake -S source -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --parallel 4 --target ggml-rpc-server llama-server llama-bench
```

On the **worker only**, create the runtime link if the destination is unused.

```bash
ln -sT ~/.local/share/inference-build/build ~/.local/share/inference-fd36a77c
```

## Connect from the primary

From the project directory, install the Python package and copy
`config/worker.example.json` to the ignored local `config/worker.json`.
Replace the example login and address with the worker's SSH username and
direct IPv4 address. Set `interface` to the primary's Ethernet device
(`ip -br addr`). Verify the SSH host fingerprint on first connection and
configure a key usable without prompts by your systemd user session.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
cp -n config/worker.example.json config/worker.json
bash scripts/check-hosts.sh --build --worker
bash scripts/with-worker.sh
```

Look for both CUDA0 and RPC0. A gateway or unexpected interface will stop
the launch. Check `ip -4 route get WORKER_IP` if that happens. Port 50052
must be free on both machines. The worker process runs for the SSH session.
Keep RPC, the console and the API on loopback. They have no application
authentication. Use trusted machines and model files only.

## Serve and measure

Run `vramlink-dashboard` and open http://127.0.0.1:8765. Download a catalog
model (allow at least 20 GB free per model) and click **Load** after checksum
verification. Alternatively place a single, unsplit GGUF file in `~/models`.
Downloads come from Unsloth on Hugging Face. Review the model's license before use.

Wait for **Ready**. The service uses the alias `qwen3-coder` even when switching
models. Loading another model interrupts active requests.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-coder","messages":[{"role":"user","content":"Hello!"}]}'
```

The first successful benchmark per filename is cached under
`~/.local/state/inference-console`. To record a separate dashboard baseline,
run `mkdir -p var && vramlink-bench --speed > var/results.jsonl` while the server is idle.
Compare single-stream rates separately from aggregate two-request throughput.

Use **Stop** to end the service. Closing the dashboard leaves the service
running. For startup failures inspect `journalctl --user -u qwen-coder -n 50`.
For a foreground run with the default model, stop the service first and run
`bash scripts/serve-qwen.sh`. Adjust the split and context in that script for smaller GPUs.

## Development

Run `python -m unittest discover -s tests -v` without GPUs or model downloads.
Keep host configuration, diagnostics and generated results private. The
optional `vramlink-opencode-setup` command only renames an existing OpenCode
`local/qwen3-coder` provider entry. It is unnecessary for VRAMlink.

The repository uses a `src/` package layout: Python modules are under
`src/vramlink/`, launchers are under `scripts/`, tests are under `tests/`, and
the worker template is under `config/`. Runtime benchmark output belongs in
ignored `var/`; private notes and exported archives are kept under ignored
`local/` and `artifacts/`. `AGENTS.md` documents the project map and agent workflow.

## License

MIT covers the code in this repository. Model weights and llama.cpp are distributed separately under their own licenses.
