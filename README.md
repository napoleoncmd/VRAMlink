# VRAMlink

VRAMlink runs one GGUF language model across two NVIDIA GPUs on separate Linux machines.
The primary runs llama.cpp and serves a local OpenAI-compatible API. A worker
runs the RPC backend over an SSH tunnel. The browser console manages downloads,
model switching, GPU telemetry, logs and throughput measurements.

This targets two trusted Ubuntu hosts with one GPU each, a direct IPv4 link
and key-based SSH. The starting profiles were developed on two 16 GiB GPUs.
Memory needs vary with model, context and split. This is an inference tool,
not a general-purpose cluster scheduler.

![VRAMlink dashboard showing model controls, GPU telemetry, benchmark results and service logs](docs/images/dashboard.png)

## Tested on

The setup shown in the dashboard connects two Linux PCs directly by Ethernet.
The primary runs the dashboard and inference API. The worker contributes its GPU
through a llama.cpp RPC backend carried over an SSH tunnel.

```mermaid
flowchart LR
    primary["Primary PC<br/>NVIDIA GeForce RTX 5080<br/>16 GiB VRAM<br/>Dashboard and inference API"]
    worker["Worker PC<br/>NVIDIA GeForce RTX 4070 Ti SUPER<br/>16 GiB VRAM<br/>llama.cpp RPC backend"]
    primary <-->|"Direct Ethernet · IPv4<br/>SSH tunnel carrying RPC"| worker
```

| Component | Primary | Worker |
| --- | --- | --- |
| CPU | AMD Ryzen 9 9950X3D | AMD Ryzen 7 7700X |
| GPU | NVIDIA GeForce RTX 5080 | NVIDIA GeForce RTX 4070 Ti SUPER |
| VRAM | 16 GiB | 16 GiB |
| System memory | 64 GB DDR5 | 64 GB DDR5 |
| OS | Ubuntu 26.04.1 LTS | Ubuntu 26.04.1 LTS |
| NVIDIA driver | 595.112.07 | 595.84 |
| CUDA runtime | 13.1 | 13.1 |

The 2.5 GbE link delivered **2.35 Gbit/s in each direction** in separate
15-second iperf3 runs. Five pings averaged 0.112 ms round trip.

### Inference results

These earlier measurements used **Qwen3-Coder-30B-A3B-Instruct Q4_K_M** with llama.cpp, a 60/40
primary/worker layer split, flash attention and two 16,384-token slots.
Each synthetic request generated 256 tokens.

| Workload | Measured throughput |
| --- | ---: |
| Single stream, 17–19 input tokens (three runs) | 144.3–145.3 tokens/s decode |
| Single stream, 14,301 input tokens | 109.5 tokens/s decode |
| Two concurrent requests, 18 input tokens each | 180 tokens/s combined |

The charts show the median of the three short-prompt runs and the single
long-prompt run. Both use one stream. The two-request result above counts
both responses over total elapsed time, including prompt processing.

```mermaid
xychart-beta
    title "Single-stream decode speed"
    x-axis ["17–19 input tokens", "14,301 input tokens"]
    y-axis "Tokens per second" 0 --> 160
    bar [145.3, 109.5]
```

Decode speed excludes prompt processing. Time to first token includes it.
The first token arrived in 83–142 ms for short prompts (median 84 ms)
and 2,698 ms for the long prompt.

```mermaid
xychart-beta
    title "Time to first token"
    x-axis ["17–19 input tokens", "14,301 input tokens"]
    y-axis "Milliseconds" 0 --> 3000
    bar [84, 2698]
```

We also verified that OpenCode v2.6.7 could use the local API to read a file
with its Read tool. The throughput figures above measure the inference server
only. Other NVIDIA GPUs may need a different model, context size or layer split.

## Development quick start

From the repository root, use GNU Make and Python 3.10+ with venv support
(`python3-venv` on Ubuntu). The unit tests run without GPUs, models or SSH.

```bash
make help
make setup
make test
```

`make setup` creates `.venv` and installs the package in editable mode.
GitHub Actions runs the same setup and tests on Python 3.10 and 3.14.
Run `make run` to open the dashboard server in the foreground. The aliases
`make ui` and `make dashboard` also work. Live inference requires both hosts.

## Prepare both hosts

Install compatible NVIDIA drivers, CUDA toolkit (including nvcc), a compatible
C++ compiler, Git, GNU Make, CMake, Ninja, Bash, OpenSSH and iproute2. The primary
also needs Python 3.10+ (standard library only), curl for the example and a systemd
user session. Enable the SSH server on the worker. Check both machines with
`nvidia-smi` and `nvcc --version`.

Build llama.cpp **on each host** from this repository with `make build`
(alias `make backend`). The target clones the pinned revision if needed
and builds for the GPU present on that host. CMake uses `CUDACXX` when set,
otherwise it uses `nvcc` under `CUDA_HOME` (default `/usr/local/cuda`) when
available, or lets CMake find CUDA through the environment. Set these before
configuring a fresh build directory. The default paths are
`~/.local/share/inference-build/source` and
`~/.local/share/inference-build/vramlink-build`. The separate build directory
preserves existing builds. A Git checkout must match the selected revision
and contain no local, untracked or ignored files. To use an existing source
archive, explicitly set `LLAMA_SRC` to its extracted directory. Git cannot
verify its revision or modifications. Override the paths with `LLAMA_SRC`,
`LLAMA_BUILD` or `LLAMA_ROOT`. Set `LLAMA_JOBS` to change build parallelism.
The primary launcher uses the selected `LLAMA_BUILD` directory (or
`LLAMA_ROOT/vramlink-build`). When using overrides, pass the same `LLAMA_BUILD`
or `LLAMA_ROOT` to `make build` and `make run`. A newly started inference
service uses that build. The worker uses its own default build directory. If
the worker build is elsewhere, set `LLAMA_WORKER_BUILD` to its absolute path
when starting the dashboard or the foreground launcher on the primary.
If the CMake cache references a different source,
set `LLAMA_SRC` to the matching Git checkout at the pinned revision or set
`LLAMA_BUILD` to a fresh directory.

```bash
make build
```

When inference is idle, `make clean` invokes CMake's clean target on this host.
It removes compiled binaries and objects and retains the source and CMake cache.
Use the same path overrides as for the build. Rebuild before serving again.

## Connect from the primary

From the project directory, install the Python package and copy
`config/worker.example.json` to the ignored local `config/worker.json`.
Replace the example login and address with the worker's SSH username and
direct IPv4 address. Set `interface` to the primary's Ethernet device
(`ip -br addr`). Verify the SSH host fingerprint on first connection and
configure a key usable without prompts by your systemd user session.

```bash
make setup
. .venv/bin/activate
cp -n config/worker.example.json config/worker.json
```

After editing `config/worker.json`, check connectivity and device discovery.

```bash
bash scripts/check-hosts.sh --build --worker
bash scripts/with-worker.sh
```

Look for both CUDA0 and RPC0. A gateway or unexpected interface will stop
the launch. Check `ip -4 route get WORKER_IP` if that happens. Port 50052
must be free on both machines. The worker process runs for the SSH session.
Keep RPC, the console and the API on loopback. They have no application
authentication. Use trusted machines and model files only.

## Serve and measure

Run `make run` and open http://127.0.0.1:8765. Press Ctrl+C to stop the dashboard.
The static HTML has no separate compile step. The launcher
adds the checkout's `src/` directory to Python's import path, so it works even
when the package is not installed in the active interpreter. Download a catalog
model (allow at least 20 GB free per model) and click **Load** after checksum
verification. Alternatively place a single, unsplit GGUF file in `~/models`.
Downloads come from Unsloth on Hugging Face. Review the model's license before use.
The default model is `Qwen3.8-27B-UD-Q4_K_M.gguf`; download it from the
dashboard or place it in `~/models` before starting the default service.
To add another model, paste a direct HTTPS URL to a single GGUF file in the
dashboard's **Model Registry** and choose **Download & load**. VRAMlink saves it
in `~/models` and starts it after the download finishes. This URL flow does not
have a catalog checksum, so use a source you trust and verify its published
checksum when available. Hugging Face repository pages are not direct GGUF
files; choose a GGUF quantization and paste its file URL. Split GGUF files are
not supported by this flow.
The default configuration provides one inference slot with a 250,000-token context and a 50/50
primary/worker layer split and Q8 KV cache. This large context requires substantial
KV-cache memory on both GPUs and may not fit with every model.
Model weights and the KV cache consume memory on each GPU: the cache for a layer
is allocated on the GPU assigned that layer. Free VRAM on one GPU does not make
up for a shortage on the other. Memory needs vary by model, layer split, cache
type, context and other GPU workloads. For example, Qwen3-Coder-30B Q4_K_M failed
to allocate its F16 KV cache with two 32,768-token slots on the tested hosts.

Use the dashboard's **Inference profile** section to change context per slot,
parallel slots, primary layer share and KV cache type. Saving a profile restarts
inference and interrupts active requests. The saved profile lives in the private
user config directory. Record a rating and compaction result after a run to keep
observations linked to the settings that produced them; these notes stay in
private user state and are not uploaded.

If a model fails to load, inspect the service journal for allocation errors.
Reduce `CONTEXT_PER_SLOT` in `src/vramlink/__init__.py` and keep the OpenCode
limit aligned; `PARALLEL_SLOTS` controls the number of simultaneous requests.
Restart the inference service to apply changes. The model-specific layer split
and KV cache type are configured in `scripts/serve-inference.sh`.

Wait for **Ready**. Use `local-inference` for every model. Switching models
interrupts active requests, but clients can keep the same model ID.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-inference","messages":[{"role":"user","content":"Hello!"}]}'
```

The first successful benchmark per filename is cached under
`~/.local/state/inference-console`. To record a separate dashboard baseline,
run `mkdir -p var && vramlink-bench --speed > var/results.jsonl` while the server is idle.
Compare single-stream rates separately from aggregate two-request throughput.

Use **Stop** to end the service. Closing the dashboard leaves the service
running. For startup failures inspect `journalctl --user -u local-inference -n 50`.
For a foreground run with the default model, stop the service first and run
`bash scripts/serve-inference.sh`.

### OpenCode

Configure the OpenAI-compatible provider named `local` with base URL
`http://127.0.0.1:8080/v1`. Run `vramlink-opencode-setup` in the activated
virtual environment on the primary to add `local-inference` to that provider.
The command sets the local model context and output limits and reasoning effort,
while preserving other model options.
Select `local/local-inference` in OpenCode. The default context limit is 250,000
tokens in the single slot, with up to 8,192 output tokens and low reasoning effort for
long coding sessions. If changing the server context,
keep the OpenCode context limit aligned with the server's per-slot limit.

## Development

Keep host configuration, diagnostics and generated results private.

The repository uses a `src/` package layout: Python modules are under
`src/vramlink/`, launchers are under `scripts/`, tests are under `tests/`, and
the worker template is under `config/`. Runtime benchmark output belongs in
ignored `var/`; private notes and exported archives are kept under ignored
`local/` and `artifacts/`. `AGENTS.md` documents the project map and agent workflow.

## License

MIT covers the code in this repository. Model weights and llama.cpp are distributed separately under their own licenses.
