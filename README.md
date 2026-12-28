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
