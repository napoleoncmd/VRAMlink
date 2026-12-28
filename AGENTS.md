# Agent guide

## Project map

- `src/vramlink/`: Python application and CLI modules.
- `src/vramlink/static/`: dashboard HTML served by the local console.
- `scripts/`: host diagnostics and llama.cpp launch wrappers.
- `tests/`: standard-library unit tests.
- `config/worker.example.json`: template for the ignored local `config/worker.json`.
- `var/`: ignored dashboard benchmark baseline and local benchmark output.
- `local/` and `artifacts/`: ignored host notes and exported archives.
- `README.md`: host setup and operator instructions.

## Development

Use Python 3.10 or newer. Install the project in editable mode before invoking
its modules or commands:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The application has no runtime third-party dependencies. GPU hosts, llama.cpp,
SSH, systemd user services, and model files are only needed for live inference.

## Local state and operational boundaries

- `config/worker.json`, `var/`, model weights, and host notes are local state;
  do not add them to commits or copy their contents into documentation.
- Keep the dashboard, inference API, and RPC endpoints bound to loopback. The
  SSH tunnel is the transport for the remote worker.
- The dashboard can start and stop the user's inference service and download
  model files. Do not invoke those operations while making code changes.
- Keep downloaded model data and generated benchmark output outside the source
  package.

## Change guidance

- Use Conventional Commits for every commit: `type(scope): description`, with
  the scope optional. Choose an appropriate type such as `feat`, `fix`, `docs`,
  `refactor`, `test`, `build`, or `chore` (for example, `docs: clarify setup`).
- Preserve the standard-library-only runtime unless a dependency is necessary.
- Keep defaults and host-specific paths centralized and document operator-facing
  changes in `README.md`.
- Prefer module and console-script entry points over executing package files by
  path. Shell launchers live in `scripts/` and resolve the repository root from
  their own location.
- Assume a fresh setup while VRAMlink has no existing users. Document the
  current workflow in the README and pull requests. Skip upgrade instructions,
  migration warnings and legacy compatibility notes unless explicitly requested.
