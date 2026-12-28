LLAMA_ROOT ?= $(HOME)/.local/share/inference-build
LLAMA_REVISION ?= fd36a77cf9f29abaabf0ab43dbd0667110077e15
LLAMA_SRC ?= $(LLAMA_ROOT)/source
LLAMA_BUILD ?= $(LLAMA_ROOT)/vramlink-build
LLAMA_JOBS ?= 4
CUDA_HOME ?= /usr/local/cuda

.PHONY: help setup build run test clean ui dashboard backend backend-configure llama-source check-build-dir

help:
	@printf '%s\n' \
	  'make setup      Install VRAMlink in .venv for development' \
	  'make build      Build llama.cpp on this host (alias: backend)' \
	  'make run        Start the dashboard (aliases: ui, dashboard)' \
	  'make test       Run CPU-only unit tests after setup' \
	  'make clean      Remove compiled llama.cpp outputs on this host' \
	  'make help       Show these targets' \
	  '' \
	  'Run make build on both hosts. Each build targets its local GPU.'

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -e .

test:
	.venv/bin/python -m unittest discover -s tests -v

ui dashboard: run
run:
	LLAMA_BUILD="$(LLAMA_BUILD)" bash scripts/dashboard.sh

check-build-dir:
	@if test -e "$(LLAMA_BUILD)/CMakeCache.txt"; then \
	  source_dir=$$(realpath -m "$(LLAMA_SRC)") || exit 1; \
	  if ! grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$$source_dir" "$(LLAMA_BUILD)/CMakeCache.txt" || \
	     ! grep -Fxq 'CMAKE_PROJECT_NAME:STATIC=llama.cpp' "$(LLAMA_BUILD)/CMakeCache.txt"; then \
	    echo 'CMake cache mismatch. Use the original LLAMA_SRC or a fresh LLAMA_BUILD.' >&2; \
	    exit 1; \
	  fi; \
	fi

clean: check-build-dir
	@if test -f "$(LLAMA_BUILD)/CMakeCache.txt"; then \
	  cmake --build "$(LLAMA_BUILD)" --target clean; \
	else \
	  echo 'No configured build to clean.'; \
	fi

backend: build
build: backend-configure
	cmake --build "$(LLAMA_BUILD)" --parallel "$(LLAMA_JOBS)" \
	  --target ggml-rpc-server llama-server llama-bench

backend-configure: llama-source
	@compiler="$${CUDACXX:-}"; \
	if test -z "$$compiler" && test -x "$(CUDA_HOME)/bin/nvcc"; then \
	  compiler="$(CUDA_HOME)/bin/nvcc"; \
	fi; \
	if test -n "$$compiler"; then export CUDACXX="$$compiler"; fi; \
	cmake -S "$(LLAMA_SRC)" -B "$(LLAMA_BUILD)" -G Ninja \
	  -DCMAKE_BUILD_TYPE=Release \
	  -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=native \
	  -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
	  -DLLAMA_BUILD_UI=OFF

llama-source: check-build-dir
	@if test -e "$(LLAMA_SRC)/.git"; then \
	  root=$$(git -C "$(LLAMA_SRC)" rev-parse --show-toplevel) || exit; \
	  if test "$$(realpath "$$root")" != "$$(realpath "$(LLAMA_SRC)")"; then \
	    echo 'LLAMA_SRC must be the root of a Git checkout.' >&2; exit 1; \
	  fi; \
	  revision=$$(git -C "$(LLAMA_SRC)" rev-parse HEAD) || exit; \
	  expected=$$(git -C "$(LLAMA_SRC)" rev-parse --verify "$(LLAMA_REVISION)^{commit}") || exit; \
	  if test "$$revision" != "$$expected"; then \
	    echo "llama.cpp at $(LLAMA_SRC) is $$revision; expected $(LLAMA_REVISION)" >&2; \
	    echo 'Set LLAMA_REVISION to build another revision intentionally.' >&2; \
	    exit 1; \
	  fi; \
	elif test -e "$(LLAMA_SRC)"; then \
	  if test "$(origin LLAMA_SRC)" = file; then \
	    echo 'Set LLAMA_SRC explicitly to use a source directory without Git metadata.' >&2; exit 1; \
	  fi; \
	  if ! test -f "$(LLAMA_SRC)/CMakeLists.txt"; then \
	    echo "$(LLAMA_SRC) is not a llama.cpp source directory" >&2; exit 1; \
	  fi; \
	  echo 'Using source without Git metadata; revision and local changes cannot be verified.' >&2; \
	  exit 0; \
	else \
	  mkdir -p "$$(dirname "$(LLAMA_SRC)")"; \
	  git clone https://github.com/ggml-org/llama.cpp.git "$(LLAMA_SRC)" && \
	  git -C "$(LLAMA_SRC)" checkout --detach "$(LLAMA_REVISION)" || exit; \
	fi; \
	changes=$$(git -C "$(LLAMA_SRC)" status --porcelain --untracked-files=all --ignored) || exit; \
	if test -n "$$changes"; then \
	  echo 'llama.cpp source contains local, untracked or ignored files. Use a clean checkout.' >&2; \
	  exit 1; \
	fi; \
	if git -C "$(LLAMA_SRC)" submodule status --recursive | grep -q '^[+-U]'; then \
	  echo 'llama.cpp has uninitialized or mismatched submodules.' >&2; exit 1; \
	fi; \
	git -C "$(LLAMA_SRC)" submodule foreach --quiet --recursive \
	  'test -z "$$(git status --porcelain --untracked-files=all --ignored)"' || \
	  { echo 'llama.cpp has modified submodules.' >&2; exit 1; }
