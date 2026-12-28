"""VRAMlink application package."""

MODEL_ALIAS = "local-inference"
DEFAULT_MODEL = "Qwen3.8-27B-UD-Q4_K_M.gguf"
CONTEXT_PER_SLOT = 250000
PARALLEL_SLOTS = 1
OPENCODE_OUTPUT_TOKENS = 8192
OPENCODE_REASONING_EFFORT = "low"

__version__ = "0.1.0"
