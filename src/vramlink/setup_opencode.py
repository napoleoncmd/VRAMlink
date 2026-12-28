"""Register the inference model for the existing local provider."""
import json
from pathlib import Path
import tempfile

from vramlink import (CONTEXT_PER_SLOT, MODEL_ALIAS, OPENCODE_OUTPUT_TOKENS,
                     OPENCODE_REASONING_EFFORT)

OPENCODE = Path.home() / ".config/opencode/opencode.json"


def configure():
    if not OPENCODE.exists():
        raise SystemExit("OpenCode config absent")
    path = OPENCODE.resolve()
    original = path.read_bytes()
    config = json.loads(original)
    provider = config.get("provider", {}).get("local")
    if provider is None:
        raise SystemExit("Configure the local OpenCode provider first")
    models = provider.setdefault("models", {})
    entry = models.setdefault(MODEL_ALIAS, {
        "tool_call": True,
        "limit": {"context": CONTEXT_PER_SLOT, "output": OPENCODE_OUTPUT_TOKENS},
        "options": {"reasoning_effort": OPENCODE_REASONING_EFFORT},
    })
    entry["name"] = "Local inference"
    entry["limit"] = {**entry.get("limit", {}), "context": CONTEXT_PER_SLOT,
                      "output": OPENCODE_OUTPUT_TOKENS}
    entry["options"] = {**entry.get("options", {}),
                        "reasoning_effort": OPENCODE_REASONING_EFFORT}
    if config != json.loads(original):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            pending.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
            if path.read_bytes() != original:
                raise SystemExit("Config changed during setup, please retry")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return f"OpenCode configured for local/{MODEL_ALIAS}"


def main():
    print(configure())


if __name__ == "__main__":
    main()
