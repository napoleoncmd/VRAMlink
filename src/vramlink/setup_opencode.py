"""Migrate the model ID and display name for the existing local provider."""
import json
from pathlib import Path
import tempfile

from vramlink import MODEL_ALIAS

OPENCODE = Path.home() / ".config/opencode/opencode.json"


def configure():
    if not OPENCODE.exists():
        raise SystemExit("OpenCode config absent")
    path = OPENCODE.resolve()
    original = path.read_bytes()
    config = json.loads(original)
    models = config["provider"]["local"]["models"]
    legacy = "qwen3-coder"
    if legacy in models and MODEL_ALIAS in models:
        raise SystemExit("Both model IDs exist. Resolve the conflict in OpenCode first.")
    if legacy in models:
        models[MODEL_ALIAS] = models.pop(legacy)
    if MODEL_ALIAS not in models:
        raise SystemExit("No compatible local model entry found")
    models[MODEL_ALIAS]["name"] = "Local inference"
    for key in ("model", "small_model"):
        if config.get(key) == f"local/{legacy}":
            config[key] = f"local/{MODEL_ALIAS}"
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
