"""One-time display name change for the existing local provider."""
import json
from pathlib import Path
import tempfile

OPENCODE = Path.home() / ".config/opencode/opencode.json"


def configure():
    if not OPENCODE.exists():
        raise SystemExit("OpenCode config absent")
    path = OPENCODE.resolve()
    original = path.read_bytes()
    config = json.loads(original)
    entry = config["provider"]["local"]["models"]["qwen3-coder"]
    label = "Local inference"
    if entry.get("name") != label:
        entry["name"] = label
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            pending.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
            if path.read_bytes() != original:
                raise SystemExit("Config changed during setup, please retry")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return "OpenCode display name set to Local inference"


def main():
    print(configure())


if __name__ == "__main__":
    main()
