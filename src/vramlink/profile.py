"""Persistent, validated inference profile settings."""
import json
import os
from pathlib import Path
import tempfile

from vramlink import CONTEXT_PER_SLOT, PARALLEL_SLOTS

STORE = Path.home() / ".config/vramlink/inference.json"
OBSERVATIONS = Path.home() / ".local/state/vramlink/observations.jsonl"
DEFAULTS = {"context_per_slot": CONTEXT_PER_SLOT, "parallel_slots": PARALLEL_SLOTS,
            "primary_split": 50, "cache_type": "q8_0"}
CACHE_TYPES = {"f16", "q8_0"}


def validate(value):
    if not isinstance(value, dict):
        raise ValueError("Expected an inference profile object")
    result = dict(DEFAULTS)
    for key in result:
        if key in value:
            result[key] = value[key]
    if type(result["context_per_slot"]) is not int or not 4096 <= result["context_per_slot"] <= 250000:
        raise ValueError("Context per slot must be from 4,096 to 250,000")
    if type(result["parallel_slots"]) is not int or result["parallel_slots"] not in (1, 2):
        raise ValueError("Parallel slots must be 1 or 2")
    if type(result["primary_split"]) is not int or not 20 <= result["primary_split"] <= 80:
        raise ValueError("Primary layer split must be from 20 to 80 percent")
    if result["cache_type"] not in CACHE_TYPES:
        raise ValueError("KV cache must be f16 or q8_0")
    return result


def load(path=None):
    path = path or STORE
    try:
        return validate(json.loads(path.read_text()))
    except FileNotFoundError:
        return dict(DEFAULTS)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read inference profile: {error}") from error


def save(value, path=None):
    value = validate(value)
    path = path or STORE
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".inference-")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)
    return value


def record(value, rating, compaction, note, path=None):
    value = validate(value)
    if type(rating) is not int or not 1 <= rating <= 5:
        raise ValueError("Rating must be from 1 to 5")
    if compaction not in {"not-tested", "worked", "failed"}:
        raise ValueError("Invalid compaction result")
    note = str(note).strip()[:500]
    path = path or OBSERVATIONS
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = {"timestamp": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
              "profile": value, "rating": rating, "compaction": compaction, "note": note}
    with path.open("a") as stream:
        os.chmod(path, 0o600)
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def recent(path=None, limit=8):
    path = path or OBSERVATIONS
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return rows[-limit:][::-1]
    except (OSError, json.JSONDecodeError):
        return []


if __name__ == "__main__":
    value = load()
    print(value["context_per_slot"], value["parallel_slots"],
          f'{value["primary_split"]},{100-value["primary_split"]}', value["cache_type"])
