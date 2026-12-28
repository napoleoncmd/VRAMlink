"""Model inventory, verified downloads and per-launch throughput measurements."""
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid

from vramlink import DEFAULT_MODEL
from vramlink.paths import project_root

ROOT = project_root()
MODELS = Path.home() / "models"
STORE = Path.home() / ".local/state/inference-console"
DEFAULT = DEFAULT_MODEL
CATALOG = {
    DEFAULT: (16.6, "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529"),
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf": (18.6, "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad"),
    "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf": (18.6, "6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0"),
    "Qwen3-32B-Q4_K_M.gguf": (19.8, "8df67573b2c23484e02ec7af295e39bed7ee774f3771d5fda2978265b59370e7"),
}
progress = ""
download_lock = threading.Lock()


def installed():
    return {p.name for p in MODELS.glob("*.gguf") if p.is_file() and not p.is_symlink()
            and "-of-" not in p.name}


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()


def download(name):
    global progress
    try:
        size, expected = CATALOG[name]
        repo = name.removesuffix("-Q4_K_M.gguf").removesuffix("-UD") + "-GGUF"
        url = f"https://huggingface.co/unsloth/{repo}/resolve/main/{name}"
        MODELS.mkdir(exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=MODELS) as output:
            with urllib.request.urlopen(url, timeout=90) as response:
                while chunk := response.read(4 << 20):
                    digest.update(chunk)
                    output.write(chunk)
                    progress = f"{name} · {output.tell()/1e9:.2f} / ~{size} GB"
            if digest.hexdigest() != expected:
                raise ValueError("SHA-256 mismatch")
            output.flush()
            os.link(output.name, MODELS / name)
        progress = f"Verified and installed {name}"
    except Exception as error:
        progress = f"Download failed · {error}"
    finally:
        download_lock.release()


def enqueue(name):
    global progress
    if not download_lock.acquire(False):
        raise RuntimeError("Another download is running")
    progress = "Connecting to Hugging Face…"
    threading.Thread(target=download, args=(name,), daemon=True).start()


def measure():
    output = subprocess.check_output([sys.executable, "-m", "vramlink.bench", "--speed"],
                                     timeout=900, text=True)
    a, b, c, pair = map(json.loads, output.splitlines())
    singles = [x["results"][0] for x in (a, b, c)]
    speed = statistics.median(x["timings"]["predicted_per_second"] for x in singles)
    latency = statistics.median(x["ttft"] for x in singles)
    return (f"{speed:.2f} tok/s single · {pair['aggregate_tps']:.2f} tok/s combined"
            f" · {latency*1000:.0f} ms first token")


def monitor(name):
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / (os.environ.get("INVOCATION_ID") or uuid.uuid4().hex)
    record = dict(name=name, date=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def save(status, pending=False, cached=False):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(record, status=status, pending=pending, cached=cached)))
        tmp.replace(path)

    save("Loading", True)
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("API did not become ready")
        with urllib.request.urlopen("http://127.0.0.1:8080/props", timeout=5) as r:
            if json.load(r).get("model_path") != str(MODELS / name):
                raise RuntimeError("Cannot verify serving model")
        if name in saved_results(read_records()):
            save("Using saved benchmark", cached=True)
            return
        save("Benchmarking…", True)
        result = measure()
        record["result"] = result
        save(result)
    except Exception as error:
        save(f"Benchmark failed · {error}")


def read_records():
    records = {}
    for path in STORE.glob("*"):
        if path.suffix:
            continue
        try:
            records[path.name] = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
    return dict(sorted(records.items(), key=lambda x: x[1]["date"], reverse=True))


def saved_results(records):
    results = {}
    for row in records.values():
        # Older runs stored the measurement directly in the status field.
        if row["pending"]:
            continue
        if row.get("result"):
            results.setdefault(row["name"], row["result"])
        elif row["status"].endswith(" ms first token") and " tok/s single" in row["status"]:
            results.setdefault(row["name"], row["status"])
    return results


def panel(invocation, state):
    records = read_records()
    saved = saved_results(records)
    current = records.get(invocation, {}).get("name")
    history = []
    latest = {}
    for ident, row in records.items():
        if row.get("cached"):
            continue
        status = row["status"]
        if row["pending"] and ident != invocation:
            status = "Interrupted or inactive · check journal"
        latest.setdefault(row["name"], status)
        history.append(f'<p>{escape(row["date"])} · {escape(row["name"])}<br>{escape(status)}</p>')
    local = installed()
    cards = []
    for name in sorted(local | CATALOG.keys()):
        active = name == current
        if name in local:
            action = "load"
            label = "Reload" if active else "Load"
            disabled = state not in ("active", "inactive", "failed")
            info = saved.get(name) or latest.get(name, "Installed · no runs yet")
        else:
            action, label = "download", f"Download ~{CATALOG[name][0]} GB"
            disabled = download_lock.locked()
            info = "Available from Unsloth · Hugging Face"
        cards.append(f"""<div class="line"><div><b>{'● Selected · ' if active else ''}{escape(name)}</b>
        <br>{escape(info)}</div><button data-action="{action}/{key(name)}"
        {'disabled' if disabled else ''}>{label}</button></div>""")
    title = current or ("Model unknown" if state == "active" else "Inference service")
    return escape(title), f"""<section class="wide"><small>MODEL REGISTRY</small>
    <p>Each model is benchmarked once. Results are saved locally. Target ≥30 tok/s single stream.</p>
    {escape(progress)}{''.join(cards)}
    <details><summary>Benchmark history ({len(history)})</summary>{''.join(history)}</details></section>"""


if __name__ == "__main__":
    monitor(sys.argv[1])
