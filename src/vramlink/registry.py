"""Model inventory, verified downloads and per-launch throughput measurements."""
from datetime import datetime, timezone
import hashlib
from html import escape
import ipaddress
import json
import os
from pathlib import Path
import statistics
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from urllib.parse import unquote, urlsplit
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


def _validate_public_https_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Use a direct HTTPS URL to a single GGUF file")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Credentials and fragments are not allowed in the URL")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid URL port") from error
    if port not in (None, 443):
        raise ValueError("Only HTTPS on port 443 is supported")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local")):
        raise ValueError("Local network URLs are not allowed")
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as error:
        raise ValueError("Could not resolve the URL host") from error
    if not addresses or any(not ipaddress.ip_address(row[4][0].split("%")[0]).is_global
                            for row in addresses):
        raise ValueError("URL host must resolve only to public addresses")
    return parsed


def _validated_url(url):
    parsed = _validate_public_https_url(url)
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+()-]*\.gguf", name):
        raise ValueError("URL must end in a single-file .gguf filename")
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", name):
        raise ValueError("Split GGUF files are not supported; use a single-file GGUF")
    return name


class PublicHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        _validate_public_https_url(new_url)
        return super().redirect_request(request, file_pointer, code, message, headers, new_url)


def download_url(url, name, on_complete=None):
    global progress
    try:
        MODELS.mkdir(exist_ok=True)
        if name in installed():
            raise ValueError("Model is already installed; use its Load button")
        reserve = 256 * 1024 * 1024
        available = max(0, shutil.disk_usage(MODELS).free - reserve)
        opener = urllib.request.build_opener(PublicHttpsRedirectHandler())
        with tempfile.NamedTemporaryFile(dir=MODELS) as output:
            with opener.open(url, timeout=90) as response:
                header = response.read(4)
                if header != b"GGUF":
                    raise ValueError("URL did not return a GGUF model file")
                output.write(header)
                raw_length = response.headers.get("Content-Length")
                try:
                    expected = int(raw_length) if raw_length is not None else None
                except ValueError:
                    expected = None
                if expected is not None and expected > available:
                    raise ValueError("Not enough free space in ~/models")
                while chunk := response.read(4 << 20):
                    output.write(chunk)
                    size = output.tell()
                    if size > available:
                        raise ValueError("Download stopped: not enough free space in ~/models")
                    total = f" / {expected/1e9:.2f} GB" if expected else " downloaded"
                    progress = f"{name} · {size/1e9:.2f} GB{total}"
            if not output.tell():
                raise ValueError("The URL returned an empty file")
            if expected is not None and output.tell() != expected:
                raise ValueError("Download ended before the advertised file size")
            output.flush()
            os.link(output.name, MODELS / name)
        progress = f"Downloaded {name}; starting inference…"
        if on_complete:
            on_complete(name)
        progress = f"Downloaded and requested {name} to load"
    except Exception as error:
        if isinstance(error, ValueError):
            detail = str(error)
        elif hasattr(error, "code"):
            detail = f"HTTP error {error.code}"
        else:
            detail = type(error).__name__
        progress = f"Download/load failed for {name} · {detail}"
    finally:
        download_lock.release()


def enqueue_url(url, on_complete=None):
    global progress
    name = _validated_url(url)
    if name in installed():
        raise ValueError("Model is already installed; use its Load button")
    if not download_lock.acquire(False):
        raise RuntimeError("Another download is running")
    progress = f"Preparing {name}…"
    threading.Thread(target=download_url, args=(url, name, on_complete), daemon=True).start()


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
    <form id="model-url-form">
      <label>Direct HTTPS URL to one GGUF file
        <input id="model-url" name="url" type="url" required
          placeholder="https://huggingface.co/.../resolve/main/model.gguf"
          {'disabled' if download_lock.locked() else ''}>
      </label>
      <button type="submit" {'disabled' if download_lock.locked() else ''}>Download &amp; load</button>
    </form>
    <p>Use a direct link to a single .gguf file. The model downloads to ~/models and loads when ready.
    Repository pages and split GGUF files are not supported.</p>
    {escape(progress)}{''.join(cards)}
    <details><summary>Benchmark history ({len(history)})</summary>{''.join(history)}</details></section>"""


if __name__ == "__main__":
    monitor(sys.argv[1])
