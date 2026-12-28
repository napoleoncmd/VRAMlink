"""VRAMlink management console for the two-host inference service."""
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from pathlib import Path
import subprocess
import urllib.request

from vramlink import CONTEXT_PER_SLOT, MODEL_ALIAS, PARALLEL_SLOTS, registry
from vramlink import worker as link
from vramlink.paths import project_root

ROOT = project_root()
PAGE = Path(__file__).resolve().parent / "static" / "dashboard.html"
HOST = "127.0.0.1:8765"
UNIT = f"{MODEL_ALIAS}.service"

ACTIONS = {
    "/start": ["systemd-run", "--user", "--unit=" + UNIT, "--collect",
               "/usr/bin/bash", str(ROOT / "scripts" / "serve-inference.sh")],
    "/stop": ["systemctl", "--user", "stop", UNIT],
}
for variable in ("LLAMA_ROOT", "LLAMA_BUILD", "LLAMA_WORKER_BUILD"):
    if os.environ.get(variable):
        ACTIONS["/start"].insert(4, "--setenv=" + variable + "=" + os.environ[variable])


def run(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, errors="replace",
                                stdin=subprocess.DEVNULL, timeout=7)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Command failed")
    return result.stdout.strip()


def gpu(worker=False):
    prefix = []
    try:
        if worker:
            prefix = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
                      "-oConnectTimeout=3", link.checked_target()]
        row = run(*prefix, "nvidia-smi", "-i", "0",
                  "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                  "--format=csv,noheader,nounits")
        name, used, total, load, temp = row.split(", ")
        return f"""<strong>{escape(name)}</strong>
        <div class="line">VRAM <b>{int(used):,} / {int(total):,} MiB</b></div>
        <progress value="{int(used)}" max="{int(total)}"></progress>
        GPU load {int(load)}% &nbsp; · &nbsp; {int(temp)} °C"""
    except (RuntimeError, ValueError, IndexError, OSError, subprocess.SubprocessError) as error:
        return "Telemetry unavailable<br>" + escape(str(error))


def health():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as response:
            if json.load(response).get("status") == "ok":
                return '<span class="ready">● Ready</span>'
            return "Unexpected response"
    except (OSError, ValueError):
        return "Unavailable"


def benchmarks():
    rows = []
    try:
        for line in (ROOT / "var" / "results.jsonl").read_text().splitlines():
            data = json.loads(line)
            if "results" not in data:
                continue
            single = len(data["results"]) == 1
            item = data["results"][0]
            label = escape(item["topic"].capitalize()) if single else "Concurrent · combined"
            rate = item["timings"]["predicted_per_second"] if single else data["aggregate_tps"]
            rows.append(f'<div class="line">{label}<b>{rate:.2f} tok/s</b></div>'
                        f'<progress value="{rate}" max="{max(200, rate)}"></progress>')
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return "Run vramlink-bench --speed &gt; var/results.jsonl to record a baseline"
    return "".join(rows)


control = threading.Lock()


def dispatch(path):
    action, _, token = path.lstrip("/").partition("/")
    if action == "download":
        for name in registry.CATALOG:
            if token == registry.key(name) and name not in registry.installed():
                registry.enqueue(name)
                return "Download requested"
        raise ValueError
    with control:
        if path in ACTIONS:
            run(*ACTIONS[path])
        elif action == "load":
            name = next((n for n in registry.installed() if registry.key(n) == token), None)
            if not name:
                raise ValueError
            state = run("systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value")
            if state == "active":
                run(*ACTIONS["/stop"])
            elif state not in ("inactive", "failed"):
                raise RuntimeError("Wait for the current service transition")
            start = ACTIONS["/start"]
            run(*start[:4], "--setenv=INFERENCE_MODEL=" + name, *start[4:])
        else:
            raise ValueError
    return "Command completed"


def snapshot():
    try:
        state = run("systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value")
    except RuntimeError as error:
        state = "Unknown · " + str(error)
    try:
        invocation = run("systemctl", "--user", "show", UNIT, "-p", "InvocationID", "--value")
    except RuntimeError:
        invocation = ""
    title, panel = registry.panel(invocation, state)
    profile = ("48% primary / 52% worker · Q8_0 KV"
               if title == "Qwen3-32B-Q4_K_M.gguf" else "60% primary / 40% worker · F16 KV")
    if title in ("Model unknown", "Inference service"):
        profile = "Depends on selected model"
    try:
        logs = run("journalctl", "--user", "-u", UNIT, "-n", "25", "--no-pager")
    except RuntimeError as error:
        logs = str(error)
    return f"""
    <section class="wide hero"><div><small>MODEL SERVICE</small><h2>{title}</h2>
    {escape(UNIT)} &nbsp; / &nbsp; {escape(state)}</div>
    <div><small>API HEALTH</small><strong>{health()}</strong>127.0.0.1:8080/v1</div>
    <div><button data-action="start" {'' if state in ('inactive','failed') else 'disabled'}>Start inference</button>
    <button data-action="stop" {'' if state in ('active','activating') else 'disabled'}>■ Stop</button></div></section>
    {panel}
    <section><small>PRIMARY · CUDA0</small><h2>Local</h2>{gpu()}</section>
    <section><small>WORKER · RPC0</small><h2>Remote</h2>{gpu(True)}</section>
    <section><small>LOCAL BASELINE</small>{benchmarks()}</section>
    <section><small>INFERENCE DEFAULTS</small>
    <div class="line">Layer split<b>{profile}</b></div>
    <div class="line">Context per slot<b>{CONTEXT_PER_SLOT:,} tokens</b></div>
    <div class="line">Parallel slots<b>{PARALLEL_SLOTS}</b></div>
    <div class="line">Worker link<b>Direct IPv4 · SSH</b></div></section>
    <section class="wide"><small>SERVICE JOURNAL · LAST 25 ENTRIES</small>
    <pre>{escape(logs)}</pre></section>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, code=200, mime="text/html"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send_error(403)
        if self.path == "/":
            return self.reply(PAGE.read_text())
        if self.path == "/status":
            return self.reply(snapshot())
        self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != HOST or self.headers.get("Origin") != "http://" + HOST:
            return self.send_error(403)
        try:
            self.reply(dispatch(self.path), mime="text/plain")
        except ValueError:
            self.send_error(404)
        except RuntimeError as error:
            self.reply(str(error), 500, "text/plain")


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Open http://" + HOST, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
