"""VRAMlink management console for the two-host inference service."""
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from pathlib import Path
import subprocess
import urllib.request
from urllib.parse import parse_qs

from vramlink import MODEL_ALIAS, registry, profile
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


def active_launch():
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            raw = (process / "cmdline").read_bytes().split(b"\0")
            args = [item.decode(errors="replace") for item in raw if item]
        except OSError:
            continue
        if not any(Path(item).name == "llama-server" for item in args):
            continue
        result = {}
        for option, label in (("--tensor-split", "split"), ("-ctk", "cache K"),
                              ("-ctv", "cache V")):
            if option in args and args.index(option) + 1 < len(args):
                result[label] = args[args.index(option) + 1]
        return result
    return {}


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


def start_model(name):
    state = run("systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value")
    if state == "active":
        run(*ACTIONS["/stop"])
    elif state not in ("inactive", "failed"):
        raise RuntimeError("Wait for the current service transition")
    start = ACTIONS["/start"]
    run(*start[:4], "--setenv=INFERENCE_MODEL=" + name, *start[4:])


def load_downloaded(name):
    with control:
        start_model(name)


def dispatch(path, payload=None):
    action, _, token = path.lstrip("/").partition("/")
    if path == "/download-url":
        url = (payload or {}).get("url", "").strip()
        registry.enqueue_url(url, load_downloaded)
        return "Download queued. Inference will load the model when the download finishes."
    if action == "download":
        for name in registry.CATALOG:
            if token == registry.key(name) and name not in registry.installed():
                registry.enqueue(name)
                return "Download requested"
        raise ValueError
    with control:
        if path == "/profile":
            value = profile.save(payload or {})
            state = run("systemctl", "--user", "show", UNIT, "-p", "ActiveState", "--value")
            if state == "active":
                run(*ACTIONS["/stop"])
            elif state not in ("inactive", "failed"):
                raise RuntimeError("Wait for the current service transition")
            if state != "inactive" or payload.get("apply_when_stopped", True):
                run(*ACTIONS["/start"])
            return "Profile saved; inference is restarting with the new settings."
        if path == "/observation":
            profile.record(payload.get("profile", {}), payload.get("rating"),
                           payload.get("compaction"), payload.get("note", ""))
            return "Observation saved."
        if path in ACTIONS:
            run(*ACTIONS[path])
        elif action == "load":
            name = next((n for n in registry.installed() if registry.key(n) == token), None)
            if not name:
                raise ValueError
            start_model(name)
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
    settings = profile.load()
    active_context = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/props", timeout=2) as response:
            props = json.load(response)
        active_context = props.get("default_generation_settings", {}).get("n_ctx")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    configured_split = settings["primary_split"]
    actual = active_launch()
    split = actual.get("split", "").split(",")
    active_description = (f'{split[0]}% primary / {split[1]}% worker · '
                          f'{actual.get("cache K", "unknown").upper()} KV'
                          if len(split) == 2 else "Server launch settings unavailable")
    observations = "".join(
        f'<article class="observation"><b>{escape(str(row.get("timestamp", "")))}</b> · '
        f'{row.get("rating", "?")}/5 · compaction {escape(str(row.get("compaction", "not-tested")))}'
        f'<div>{escape(str(row.get("note", "")))}</div></article>'
        for row in profile.recent()) or "No observations yet. Record a rating after a run."
    experiment = f"""
    <section class="wide"><small>INFERENCE PROFILE · APPLY RESTARTS THE SERVICE</small>
    <p>Current server context: <b>{f'{active_context:,}' if isinstance(active_context, int) else 'Unavailable'}</b>
    &nbsp; · &nbsp; Saved profile: <b>{settings['context_per_slot']:,} per slot · {settings['parallel_slots']} slot(s)</b></p>
    <p>Active split/cache: <b>{active_description}</b></p>
    <form id="profile-form">
      <label>Context per slot <input name="context_per_slot" type="number" min="4096" max="250000" step="1024" value="{settings['context_per_slot']}" required></label>
      <label>Parallel slots <select name="parallel_slots"><option value="1" {'selected' if settings['parallel_slots']==1 else ''}>1</option><option value="2" {'selected' if settings['parallel_slots']==2 else ''}>2</option></select></label>
      <label>Primary layer split (%) <input name="primary_split" type="number" min="20" max="80" value="{configured_split}" required></label>
      <label>KV cache <select name="cache_type"><option value="f16" {'selected' if settings['cache_type']=='f16' else ''}>F16 · more memory</option><option value="q8_0" {'selected' if settings['cache_type']=='q8_0' else ''}>Q8_0 · lower memory</option></select></label>
      <button type="submit">Save and restart</button>
    </form></section>
    <section><small>PROFILE FEEDBACK</small><form id="observation-form">
      <input type="hidden" name="profile" value="{escape(json.dumps(settings), quote=True)}">
      <label>Run rating <select name="rating"><option value="5">5 · excellent</option><option value="4">4 · good</option><option value="3" selected>3 · mixed</option><option value="2">2 · poor</option><option value="1">1 · failed</option></select></label>
      <label>Compaction <select name="compaction"><option value="not-tested">Not tested</option><option value="worked">Worked</option><option value="failed">Failed</option></select></label>
      <label>Note <input name="note" maxlength="500" placeholder="What happened?" /></label>
      <button type="submit">Record observation</button></form></section>
    <section><small>RECENT OBSERVATIONS</small>{observations}</section>"""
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
    {experiment}
    <section><small>WORKER LINK</small><div class="line">Transport<b>Direct IPv4 · SSH</b></div></section>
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
            length = min(int(self.headers.get("Content-Length", "0")), 4096)
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            values = parse_qs(raw, keep_blank_values=True)
            payload = {key: entries[-1] for key, entries in values.items()}
            if self.path == "/profile":
                payload = {key: int(payload[key]) if key in {"context_per_slot", "parallel_slots", "primary_split"} else payload[key]
                           for key in payload}
            elif self.path == "/observation":
                payload["rating"] = int(payload.get("rating", "3"))
                payload["profile"] = json.loads(payload.get("profile", "{}"))
            self.reply(dispatch(self.path, payload), mime="text/plain")
        except ValueError as error:
            if self.path == "/download-url":
                self.reply(str(error), 400, "text/plain")
            else:
                self.send_error(400, "Invalid profile or action")
        except RuntimeError as error:
            self.reply(str(error), 500, "text/plain")


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Open http://" + HOST, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
