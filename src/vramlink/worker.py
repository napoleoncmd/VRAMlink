"""Shared direct-link checks for the launcher and dashboard."""
from ipaddress import IPv4Address
import json
import re
import subprocess
import sys
from vramlink.paths import project_root


def settings():
    path = project_root() / "config" / "worker.json"
    if not path.exists():
        raise ValueError("Copy config/worker.example.json to config/worker.json and edit both fields")
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in config/worker.json")
    target = data.get("worker")
    interface = data.get("interface")
    if not isinstance(target, str) or not re.fullmatch(r"[a-zA-Z_][\w.-]*@[0-9.]+", target):
        raise ValueError("Expected user@IPv4 in config/worker.json")
    IPv4Address(target.split("@")[1])
    if not isinstance(interface, str) or not re.fullmatch(r"[\w.-]+", interface):
        raise ValueError("Invalid interface in config/worker.json")
    return target, interface


def checked_target():
    target, interface = settings()
    route = subprocess.check_output(
        ["ip", "-4", "route", "get", target.split("@")[1]], text=True, timeout=3
    ).splitlines()
    fields = route[0].split() if route else []
    if "via" in fields or "dev" not in fields or fields[fields.index("dev")+1:][:1] != [interface]:
        raise ValueError(f"Expected a direct route through {interface}")
    return target


def main():
    try:
        print(checked_target())
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
