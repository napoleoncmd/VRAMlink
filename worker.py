"""Shared direct-link checks for the launcher and dashboard."""
from ipaddress import IPv4Address
import json
from pathlib import Path
import re
import subprocess
import sys


def settings():
    path = Path(__file__).with_name("worker.json")
    if not path.exists():
        raise ValueError("Copy worker.example.json to worker.json and edit both fields")
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in worker.json")
    target = data.get("worker")
    interface = data.get("interface")
    if not isinstance(target, str) or not re.fullmatch(r"[a-zA-Z_][\w.-]*@[0-9.]+", target):
        raise ValueError("Expected user@IPv4 in worker.json")
    IPv4Address(target.split("@")[1])
    if not isinstance(interface, str) or not re.fullmatch(r"[\w.-]+", interface):
        raise ValueError("Invalid interface in worker.json")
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


if __name__ == "__main__":
    try:
        print(checked_target())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
