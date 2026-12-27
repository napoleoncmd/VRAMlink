"""Shared project-root discovery for source installs and console scripts."""

from pathlib import Path


def project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()
