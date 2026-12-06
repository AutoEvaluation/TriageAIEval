#!/usr/bin/env python3
"""Freeze hashes and software versions for the resubmission result package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


HASH_SUFFIXES = {".py", ".md", ".json", ".txt", ".csv", ".joblib"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def python_versions(executable: str) -> dict[str, str]:
    code = """
import importlib.metadata as m, json, platform
names = ['openai','pydantic','pandas','numpy','scipy','scikit-learn','joblib']
versions = {}
for name in names:
    try:
        versions[name] = m.version(name)
    except m.PackageNotFoundError:
        versions[name] = None
print(json.dumps({'python': platform.python_version(), 'packages': versions}))
"""
    raw = command_output([executable, "-c", code])
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"error": raw}


def main(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    paths: list[Path] = []
    for relative in ("config", "prompts", "scripts", "data/analysis", "data/frozen", "data/icpc", "outputs"):
        base = root / relative
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.resolve() != args.output.resolve() and (
                path.suffix in HASH_SUFFIXES or path.name == "Makefile"
            ):
                paths.append(path)
    for top_level in (
        root / "Makefile",
        root / "README.md",
        root / "RUN_STATUS.md",
        root / "PLT_ICPC_EVALUATION_REPORT.md",
        root / "RPLT_ICPC_EVALUATION_REPORT.md",
    ):
        if top_level.exists():
            paths.append(top_level)

    hashes = {
        str(path.relative_to(root)): {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in sorted(set(paths))
    }
    manifest = {
        "manifest_version": "icpc2_resubmission_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "api_configuration": {
            "endpoint": os.environ.get("OPENAI_ENDPOINT") or os.environ.get("OPENAI_BASE_URL"),
            "deployment": os.environ.get("OPENAI_DEPLOYMENT") or os.environ.get("OPENAI_MODEL"),
            "api_key_present_but_not_recorded": bool(os.environ.get("OPENAI_API_KEY")),
        },
        "environments": {
            "api_python": python_versions(args.api_python),
            "ml_python": python_versions(args.ml_python),
        },
        "files": hashes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "files_hashed": len(hashes),
        "api_key_recorded": False,
        "environments": manifest["environments"],
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-python", default="python3")
    parser.add_argument("--ml-python", default="python3")
    parser.add_argument("--output", type=Path, default=root / "outputs/frozen_manifest.json")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
