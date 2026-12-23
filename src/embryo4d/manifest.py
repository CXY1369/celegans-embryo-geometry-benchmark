"""Run manifest writer and SHA256 utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: str | Path) -> dict[str, str]:
    """Parse a standard `sha256sum` file into {filename: hex_digest}."""
    result: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=1)
            if len(parts) != 2:
                continue
            digest, name = parts
            result[name.lstrip("*").strip()] = digest.lower()
    return result


def get_git_info(repo_root: Path) -> dict[str, Any]:
    """Return current git commit hash, branch name, and dirty status."""
    info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True
        ).strip()
        info["dirty"] = bool(status)
    except Exception:
        pass
    return info


def _path_label(path: Path, repo_root: Path | None = None) -> str:
    """Return a stable, non-machine-local label for a hashed path."""
    if repo_root is not None:
        try:
            return str(path.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            pass
    return f"external/{path.parent.name}/{path.name}"


def hash_paths(paths: Iterable[str | Path], repo_root: Path | None = None) -> dict[str, str]:
    """Hash paths, using repository-relative labels and stable external aliases."""
    out: dict[str, str] = {}
    for p in sorted({Path(x) for x in paths}, key=lambda x: str(x)):
        if p.is_file():
            out[_path_label(p, repo_root)] = sha256_file(p)
    return out


def create_run_dir(runs_dir: Path, script_name: str, timestamp: str | None = None) -> Path:
    """Create and return `runs/<script_name>/<YYYYMMDD_HHMMSS>`."""
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_dir / script_name / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_manifest(
    run_dir: Path,
    script_name: str,
    repo_root: Path,
    params: dict[str, Any],
    input_hashes: dict[str, str],
    output_hashes: dict[str, str],
    extra: dict[str, Any] | None = None,
    git_info: dict[str, Any] | None = None,
) -> Path:
    """Write `manifest.json` inside `run_dir`."""
    payload: dict[str, Any] = {
        "script": script_name,
        "timestamp": run_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git": git_info if git_info is not None else get_git_info(repo_root),
        "params": params,
        "inputs": input_hashes,
        "outputs": output_hashes,
    }
    if extra:
        payload["extra"] = extra

    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    return manifest_path
