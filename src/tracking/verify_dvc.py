"""Verify DVC tracking of data/raw and extract data_version + git_commit tags."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT


def get_git_commit(project_root: Path = PROJECT_ROOT) -> str:
    """Return short Git HEAD commit hash or 'uncommitted' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def get_dvc_data_version(dvc_file: Path | None = None) -> dict[str, Any]:
    """Parse data/raw.dvc and return MD5 hash and metadata."""
    path = dvc_file or (PROJECT_ROOT / "data" / "raw.dvc")
    if not path.exists():
        raise FileNotFoundError(f"DVC metadata file not found: {path}")
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    outs = meta.get("outs", [])
    if not outs:
        raise ValueError(f"No outputs found in {path}")
    out0 = outs[0]
    return {
        "dvc_file": str(path),
        "data_version_md5": out0.get("md5"),
        "size_bytes": out0.get("size"),
        "nfiles": out0.get("nfiles"),
        "path": out0.get("path"),
    }


def check_dvc_status(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Run `dvc status` and collect full reproducibility metadata."""
    dvc_info = get_dvc_data_version(project_root / "data" / "raw.dvc")
    git_commit = get_git_commit(project_root)

    dvc_exe = project_root / ".venv" / "Scripts" / "dvc.exe"
    cmd = [str(dvc_exe) if dvc_exe.exists() else "dvc", "status"]
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    status_text = (proc.stdout + "\n" + proc.stderr).strip()
    return {
        "git_commit": git_commit,
        **dvc_info,
        "dvc_status_exit_code": proc.returncode,
        "dvc_status_output": status_text,
        "is_clean": proc.returncode == 0 and "up to date" in status_text.lower(),
    }


if __name__ == "__main__":
    info = check_dvc_status()
    print(json.dumps(info, indent=2, ensure_ascii=False))
