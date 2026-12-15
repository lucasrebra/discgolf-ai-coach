"""Serialisation helpers for per-throw output directories."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Files that hold automatic predictions or raw data: written once per run, and
# never written by the annotation tool (which only writes manual_annotations.json).
PROTECTED_FILES = frozenset({
    "raw_pose.json", "predicted_events.json", "predicted_phases.json",
})


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, obj: BaseModel | dict[str, Any] | list[Any]) -> None:
    data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def environment_info() -> dict[str, str]:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for pkg in ("mediapipe", "opencv-contrib-python", "numpy", "scipy", "pandas", "pydantic"):
        try:
            info[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pass
    return info
