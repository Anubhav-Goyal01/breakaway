"""Supported models by config.json's model_type: a package with Config, build and optionally check_layout."""

import importlib
import json
from pathlib import Path

REGISTRY = {
    "qwen4_moe": "breakaway.models.qwen4",
}


def model_type(path: Path) -> str:
    raw = json.loads((Path(path) / "config.json").read_text())
    return raw.get("model_type") or raw.get("text_config", {}).get("model_type", "")


def package_for(path: Path):
    kind = model_type(path)
    if kind not in REGISTRY:
        known = ", ".join(sorted(REGISTRY))
        raise ValueError(f"unsupported model_type {kind!r} in {path}/config.json (supported: {known})")
    return importlib.import_module(REGISTRY[kind])
