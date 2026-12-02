"""JSON files and paths within a dataset."""

import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(canonical(value) + "\n", encoding="utf-8")


def safe_relative(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("dataset path escapes its root")
    return path


def need(condition, message):
    if not condition:
        raise ValueError(message)
