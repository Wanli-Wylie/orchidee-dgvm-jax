"""Format-aware serialization of step outputs.

The runner walks each Step's declared outputs, looks up the matching value in
the atom's return dict, and calls write() with the OutputSpec's format. The
analysis side uses read() with the same format.

Four formats are supported:

    json    scalars, lists, strings, nested dicts of those      .json
    npz     ndarray, or dict-of-ndarrays                        .npz
    text    one string (stdout dump, log)                       .txt
    bytes   one bytes object (binary blob)                      .bin

Numeric coercion is intentionally permissive on write (numpy scalars become
Python scalars in json), strict on read (npz returns ndarrays as-is).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


_EXTENSIONS = {
    "json": "json",
    "npz": "npz",
    "text": "txt",
    "bytes": "bin",
}


def default_extension(fmt: str) -> str:
    return _EXTENSIONS[fmt]


def write(path: Path, fmt: str, value: Any) -> None:
    """Serialize one value to disk in the given format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        with path.open("w") as f:
            json.dump(value, f, indent=2, default=_json_fallback)
    elif fmt == "npz":
        if isinstance(value, dict):
            np.savez(path, **{k: np.asarray(v) for k, v in value.items()})
        else:
            np.savez(path, value=np.asarray(value))
    elif fmt == "text":
        path.write_text(str(value))
    elif fmt == "bytes":
        path.write_bytes(value if isinstance(value, (bytes, bytearray)) else str(value).encode())
    else:
        raise ValueError(f"unknown format: {fmt!r}")


def read(path: Path, fmt: str) -> Any:
    """Read one previously-landed artifact."""
    if fmt == "json":
        with path.open() as f:
            return json.load(f)
    if fmt == "npz":
        loaded = np.load(path, allow_pickle=False)
        keys = loaded.files
        if keys == ["value"]:
            return loaded["value"]
        return {k: loaded[k] for k in keys}
    if fmt == "text":
        return path.read_text()
    if fmt == "bytes":
        return path.read_bytes()
    raise ValueError(f"unknown format: {fmt!r}")


def _json_fallback(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"unserializable type: {type(obj).__name__}")
