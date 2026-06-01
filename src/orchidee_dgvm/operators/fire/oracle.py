"""Fortran oracle wrapper for ORCHIDEE `fire`.

Wraps the locally built `oracle_fire` binary (compiled from
`source/probe_fire.F90` + stubs by `source/build.sh`). One subprocess
invocation per atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored `distributor_argv_binary.encode`
     (Variant 2: ASCII header on stdin + binary Float64 STREAM payload in
     a tempfile passed as argv[1]);
  3. invoke the oracle binary with the header on stdin and the tempfile
     path on argv[1];
  4. parse the marker-delimited stdout into a per-port {name: ndarray}
     dict, reshaping each flat token list back to the source-declared shape
     with Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (1 INTENT(out) +
8 INTENT(inout) ports in the round-002 probe's stdout-emission order).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor_argv_binary import encode, write_payload_tempfile
from .jax_op import OUTPUT_PORTS
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_fire"

# Probe abort markers — surface a Fortran ERROR STOP / runtime error as a
# RuntimeError on the Python side rather than letting a corrupt stdout parse.
_ABORT_REGEX = ("ERROR STOP", "Fortran runtime error")


def _parse_stdout(text: str) -> dict[str, list[float]]:
    """Parse the marker-delimited probe stdout into {port: flat float list}.

    The Fortran probe emits sections delimited by `# <port_name>` headers,
    one float-per-token per line for the column-major-flattened ndarray.
    """
    sections: dict[str, list[float]] = {}
    cur: str | None = None
    for line in text.splitlines():
        if line.startswith("# "):
            cur = line[2:].strip()
            sections.setdefault(cur, [])
        elif cur is not None:
            for tok in line.split():
                sections[cur].append(float(tok))
    return sections


def _reshape_port(flat: list[float], shape: tuple[int, ...]) -> np.ndarray:
    """Reshape a flat token list to `shape` with Fortran column-major order."""
    return np.asarray(flat, dtype=np.float64).reshape(shape, order="F")


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: invoke the Fortran oracle, return {port: ndarray}."""
    if not BINARY.exists():
        raise FileNotFoundError(
            f"Oracle binary not built. Run "
            f"`bash {BINARY.parent.parent}/source/build.sh` first."
        )

    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    enc = encode(draw)

    payload_path = write_payload_tempfile(enc["payload"])
    try:
        proc = subprocess.run(
            [str(BINARY), payload_path],
            input=enc["header"],
            capture_output=True,
            check=False,
            timeout=120,
        )
    finally:
        os.unlink(payload_path)

    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle nonzero exit {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')}"
        )

    stderr = proc.stderr.decode(errors="replace")
    for line in stderr.splitlines():
        if any(p in line for p in _ABORT_REGEX):
            raise RuntimeError(f"oracle abort: {line.strip()!r}")

    sections = _parse_stdout(proc.stdout.decode(errors="replace"))

    npts_i = draw._extent.npts
    nvm_i = draw.fireindex.data.shape[1]
    nlitt_i = draw.litterpart.data.shape[2]
    nlevs_i = draw.lignin_struc.data.shape[2]
    nparts_i = draw.biomass.data.shape[2]
    nelements_i = draw.biomass.data.shape[3]
    nbpools_i = draw.MatrixA.data.shape[2]

    shapes: dict[str, tuple[int, ...]] = {
        "co2_fire":     (npts_i, nvm_i),
        "fireindex":    (npts_i, nvm_i),
        "firelitter":   (npts_i, nvm_i),
        "biomass":      (npts_i, nvm_i, nparts_i, nelements_i),
        "ind":          (npts_i, nvm_i),
        "litter":       (npts_i, nlitt_i, nvm_i, nlevs_i, nelements_i),
        "dead_leaves":  (npts_i, nvm_i, nlitt_i),
        "bm_to_litter": (npts_i, nvm_i, nparts_i, nelements_i),
        "MatrixA":      (npts_i, nvm_i, nbpools_i, nbpools_i),
    }

    out: dict[str, Any] = {}
    for port in OUTPUT_PORTS:
        if port not in sections:
            raise RuntimeError(
                f"oracle stdout missing port marker '# {port}'. "
                f"Got sections: {sorted(sections)}"
            )
        out[port] = _reshape_port(sections[port], shapes[port])
    return out
