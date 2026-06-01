"""Fortran oracle wrapper for ORCHIDEE `establish`.

Wraps the locally built `oracle_establish` binary (compiled from
`source/probe_establish.F90` + stubs by `source/build.sh`). One subprocess
invocation per atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored
     `distributor_binary_be.encode_one`;
  3. invoke the oracle binary with the wire on stdin;
  4. parse the marker-delimited stdout into a per-port {name: ndarray} dict,
     reshaping each flat token list back to the source-declared shape with
     Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (same 9 INTENT(inout) ports
in the round-002 probe's stdout-emission order).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor_binary_be import encode_one
from .jax_op import OUTPUT_PORTS
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_establish"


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
    wire = encode_one(draw)

    proc = subprocess.run(
        [str(BINARY)],
        input=wire,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle nonzero exit {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')}"
        )

    sections = _parse_stdout(proc.stdout.decode(errors="replace"))

    npts_i = draw.PFTpresent.data.shape[0]
    nvm_i = draw.PFTpresent.data.shape[1]
    nleafages_i = draw.leaf_age.data.shape[2]
    nparts_i = draw.biomass.data.shape[2]
    nelements_i = draw.biomass.data.shape[3]

    shapes: dict[str, tuple[int, ...]] = {
        "ind": (npts_i, nvm_i),
        "everywhere": (npts_i, nvm_i),
        "co2_to_bm": (npts_i, nvm_i),
        "woodmass_ind": (npts_i, nvm_i),
        "age": (npts_i, nvm_i),
        "leaf_age": (npts_i, nvm_i, nleafages_i),
        "leaf_frac": (npts_i, nvm_i, nleafages_i),
        "biomass": (npts_i, nvm_i, nparts_i, nelements_i),
        "bm_to_litter": (npts_i, nvm_i, nparts_i, nelements_i),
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
