"""Fortran oracle wrapper for ORCHIDEE `kill`.

Wraps the locally built `oracle_kill` binary (compiled from
`source/probe_kill.F90` by `source/build.sh`; the kill probe ships zero stubs
— the body has no severable external call). One subprocess invocation per
atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored
     `distributor.encode_one`;
  3. invoke the oracle binary with the wire on stdin;
  4. parse the marker-delimited stdout into a per-port {name: ndarray} dict,
     reshaping each flat token list back to the source-declared shape with
     Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (same 14 INTENT(inout) ports
in the round-002 probe's stdout-emission order). The probe also emits a
trailing `# conservation_residual` scalar section per case; this oracle reads
and discards it (the framework comparison is per-port and that scalar is not
declared on the OutputSpec surface).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor import encode_one
from .jax_op import OUTPUT_PORTS, _LOGICAL_PORTS, _PORT_RANK
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_kill"


def _parse_stdout(text: str) -> dict[str, list[float]]:
    """Parse the marker-delimited probe stdout into {port: flat float list}.

    The Fortran probe emits sections delimited by `# <port_name>` headers,
    one float-per-token per line for the column-major-flattened ndarray.
    Trailing `# conservation_residual` scalar is captured but discarded by the
    caller (it is not in OUTPUT_PORTS).
    """
    sections: dict[str, list[float]] = {}
    cur: str | None = None
    for line in text.splitlines():
        if line.startswith("#"):
            cur = line[1:].strip()
            sections.setdefault(cur, [])
        elif cur is not None:
            for tok in line.split():
                sections[cur].append(float(tok))
    return sections


def _reshape_port(
    name: str, flat: list[float], shape: tuple[int, ...]
) -> np.ndarray:
    """Reshape a flat token list to `shape` with Fortran column-major order.

    Logical ports (`senescence`, `PFTpresent`) are emitted by the probe as
    integer 0/1 tokens; convert to bool ndarrays to align dtype with the JAX
    op's surface (which returns bool for those ports).
    """
    if name in _LOGICAL_PORTS:
        arr = np.asarray(flat, dtype=np.float64).reshape(shape, order="F")
        return arr != 0.0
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
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle nonzero exit {proc.returncode}: "
            f"{proc.stderr}"
        )

    sections = _parse_stdout(proc.stdout)

    ext = draw._extent
    npts_i = ext.npts
    nvm_i = ext.nvm
    nleafages_i = ext.nleafages
    nparts_i = ext.nparts
    nelements_i = ext.nelements

    def _shape_for(port: str) -> tuple[int, ...]:
        rank = _PORT_RANK[port]
        if rank == 2:
            return (npts_i, nvm_i)
        if rank == 3:
            return (npts_i, nvm_i, nleafages_i)
        return (npts_i, nvm_i, nparts_i, nelements_i)

    out: dict[str, Any] = {}
    for port in OUTPUT_PORTS:
        if port not in sections:
            raise RuntimeError(
                f"oracle stdout missing port marker '# {port}'. "
                f"Got sections: {sorted(sections)}"
            )
        out[port] = _reshape_port(port, sections[port], _shape_for(port))
    return out
