"""Fortran oracle wrapper for ORCHIDEE `stomate_lcchange` (`lcchange_main`).

Wraps the locally built `oracle_stomate_lcchange` binary (compiled from
`source/probe_stomate_lcchange.F90` + stubs by `source/build.sh`). One
subprocess invocation per atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored
     `distributor_ascii_stdin.encode_bytes`;
  3. invoke the oracle binary with the wire on stdin;
  4. parse the marker-delimited stdout into a per-port {name: ndarray} dict,
     reshaping each flat token list back to the source-declared shape with
     Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (the 26 ports in the
round-002 probe's stdout-emission order: 6 INTENT(out) then 20 INTENT(inout)).
PFTpresent and senescence are LOGICAL on the wire (T/F tokens) and emitted as
bool ndarrays here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor_ascii_stdin import encode_bytes
from .jax_op import LOGICAL_OUTPUT_PORTS, OUTPUT_PORTS
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_stomate_lcchange"


def _parse_stdout(text: str) -> dict[str, list[str]]:
    """Parse the marker-delimited probe stdout into {port: flat token list}.

    The Fortran probe emits sections delimited by `# <port_name>` headers,
    one token-per-cell per line for the column-major-flattened ndarray. Tokens
    are kept as raw strings here so caller code can apply the right type
    (float vs T/F) for each port.
    """
    sections: dict[str, list[str]] = {}
    cur: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            cur = s[2:].strip()
            sections.setdefault(cur, [])
        elif s and cur is not None:
            sections[cur].extend(s.split())
    return sections


def _reshape_port(flat: list[str], shape: tuple[int, ...], logical: bool) -> np.ndarray:
    """Reshape a flat token list to `shape` with Fortran column-major order."""
    if logical:
        arr = np.array([t == "T" for t in flat], dtype=bool)
    else:
        arr = np.array([float(t) for t in flat], dtype=np.float64)
    return arr.reshape(shape, order="F")


def _output_shapes(draw) -> dict[str, tuple[int, ...]]:
    """Per-port output shape, resolved from the draw's spatial extent."""
    ext = draw._extent
    npts = ext.npts
    nvm = ext.nvm
    nparts = ext.nparts
    nelem = ext.nelements
    nleaf = ext.nleafages
    nlitt = ext.nlitt
    nlevs = ext.nlevs
    ncarb = ext.ncarb
    return {
        "convflux": (npts,),
        "cflux_prod10": (npts,),
        "cflux_prod100": (npts,),
        "convfluxpft": (npts, nvm),
        "fDeforestToProduct": (npts, nvm),
        "fLulccResidue": (npts, nvm),
        "biomass": (npts, nvm, nparts, nelem),
        "ind": (npts, nvm),
        "age": (npts, nvm),
        "PFTpresent": (npts, nvm),
        "senescence": (npts, nvm),
        "when_growthinit": (npts, nvm),
        "everywhere": (npts, nvm),
        "co2_to_bm": (npts, nvm),
        "bm_to_litter": (npts, nvm, nparts, nelem),
        "turnover_daily": (npts, nvm, nparts, nelem),
        "cn_ind": (npts, nvm),
        "flux10": (npts, 10),
        "flux100": (npts, 100),
        "prod10": (npts, 11),
        "prod100": (npts, 101),
        "leaf_frac": (npts, nvm, nleaf),
        "npp_longterm": (npts, nvm),
        "lm_lastyearmax": (npts, nvm),
        "litter": (npts, nlitt, nvm, nlevs, nelem),
        "carbon": (npts, ncarb, nvm),
    }


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: invoke the Fortran oracle, return {port: ndarray}.

    `mode_index` has no semantic effect on `lcchange_main` (the operator has
    no discrete mode flag); it is threaded through to the sampler for symmetry
    with the other seven `orchidee.*` atoms.
    """
    if not BINARY.exists():
        raise FileNotFoundError(
            f"Oracle binary not built. Run "
            f"`bash {BINARY.parent.parent}/source/build.sh` first."
        )

    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    wire = encode_bytes(draw)

    proc = subprocess.run(
        [str(BINARY)],
        input=wire,
        capture_output=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle nonzero exit {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')}"
        )

    sections = _parse_stdout(proc.stdout.decode(errors="replace"))
    shapes = _output_shapes(draw)

    out: dict[str, Any] = {}
    for port in OUTPUT_PORTS:
        if port not in sections:
            raise RuntimeError(
                f"oracle stdout missing port marker '# {port}'. "
                f"Got sections: {sorted(sections)}"
            )
        is_logical = port in LOGICAL_OUTPUT_PORTS
        out[port] = _reshape_port(sections[port], shapes[port], is_logical)
    return out
