"""Fortran oracle wrapper for ORCHIDEE `season`.

Wraps the locally built `oracle_season` binary (compiled from
`source/probe_season.F90` + stubs by `source/build.sh`). One subprocess
invocation per atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored
     `distributor_ascii_stdin.encode`;
  3. invoke the oracle binary with the wire on stdin;
  4. parse the marker-delimited stdout into a per-port {name: ndarray} dict,
     reshaping each flat token list back to the source-declared shape with
     Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (the 39 INTENT(inout) +
INTENT(out) ports in the round-002 probe's stdout-emission order).

Season-specific shapes:
  - `tau_longterm`     : scalar (rank-0 array)  — emitted via `wr0`
  - 1-D `(npts,)`      : 10 ports               — emitted via `wr1`
  - 2-D `(npts, nvm)`  : 23 ports               — emitted via `wr2`
  - 2-D `(npts, 2)`    : `gdd_init_date`        — emitted via `wr2` n2=2
  - 2-D `(npts, nslm)` : `tsoil_month`, `soilhum_month`  (nslm=11; unique
                         to season among the atomic operators on main)
  - 4-D                : `turnover_longterm`    — emitted via `wr4`
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor_ascii_stdin import encode
from .jax_op import OUTPUT_PORTS
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_season"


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
    """Reshape a flat token list to `shape` with Fortran column-major order.

    Empty `shape` (`()`) yields a 0-d array (rank-0 scalar) carrying the
    single emitted token — used for `tau_longterm`.
    """
    arr = np.asarray(flat, dtype=np.float64)
    if shape == ():
        return arr.reshape(())
    return arr.reshape(shape, order="F")


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: invoke the Fortran oracle, return {port: ndarray}."""
    if not BINARY.exists():
        raise FileNotFoundError(
            f"Oracle binary not built. Run "
            f"`bash {BINARY.parent.parent}/source/build.sh` first."
        )

    draw = draw_inputs(seed=int(seed), npts=int(npts),
                       mode_index=int(mode_index))
    wire = encode(draw)

    proc = subprocess.run(
        [str(BINARY)],
        input=wire.encode(),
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

    ext = draw.extent
    npts_i = ext.npts
    nvm_i = ext.nvm
    nslm_i = ext.nslm
    nparts_i = ext.nparts
    nelements_i = ext.nelements

    # Per-port emitted shapes (matches `wr*` calls in probe_season.F90).
    shapes: dict[str, tuple[int, ...]] = {
        # scalar
        "tau_longterm": (),
        # 1-D (npts,)
        "t2m_longterm": (npts_i,),
        "t2m_month": (npts_i,),
        "t2m_week": (npts_i,),
        "Tseason": (npts_i,),
        "Tseason_tmp": (npts_i,),
        "Tseason_length": (npts_i,),
        "gdd0_lastyear": (npts_i,),
        "gdd0_thisyear": (npts_i,),
        "precip_lastyear": (npts_i,),
        "precip_thisyear": (npts_i,),
        # 2-D (npts, nvm)
        "moiavail_month": (npts_i, nvm_i),
        "moiavail_week": (npts_i, nvm_i),
        "maxmoiavail_lastyear": (npts_i, nvm_i),
        "maxmoiavail_thisyear": (npts_i, nvm_i),
        "minmoiavail_lastyear": (npts_i, nvm_i),
        "minmoiavail_thisyear": (npts_i, nvm_i),
        "maxgppweek_lastyear": (npts_i, nvm_i),
        "maxgppweek_thisyear": (npts_i, nvm_i),
        "lm_lastyearmax": (npts_i, nvm_i),
        "lm_thisyearmax": (npts_i, nvm_i),
        "maxfpc_lastyear": (npts_i, nvm_i),
        "maxfpc_thisyear": (npts_i, nvm_i),
        "npp_longterm": (npts_i, nvm_i),
        "gpp_week": (npts_i, nvm_i),
        "gdd_m5_dormance": (npts_i, nvm_i),
        "gdd_midwinter": (npts_i, nvm_i),
        "ncd_dormance": (npts_i, nvm_i),
        "ngd_minus5": (npts_i, nvm_i),
        "time_hum_min": (npts_i, nvm_i),
        "hum_min_dormance": (npts_i, nvm_i),
        "gdd_from_growthinit": (npts_i, nvm_i),
        "Tmin_spring_time": (npts_i, nvm_i),
        "onset_date": (npts_i, nvm_i),
        "herbivores": (npts_i, nvm_i),
        # 2-D (npts, 2)
        "gdd_init_date": (npts_i, 2),
        # 2-D (npts, nslm) — season's unique axis (nslm=11)
        "tsoil_month": (npts_i, nslm_i),
        "soilhum_month": (npts_i, nslm_i),
        # 4-D (npts, nvm, nparts, nelements)
        "turnover_longterm": (npts_i, nvm_i, nparts_i, nelements_i),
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
