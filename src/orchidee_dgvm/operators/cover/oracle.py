"""Fortran oracle wrapper for ORCHIDEE `cover`.

Wraps the locally built `oracle_cover` binary (compiled from
`source/probe_cover.F90` + `source/ioipsl_para_stub.F90` by `source/build.sh`).
One subprocess invocation per atom call:

  1. internally derive the same draw the JAX atom uses (via the sibling
     sampler atom's `draw_inputs(seed, npts, mode_index)`);
  2. wire-encode the draw with the vendored `distributor_ascii_stdin.encode`;
  3. invoke the oracle binary with the wire on stdin;
  4. parse the marker-delimited stdout into a per-port {name: ndarray} dict,
     reshaping each flat token list back to the source-declared shape with
     Fortran column-major ordering.

Output port surface matches `jax_op.OUTPUT_PORTS` (the 15 INTENT(inout) ports
in the source-arglist order: lai, litter, carbon, biomass, veget_cov_max,
turnover_daily, bm_to_litter, co2_to_bm, co2_fire, resp_hetero,
resp_hetero_litter, resp_hetero_soil, resp_maint, resp_growth, gpp_daily).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .distributor_ascii_stdin import encode_one
from .jax_op import OUTPUT_PORTS
from .sampler import draw_inputs

BINARY = Path(__file__).parent / "build" / "oracle_cover"


def _parse_stdout(text: str) -> dict[str, list[float]]:
    """Parse the marker-delimited probe stdout into {port: flat float list}."""
    sections: dict[str, list[float]] = {}
    cur: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            cur = s[1:].strip()
            sections.setdefault(cur, [])
        elif cur is not None:
            for tok in s.split():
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
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle nonzero exit {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace')}"
        )

    sections = _parse_stdout(proc.stdout.decode(errors="replace"))

    ext = draw._extent
    npts_i = ext.npts
    nvm_i = ext.nvm
    nparts_i = draw.biomass.data.shape[2]
    nelements_i = draw.biomass.data.shape[3]
    nlitt_i = draw.litter.data.shape[1]
    nlevs_i = draw.litter.data.shape[3]
    ncarb_i = draw.carbon.data.shape[1]

    shapes: dict[str, tuple[int, ...]] = {
        "lai": (npts_i, nvm_i),
        "litter": (npts_i, nlitt_i, nvm_i, nlevs_i, nelements_i),
        "carbon": (npts_i, ncarb_i, nvm_i),
        "biomass": (npts_i, nvm_i, nparts_i, nelements_i),
        "veget_cov_max": (npts_i, nvm_i),
        "turnover_daily": (npts_i, nvm_i, nparts_i, nelements_i),
        "bm_to_litter": (npts_i, nvm_i, nparts_i, nelements_i),
        "co2_to_bm": (npts_i, nvm_i),
        "co2_fire": (npts_i, nvm_i),
        "resp_hetero": (npts_i, nvm_i),
        "resp_hetero_litter": (npts_i, nvm_i),
        "resp_hetero_soil": (npts_i, nvm_i),
        "resp_maint": (npts_i, nvm_i),
        "resp_growth": (npts_i, nvm_i),
        "gpp_daily": (npts_i, nvm_i),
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
