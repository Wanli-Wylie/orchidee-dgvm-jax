"""Distributor driver: `ascii_only_stdin` for the cover atomic probe.

Mirrors `atoms/orchidee/prescribe/distributor_ascii_stdin.py`. The sampler
emits pure ndarrays; this distributor layer adapts one draw into the
ASCII-stdin wire the Fortran probe (probe_cover.F90) consumes.

Wire layout (per probe_cover.F90 PROGRAM driver)
------------------------------------------------
A header line, then per-PFT closure tables, then the payload INTENT ports.

  header  : npts nvm ok_dgvm_i
  closure : natural(1..nvm)                int 0/1
  payload : (each port whole-array, Fortran column-major), in this order:
            cn_ind, ind, veget_cov_max_old,
            lai,
            litter, carbon, biomass,
            veget_cov_max,
            turnover_daily, bm_to_litter,
            co2_to_bm, co2_fire,
            resp_hetero, resp_hetero_litter, resp_hetero_soil,
            resp_maint, resp_growth, gpp_daily.

Float tokens are emitted as ``"{:.17g}"`` (full IEEE-754 double round-trip).
The driver is a pure function of the draw object: no RNG, no clock, no global
state.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"

# port_order — the positional on-wire payload sequence. Must match
# probe_cover.F90's READ order exactly.
PORT_ORDER = Inputs.PAYLOAD_PORT_ORDER


def _fmt(x: float) -> str:
    """Float64 -> 17-significant-digit decimal token (IEEE-754 round-trip)."""
    return "{:.17g}".format(float(x))


def _col_major(a: np.ndarray) -> np.ndarray:
    """Fortran column-major (order='F') flatten of an ndarray."""
    return a.flatten(order="F")


def encode(draw: Inputs) -> bytes:
    """Encode one sampler draw into the Variant-3 ASCII-stdin byte stream.

    Pure function of `draw`. Returns ASCII bytes ready to pipe to
    `oracle_cover` stdin.
    """
    c = draw.closure
    extent = draw._extent
    npts = extent.npts
    nvm = extent.nvm

    lines: list[str] = []

    # --- header: npts nvm ok_dgvm_i ----------------------------------------
    lines.append(" ".join([
        str(npts),
        str(nvm),
        "1" if c["ok_dgvm"] else "0",
    ]))

    # --- closure: natural(1..nvm) ------------------------------------------
    natural = np.asarray(c["pft_natural"], dtype=np.bool_)
    lines.append(" ".join("1" if v else "0" for v in natural))

    # --- payload: source-INTENT ports, column-major ------------------------
    for name in PORT_ORDER:
        port = getattr(draw, name)
        data = port.data
        if data.dtype == np.bool_:
            flat = _col_major(data.astype(np.int64))
            lines.append(" ".join(str(int(v)) for v in flat))
        else:
            flat = _col_major(data.astype(np.float64))
            lines.append(" ".join(_fmt(v) for v in flat))

    return ("\n".join(lines) + "\n").encode("ascii")


def encode_one(inp: Inputs) -> bytes:
    """Encode a single draw — wire-encode alias matching sibling-atom pattern."""
    return encode(inp)
