"""Distributor driver: `ascii_only_stdin` for `light`.

Authored fresh for the standalone `light` atomic-equivalence harness;
mirrors the layout of the sibling `prescribe` distributor. Imports the
local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts
one draw's data-protocol object into the ASCII-stdin wire the
`probe_light` Fortran probe consumes. The sampler is wire-format-
agnostic; the boolean-to-integer-token collapse is the distributor's
transform.

Wire layout (per `source/probe_light.F90` PROGRAM driver)
---------------------------------------------------------
A header line, then the closure section (per-PFT tables), then the
payload INTENT ports.

  header  : npts nvm dt ok_dgvm_i
  closure : natural(1..nvm)         int 0/1
            is_tree(1..nvm)         int 0/1
            sla(1..nvm)             r_std
            ext_coeff(1..nvm)       r_std
  payload : veget_cov_max(npts,nvm)        r_std, column-major
            fpc_max(npts,nvm)              r_std, column-major
            PFTpresent(npts,nvm)           int 0/1, column-major
            cn_ind(npts,nvm)               r_std, column-major
            lai(npts,nvm)                  r_std, column-major
            maxfpc_lastyear(npts,nvm)      r_std, column-major
            lm_lastyearmax(npts,nvm)       r_std, column-major
            ind(npts,nvm)                  r_std, column-major
            biomass(npts,nvm,nparts,nelements)   r_std, column-major
            veget_lastlight(npts,nvm)      r_std, column-major
            bm_to_litter(npts,nvm,nparts,nelements)  r_std, column-major
            mortality(npts,nvm)            r_std, column-major

Float tokens are emitted as ``"{:.17g}"`` (full IEEE-754 double round-trip).
The driver is a pure function of the draw object: no RNG, no clock, no
global state.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"

# port_order — the positional on-wire payload sequence. Must match
# probe_light's READ order in source/probe_light.F90.
PORT_ORDER = (
    "veget_cov_max", "fpc_max", "PFTpresent",
    "cn_ind", "lai", "maxfpc_lastyear", "lm_lastyearmax",
    "ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality",
)


def _fmt(x: float) -> str:
    """Float64 -> 17-significant-digit decimal token (IEEE-754 round-trip)."""
    return "{:.17g}".format(float(x))


def _col_major(a: np.ndarray) -> np.ndarray:
    """Fortran column-major (order='F') flatten of an ndarray."""
    return a.flatten(order="F")


def encode(draw: Inputs) -> bytes:
    """Encode one sampler draw into the Variant-3 ASCII-stdin byte stream.

    Pure function of `draw`. Returns ASCII bytes ready to pipe to
    `oracle_light` stdin.
    """
    c = draw.closure
    extent = draw._extent
    npts = extent.npts
    nvm = extent.nvm

    lines: list[str] = []

    # --- header: npts nvm dt ok_dgvm_i -----------------------------------
    lines.append(" ".join([
        str(npts),
        str(nvm),
        _fmt(float(draw.dt.data)),
        "1" if c["ok_dgvm"] else "0",
    ]))

    # --- closure: per-PFT tables, indexed 1..nvm --------------------------
    natural = np.asarray(c["pft_natural"], dtype=np.bool_)
    is_tree = np.asarray(c["pft_is_tree"], dtype=np.bool_)
    sla = np.asarray(c["pft_sla"], dtype=np.float64)
    ext_coeff = np.asarray(c["pft_ext_coeff"], dtype=np.float64)

    lines.append(" ".join("1" if v else "0" for v in natural))
    lines.append(" ".join("1" if v else "0" for v in is_tree))
    lines.append(" ".join(_fmt(v) for v in sla))
    lines.append(" ".join(_fmt(v) for v in ext_coeff))

    # --- payload: source-INTENT ports, column-major -----------------------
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
    """Encode a single draw — wire-encode alias matching the prescribe pattern."""
    return encode(inp)
