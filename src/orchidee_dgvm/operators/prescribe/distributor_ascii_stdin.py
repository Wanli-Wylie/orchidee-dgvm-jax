"""Distributor driver: `ascii_only_stdin`.

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts one
draw's data-protocol object into the ASCII-stdin wire the round-002 `prescribe`
Fortran probe consumes. The sampler is wire-format-agnostic; the
boolean/integer-to-decimal-token collapse is the distributor's transform.

Wire layout (per the round-002 probe oracle.md §4 / probe_prescribe.F90:550-565)
-------------------------------------------------------------------------------
A header line, then per-PFT closure tables, then the payload INTENT ports.

  header  : npts nvm dt ok_dgvm_i lpj_gap_i restart_none_i
  closure : natural(1..nvm)                int 0/1
            is_tree(1..nvm)                int 0/1
            pheno_code(1..nvm)             int (0='none', 1='humgdd')
            maxdia(1..nvm)                 r_std
            bm_sapl(1..nvm, 1..nparts, 1..nelements)  r_std, column-major
  payload : veget_cov_max(npts,nvm)        r_std, column-major
            PFTpresent(npts,nvm)           int 0/1, column-major
            everywhere(npts,nvm)           r_std, column-major
            when_growthinit(npts,nvm)      r_std, column-major
            biomass(npts,nvm,nparts,nelements)  r_std, column-major
            leaf_frac(npts,nvm,nleafages)  r_std, column-major
            ind(npts,nvm)                  r_std, column-major
            cn_ind(npts,nvm)               r_std, column-major
            co2_to_bm(npts,nvm)            r_std, column-major

Float tokens are emitted as ``"{:.17g}"`` (full IEEE-754 double round-trip).
The driver is a pure function of the draw object: no RNG, no clock, no global
state.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"

# port_order — the positional on-wire payload sequence. Must match
# oracle_prescribe's READ order (round-002 probe_prescribe.F90 payload reads).
PORT_ORDER = (
    "veget_cov_max", "PFTpresent", "everywhere", "when_growthinit",
    "biomass", "leaf_frac", "ind", "cn_ind", "co2_to_bm",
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
    `oracle_prescribe` stdin.
    """
    c = draw.closure
    extent = draw._extent
    npts = extent.npts
    nvm = extent.nvm

    lines: list[str] = []

    # --- header: npts nvm dt ok_dgvm_i lpj_gap_i restart_none_i ------------
    lines.append(" ".join([
        str(npts),
        str(nvm),
        _fmt(float(draw.dt.data)),
        "1" if c["ok_dgvm"] else "0",
        "1" if c["lpj_gap_const_mort"] else "0",
        "1" if c["restart_none"] else "0",
    ]))

    # --- closure: per-PFT tables, indexed 1..nvm --------------------------
    natural = np.asarray(c["pft_natural"], dtype=np.bool_)
    is_tree = np.asarray(c["pft_is_tree"], dtype=np.bool_)
    pheno = np.asarray(c["pft_pheno_code"], dtype=np.int32)
    maxdia = np.asarray(c["pft_maxdia"], dtype=np.float64)
    bm_sapl = np.asarray(c["pft_bm_sapl"], dtype=np.float64)

    lines.append(" ".join("1" if v else "0" for v in natural))
    lines.append(" ".join("1" if v else "0" for v in is_tree))
    lines.append(" ".join(str(int(v)) for v in pheno))
    lines.append(" ".join(_fmt(v) for v in maxdia))
    # bm_sapl(nvm, nparts, nelements) column-major
    lines.append(" ".join(_fmt(v) for v in _col_major(bm_sapl)))

    # --- payload: source-INTENT ports, column-major -----------------------
    for name in PORT_ORDER:
        port = getattr(draw, name)
        data = port.data
        if data.dtype == np.bool_:
            # LOGICAL ports: int 0/1 native list-directed tokens
            flat = _col_major(data.astype(np.int64))
            lines.append(" ".join(str(int(v)) for v in flat))
        else:
            flat = _col_major(data.astype(np.float64))
            lines.append(" ".join(_fmt(v) for v in flat))

    return ("\n".join(lines) + "\n").encode("ascii")


def encode_one(inp: Inputs) -> bytes:
    """Encode a single draw — wire-encode alias matching the establish pattern."""
    return encode(inp)
