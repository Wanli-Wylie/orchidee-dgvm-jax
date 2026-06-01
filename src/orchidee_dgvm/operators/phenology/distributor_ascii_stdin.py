"""Distributor driver: `ascii_only_stdin`.

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts one
draw's data-protocol object into the byte-level wire the round-002
`phenology` Fortran probe consumes. The sampler is wire-format-agnostic;
the boolean-to-integer-token collapse for `PFTpresent` is the distributor's
transform.

Wire layout (per the round-002 probe oracle.md §5 + probe_phenology.F90:1331-1350)
---------------------------------------------------------------------------------
  line 1 header (list-directed READ):  `npts  last_ts_year_int  dt`
  then 19 payload records, each a list-directed `READ(*,*)`, each a
  COLUMN-MAJOR flatten (Fortran order: first axis fastest), in this fixed
  READ order — the `Inputs.PAYLOAD_PORT_ORDER` sequence.

  Float tokens: 17 significant decimal digits (`{:.17g}`) — IEEE-754 double
  round-trip safety. `PFTpresent` integer 0/1 tokens (the probe reads into
  an INTEGER scratch and casts `(itmp2 /= 0)`).

The two body-inactive INTENT(in) ports `gpp` / `senescence` are OFF-WIRE
(zero/false-initialised probe-side at probe_phenology.F90:1345-1346); they
are not emitted.

Determinism: `encode` is a pure function of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"


def _fortran_flatten(arr: np.ndarray) -> np.ndarray:
    """Column-major (Fortran-order) flatten: first axis fastest.

    The probe reads e.g. `((veget_cov_max(i,j), i=1,npts), j=1,nvm)` —
    i (axis 0) is the inner/fastest index. `numpy.flatten(order='F')`
    produces exactly that linearisation.
    """
    return arr.flatten(order="F")


def encode(draw: Inputs) -> str:
    """Encode one Inputs draw object to the Variant-3 stdin byte stream.

    Returns the complete stdin text (header line + 19 payload records),
    ready to pipe to `oracle_phenology` via subprocess stdin.
    """
    lines: list[str] = []

    # --- header line: npts  last_ts_year_int  dt --------------------------
    npts = draw._extent.npts
    last_ts_year_int = int(draw.last_ts_year_int)
    dt = float(draw.dt.data)
    lines.append(f"{npts:d} {last_ts_year_int:d} {dt:.17g}")

    # --- 19 payload records, fixed READ order, column-major flatten -------
    for name in Inputs.PAYLOAD_PORT_ORDER:
        pv = getattr(draw, name)
        arr = np.asarray(pv.data)
        flat = _fortran_flatten(arr)
        if name == "PFTpresent":
            # LOGICAL port: emit integer 0/1 tokens (probe reads into an
            # INTEGER scratch and casts `(itmp2 /= 0)`).
            toks = " ".join("1" if bool(x) else "0" for x in flat)
        else:
            # REAL(r_std) port: 17-sig-digit decimal tokens.
            toks = " ".join(f"{float(x):.17g}" for x in flat)
        lines.append(toks)

    # trailing newline required at end of payload.
    return "\n".join(lines) + "\n"


def encode_one(draw: Inputs) -> str:
    """Alias for `encode(draw)` — kept for symmetry with siblings that
    expose both `encode` (multi-case) and `encode_one` (single-case). The
    phenology round-002 probe processes exactly one case per invocation,
    so there is no multi-case wire here.
    """
    return encode(draw)
