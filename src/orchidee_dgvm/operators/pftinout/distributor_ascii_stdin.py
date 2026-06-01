"""Distributor driver: `ascii_only_stdin` (Variant 3).

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts one
draw's data-protocol object into the whitespace-separated decimal token stream
the round-002 `pftinout` Fortran probe consumes (Variant 3, ascii_only_stdin).
The sampler is wire-format-agnostic; the boolean -> integer 0/1 token collapse
is the distributor's transform.

Wire layout (per the round-002 probe oracle.md §6)
--------------------------------------------------
Header line (one whitespace-separated record):
    npts  treat_expansion_i  firstcall_i  dt

Payload: one whitespace-separated record per port in `_PAYLOAD_ORDER`,
Fortran column-major flatten. Real ports formatted as `{:.17g}` (full
IEEE-754 double round-trip); integer / LOGICAL ports as bare decimal
integers (LOGICAL emitted as 0/1 — the probe reads INTEGER scratch arrays
then casts `/= 0`). Trailing newline required.

Determinism: `encode` is a pure function of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"

# Payload port order — the round-002 probe PROGRAM `READ(*,*)` sequence.
# Positional binding (protocol.md §4.2).
_PAYLOAD_ORDER = (
    "adapted", "regenerate", "cn_ind", "neighbours", "veget_cov_max",
    "biomass", "ind", "age", "leaf_frac", "npp_longterm",
    "lm_lastyearmax", "senescence", "PFTpresent", "everywhere",
    "when_growthinit", "need_adjacent", "RIP_time", "co2_to_bm",
)

# LOGICAL ports — transmitted as integer 0/1 tokens (oracle.md §6).
_LOGICAL_PORTS = ("senescence", "PFTpresent", "need_adjacent")


def _col_major_tokens(arr: np.ndarray) -> list:
    """Flatten an ndarray into Fortran column-major token order.

    Fortran column-major == numpy order='F' ravel: first index varies
    fastest. Real values -> `{:.17g}` (full IEEE-754 double round-trip);
    integer / boolean values -> bare decimal integer.
    """
    flat = np.asarray(arr).ravel(order="F")
    if np.issubdtype(flat.dtype, np.floating):
        return ["{:.17g}".format(float(x)) for x in flat]
    if flat.dtype == np.bool_:
        return ["1" if bool(x) else "0" for x in flat]
    # integer
    return [str(int(x)) for x in flat]


def encode(inp: Inputs) -> bytes:
    """Encode one `sampler.Inputs` draw into Variant-3 stdin bytes.

    Header line (oracle.md §6 READ sequence):
        npts  treat_expansion_i  firstcall_i  dt
    Payload: one line per port in `_PAYLOAD_ORDER`, Fortran column-major
    tokens. Trailing newline required.

    Returns ASCII bytes ready for `subprocess.run(..., input=...)`.
    """
    lines = []

    # --- header ---
    npts = int(inp._extent.npts)
    treat_expansion_i = int(inp.treat_expansion)
    firstcall_i = int(inp.firstcall)
    dt = float(inp.dt.data)
    lines.append("{} {} {} {:.17g}".format(
        npts, treat_expansion_i, firstcall_i, dt))

    # --- payload ---
    for name in _PAYLOAD_ORDER:
        port = getattr(inp, name)
        arr = port.data
        # LOGICAL ports: emit as integer 0/1 (oracle.md §6 — read into
        # INTEGER scratch arrays on the probe side, then cast /= 0).
        if name in _LOGICAL_PORTS:
            arr = arr.astype(np.int32)
        toks = _col_major_tokens(arr)
        lines.append(" ".join(toks))

    return ("\n".join(lines) + "\n").encode("ascii")


# --- per-driver protocol record -----------------------------------------------
DRIVER_RECORD = {
    "driver_name": "ascii_only_stdin",
    "wire_variant": "Variant 3 (protocol.md §3.3)",
    "port_order": list(_PAYLOAD_ORDER),
    "axis_flatten_order": "fortran_column_major",
    "dtype_map": "native — real ports {:.17g} decimal; integer/logical bare "
                 "decimal; LOGICAL transmitted as 0/1 integer tokens",
    "header_fields": [
        "npts (integer)",
        "treat_expansion_i (integer; 0->.FALSE., nonzero->.TRUE.)",
        "firstcall_i (integer; nonzero -> CALL pftinout_clear())",
        "dt (real; {:.17g})",
    ],
}
