"""Distributor driver: `ascii_only_stdin`.

Vendored from contract-stress-test round-001 exploring-distributions
(`distributor_ascii_stdin.py`). Imports rewritten to the local package's
`sampler` module — the on-disk module name conflict from the main-branch
workspace is replaced with the proper Python package-relative import.

A distributor is a pure function `Inputs -> wire bytes` (`protocol.md §3`). This
module registers the `ascii_only_stdin` driver — Variant 3 of the
probing-fortran wire alphabet (`protocol.md §3.3`), which is the wire the
round-002 `stomate_lcchange` probe consumes (round-002 `oracle.md §4`).

Two-layer split (`protocol.md §2.4`): the sampler emits pure ndarrays; this
distributor lays them out on the wire. The sampler is never ASCII-aware; this
module never draws values.

Wire layout (matches round-002 `oracle.md §4` and the probe's READ order):
  line 1     -- header: `npts dt_days`  (decimal int, {:.17g} float)
  lines 2..  -- 23 payload blocks, IN ports (3) then INOUT ports (20), in the
                fixed WIRE_PORT_ORDER. Each block is one line of
                whitespace-separated tokens; multi-dim arrays are
                Fortran-column-major-flattened (first index varies fastest).
                Real ports -> {:.17g} decimal; logical ports -> T / F tokens.
  trailing newline at end of payload (protocol.md §3.3).

The driver is metadata-lossy for `units` (protocol.md §7.1) — the Variant-3
wire carries only numeric/decimal payload.

Determinism: pure function of the `Inputs` object — no RNG, no clock, no global
state.
"""

from __future__ import annotations

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "ascii_only_stdin"

WIRE_PORT_ORDER = Inputs.WIRE_PORT_ORDER
LOGICAL_PORTS = Inputs.LOGICAL_PORTS


def _fmt_real(v: float) -> str:
    """17-significant-digit decimal — IEEE-754 double round-trip
    (protocol.md §3.3; matches the round-002 probe's {:.17g} convention)."""
    return "{:.17g}".format(float(v))


def _fmt_logical(b) -> str:
    """Native Fortran list-directed logical token (round-002 oracle.md §4.3)."""
    return "T" if bool(b) else "F"


def _col_major_tokens(arr: np.ndarray, logical: bool) -> str:
    """Fortran-column-major flatten of `arr` into a whitespace-joined token
    line. `order='F'` makes the first index vary fastest — the layout a
    Fortran whole-array READ recovers."""
    flat = np.asarray(arr).flatten(order="F")
    if logical:
        return " ".join(_fmt_logical(v) for v in flat)
    return " ".join(_fmt_real(v) for v in flat)


def encode(draw: Inputs) -> str:
    """Encode an `Inputs` (sampler data-protocol object) into the Variant-3
    ASCII-stdin token stream the round-002 probe consumes.

    Pure function of `draw`: no RNG, no clock, no global state.
    """
    lines = []
    # --- header (round-002 oracle.md §4.1) ---
    lines.append("{:d} {}".format(int(draw.npts), _fmt_real(draw.dt_days)))

    # --- 23 payload blocks in the probe's READ order ---
    for port_name in WIRE_PORT_ORDER:
        port = getattr(draw, port_name)
        is_logical = port_name in LOGICAL_PORTS
        lines.append(_col_major_tokens(port.data, is_logical))

    return "\n".join(lines) + "\n"


def encode_bytes(draw: Inputs) -> bytes:
    """UTF-8 bytes of `encode(draw)` — the form handed to `subprocess.run`'s
    stdin for the round-002 probe."""
    return encode(draw).encode("utf-8")
