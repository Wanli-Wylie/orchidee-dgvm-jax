"""Distributor driver: `binary_big_endian_stdin`.

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts one
draw's data-protocol object into the byte-level wire the round-002 `establish`
Fortran probe consumes. The sampler is wire-format-agnostic; the
boolean/integer-to-Float64 collapse is the distributor's transform.

Wire layout (per the round-002 probe oracle.md §4 + smoke_test.py)
------------------------------------------------------------------
A leading `int32 BE` `n_cases` token, then, per case:
  Header (probe READ order):
    npts            int32 BE
    nvm             int32 BE
    NbNeighb        int32 BE
    ok_dgvm         int32 BE  (0/1)
    treat_expansion int32 BE  (0/1)
    ok_herbivores   int32 BE  (0/1)
    dt              float64 BE
  Payload (probe READ order; 24 ports; all Float64 BE; Fortran column-major
  flatten): the `Inputs.PAYLOAD_PORT_ORDER` sequence — INTENT(in) then
  INTENT(inout). Boolean ports collapse to 0.0/1.0; integer `neighbours`
  collapses to its Float64 value (the probe applies `NINT`).

`avail_grass` is off-wire — dropped (body-inactive); the round-002 probe's
formal argument list omits it, so the wire has no slot.

Determinism: `encode_*` are pure functions of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "binary_big_endian_stdin"


def _column_major_f64(arr: np.ndarray) -> bytes:
    """Fortran-column-major-flatten an ndarray and pack as big-endian Float64."""
    flat = np.asfortranarray(arr.astype(np.float64)).ravel(order="F")
    return b"".join(struct.pack(">d", float(v)) for v in flat)


def encode_case(inp: Inputs) -> bytes:
    """Encode one draw as a single wire case (header + payload)."""
    ext = inp._extent
    buf = bytearray()

    # ---- header (probe READ order) ----
    buf += struct.pack(">i", ext.npts)
    buf += struct.pack(">i", inp.PFTpresent.data.shape[1])   # nvm
    buf += struct.pack(">i", ext.NbNeighb)
    buf += struct.pack(">i", int(inp.ok_dgvm))
    buf += struct.pack(">i", int(inp.treat_expansion))
    buf += struct.pack(">i", int(inp.ok_herbivores))
    buf += struct.pack(">d", float(inp.dt.data))

    # ---- payload (24 ports, probe READ order, column-major Float64 BE) ----
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        pv = getattr(inp, port_name)
        data = pv.data
        # boolean/integer -> Float64 collapse is the distributor's transform.
        if data.dtype == np.bool_:
            data = data.astype(np.float64)        # bool -> 0.0 / 1.0
        elif np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.float64)        # int32 -> Float64; probe NINTs
        buf += _column_major_f64(data)

    return bytes(buf)


def encode(draws: Iterable[Inputs]) -> bytes:
    """Encode a sequence of draws into one multi-case wire payload."""
    draw_list = list(draws)
    buf = bytearray()
    buf += struct.pack(">i", len(draw_list))
    for inp in draw_list:
        buf += encode_case(inp)
    return bytes(buf)


def encode_one(inp: Inputs) -> bytes:
    """Encode a single draw as a one-case wire payload (n_cases = 1)."""
    return encode([inp])
