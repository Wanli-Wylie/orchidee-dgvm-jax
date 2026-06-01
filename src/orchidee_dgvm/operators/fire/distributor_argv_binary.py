"""Distributor driver: `argv_binary_ascii_header` for ORCHIDEE `fire`.

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays; this separate distributor layer adapts one
draw's data-protocol object into the byte-level wire the round-002 `fire`
Fortran probe consumes (Variant 2: ASCII header on stdin + binary Float64
STREAM payload on argv[1]).

Wire layout (per the round-002 probe probe_fire.F90:899-953):

  * ASCII header on stdin (list-directed READs):
        n_cases
        per case:
          probe_id              CHARACTER(LEN=32)
          npts disable_fire spinup_analytic ok_dgvm lpj_gap_const_mort
          dt                    REAL(r_std)

  * Binary Float64 STREAM payload on argv[1] (a tempfile path). 12 active
    payload ports in declared READ order, each Fortran-column-major-flattened,
    host byte order (no CONVERT= on the probe side — little-endian on the
    macOS-arm64 / Linux-x86_64 build hosts).

`veget_cov_max` is off-wire — dropped (body-inactive); the round-002 probe's
formal argument list omits it, so the wire has no slot.

Determinism: `encode_*` are pure functions of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw. The tempfile PATH varies across invocations but the
tempfile CONTENTS are byte-identical.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .sampler import Inputs

DRIVER_NAME = "argv_binary_ascii_header"

PORT_ORDER = Inputs.PAYLOAD_PORT_ORDER


def _column_major_bytes(arr: np.ndarray) -> bytes:
    """Flatten an ndarray Fortran-column-major and pack as little-endian Float64.

    numpy `tobytes(order='F')` gives the column-major byte layout directly;
    casting to float64 first guarantees the 8-byte element width the probe's
    `REAL(r_std)` STREAM READ expects.
    """
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a.tobytes(order="F")


def encode_payload(draw: "Inputs") -> bytes:
    """Encode the 12-port binary payload for one draw, in declared READ order,
    each port Fortran-column-major Float64. Returns the byte string.

    All 12 ports are REAL(r_std) -> Float64 on the wire; no boolean/integer
    collapse is needed (the mode flags and npts/dt travel on the ASCII header,
    not the binary payload).
    """
    blocks = []
    for port in PORT_ORDER:
        value = getattr(draw, port).data
        if not isinstance(value, np.ndarray):
            raise TypeError(f"port {port}: expected ndarray, got "
                            f"{type(value).__name__}")
        blocks.append(_column_major_bytes(value))
    return b"".join(blocks)


def encode_header(draw: "Inputs", n_cases: int = 1) -> str:
    """Encode the ASCII header for one draw (one case).

    Layout per probe_fire.F90:899-904:
        n_cases
        probe_id
        npts disable_fire spinup_analytic ok_dgvm lpj_gap_const_mort
        dt
    """
    npts = draw._extent.npts
    return (
        f"{n_cases}\n"
        f"{draw.probe_id}\n"
        f"{npts} {draw.disable_fire_i} {draw.spinup_analytic_i} "
        f"{draw.ok_dgvm_i} {draw.lpj_gap_const_mort_i}\n"
        f"{float(draw.dt.data)}\n"
    )


def encode(draw: "Inputs") -> dict:
    """Encode one draw into the wire form the round-002 probe consumes.

    Returns a dict with:
      * `header`  -- the ASCII header bytes (piped to the probe's stdin);
      * `payload` -- the binary payload bytes (written to argv[1] tempfile).
    """
    return {
        "header": encode_header(draw).encode(),
        "payload": encode_payload(draw),
    }


def write_payload_tempfile(payload: bytes) -> str:
    """Write a binary payload to a fresh tempfile, return its path.

    The tempfile path varies per invocation; only the contents are
    deterministic. The caller is responsible for unlinking the file after the
    probe consumes it.
    """
    fd, path = tempfile.mkstemp(suffix=".bin", prefix="fire_payload_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
    except Exception:
        os.unlink(path)
        raise
    return path
