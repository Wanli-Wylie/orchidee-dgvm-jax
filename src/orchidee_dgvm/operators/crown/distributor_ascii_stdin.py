"""Distributor driver: `ascii_only_stdin`.

Adapts one sampler draw into the ASCII text wire the crown Fortran probe
consumes (probe_crown.F90 PROGRAM probe_crown_driver READ ORDER).

Wire layout
-----------
  - first line: ``n_cases``
  - per case, header line: ``npts`` (single integer; crown has no per-case
    mode flags — `ok_dgvm` and `lpj_gap_const_mort` are PARAMETERs in the
    closure).
  - per case, payload: 6 ports in the positional read order, one value per
    line, Fortran column-major flatten (first index fastest). REAL tokens
    are formatted ``"{:.17g}"`` (IEEE-754 double round-trip); the
    `PFTpresent` LOGICAL port is emitted as integer ``0``/``1`` tokens.

      1  PFTpresent     (npts,nvm)                  int 0/1 -> LOGICAL
      2  ind            (npts,nvm)                  REAL
      3  biomass        (npts,nvm,nparts,nelements) REAL
      4  woodmass_ind   (npts,nvm)                  REAL
      5  veget_cov_max  (npts,nvm)                  REAL
      6  height         (npts,nvm)                  REAL

Determinism: ``encode_*`` are pure functions of the draw object — no RNG,
no clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .sampler import Inputs


DRIVER_NAME = "ascii_only_stdin"


# Positional payload order — must match probe_crown.F90 READ ORDER.
_PAYLOAD_ORDER: tuple[str, ...] = (
    "PFTpresent",
    "ind",
    "biomass",
    "woodmass_ind",
    "veget_cov_max",
    "height",
)

_LOGICAL_PAYLOAD = frozenset({"PFTpresent"})


def _fmt_real(x: float) -> str:
    """Format a float as a full IEEE-754 double round-trip token."""
    return "{:.17g}".format(float(x))


def _flatten_fortran(arr: np.ndarray) -> np.ndarray:
    """Fortran column-major flatten — first index fastest."""
    return np.asarray(arr).flatten(order="F")


def encode_case(inp: Inputs) -> str:
    """Encode one draw as a single wire case (header + payload)."""
    ext = inp._extent

    lines: list[str] = ["{}".format(ext.npts)]
    for name in _PAYLOAD_ORDER:
        pv = getattr(inp, name)
        flat = _flatten_fortran(pv.data)
        if name in _LOGICAL_PAYLOAD:
            for v in flat:
                lines.append("1" if bool(v) else "0")
        else:
            for v in flat:
                lines.append(_fmt_real(v))
    return "\n".join(lines)


def encode(draws: Iterable[Inputs]) -> str:
    """Encode a sequence of draws into one multi-case wire payload (text)."""
    draw_list = list(draws)
    lines: list[str] = ["{}".format(len(draw_list))]
    for inp in draw_list:
        lines.append(encode_case(inp))
    return "\n".join(lines) + "\n"


def encode_one(inp: Inputs) -> str:
    """Encode a single draw as a one-case wire payload (n_cases = 1)."""
    return encode([inp])
