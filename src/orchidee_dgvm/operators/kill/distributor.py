"""Distributor driver: `ascii_only_stdin`.

Vendored from contract-stress-test round-001 exploring-distributions. Imports
the local `Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays (per-port `PortValue` carriers); this separate
distributor layer adapts one draw's data-protocol object into the ASCII text
wire the round-002 `kill` Fortran probe consumes. The sampler is
wire-format-agnostic.

Wire layout (per the round-002 probe oracle.md §6 + probe_kill.F90 READ ORDER)
----------------------------------------------------------------------------
  - first line: `n_cases`
  - per case, header line: `npts ok_dgvm_flag lpj_gap_const_mort_flag`
    (integers; flags 0/1)
  - per case, payload: 15 ports in this positional read order, one value per
    line, Fortran column-major flatten (first index fastest). REAL tokens are
    formatted ``"{:.17g}"`` (IEEE-754 double round-trip); LOGICAL ports
    (`PFTpresent`, `senescence`) are emitted as integer ``0``/``1`` tokens.

      1  lm_lastyearmax  (npts,nvm)                  REAL
      2  ind             (npts,nvm)                  REAL
      3  PFTpresent      (npts,nvm)                  int 0/1 -> LOGICAL
      4  cn_ind          (npts,nvm)                  REAL
      5  senescence      (npts,nvm)                  int 0/1 -> LOGICAL
      6  RIP_time        (npts,nvm)                  REAL
      7  age             (npts,nvm)                  REAL
      8  when_growthinit (npts,nvm)                  REAL
      9  everywhere      (npts,nvm)                  REAL
      10 veget_cov_max   (npts,nvm)                  REAL
      11 npp_longterm    (npts,nvm)                  REAL
      12 leaf_age        (npts,nvm,nleafages)        REAL
      13 leaf_frac       (npts,nvm,nleafages)        REAL
      14 biomass         (npts,nvm,nparts,nelements) REAL
      15 bm_to_litter    (npts,nvm,nparts,nelements) REAL

  - `lai` is NOT on the wire (body-inactive, dropped).
  - `whichroutine` is NOT on the wire (diagnostic-only; the probe supplies
    its own fixed CHARACTER token internally).

Determinism: ``encode_*`` are pure functions of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .sampler import Inputs


DRIVER_NAME = "ascii_only_stdin"


# Positional payload order for the round-002 probe's Variant-3 wire.
# Transcribed from round-002 kill/oracle.md §6 payload list.
_PAYLOAD_ORDER: tuple[str, ...] = (
    "lm_lastyearmax",
    "ind",
    "PFTpresent",
    "cn_ind",
    "senescence",
    "RIP_time",
    "age",
    "when_growthinit",
    "everywhere",
    "veget_cov_max",
    "npp_longterm",
    "leaf_age",
    "leaf_frac",
    "biomass",
    "bm_to_litter",
)

_LOGICAL_PAYLOAD = frozenset({"PFTpresent", "senescence"})


def _fmt_real(x: float) -> str:
    """Format a float as a full IEEE-754 double round-trip token."""
    return "{:.17g}".format(float(x))


def _flatten_fortran(arr: np.ndarray) -> np.ndarray:
    """Fortran column-major flatten — first index fastest."""
    return np.asarray(arr).flatten(order="F")


def encode_case(inp: Inputs) -> str:
    """Encode one draw as a single wire case (header + payload).

    Returns the per-case text (no trailing newline-only blank line; the multi-
    case ``encode`` appends a final newline).
    """
    ext = inp._extent
    ok = 1 if int(inp.ok_dgvm) else 0
    gap = 1 if int(inp.lpj_gap_const_mort) else 0

    lines: list[str] = ["{} {} {}".format(ext.npts, ok, gap)]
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
