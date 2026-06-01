"""Distributor driver: `ascii_only_stdin` for ORCHIDEE `gap`.

Mirrors atoms/orchidee/kill/distributor.py and
atoms/orchidee/prescribe/distributor_ascii_stdin.py. Imports the local
`Inputs` dataclass from this package's `sampler` module.

The sampler emits pure ndarrays (per-port `PortValue` carriers); this separate
distributor layer adapts one draw's data-protocol object into the ASCII text
wire the `gap` Fortran probe consumes. The sampler is wire-format-agnostic.

Wire layout (per probe_gap.F90 READ ORDER)
------------------------------------------
  - first line: `n_cases`
  - per case, header line: `npts ok_dgvm_flag lpj_gap_const_mort_flag dt`
    (three integers + one REAL token; flags 0/1)
  - per case, payload: 9 ports in this positional read order, one value per
    line, Fortran column-major flatten (first index fastest). REAL tokens are
    formatted ``"{:.17g}"`` (IEEE-754 double round-trip); LOGICAL ports
    (`PFTpresent`) are emitted as integer ``0``/``1`` tokens.

      1  npp_longterm       (npts,nvm)                  REAL
      2  turnover_longterm  (npts,nvm,nparts,nelements) REAL
      3  lm_lastyearmax     (npts,nvm)                  REAL
      4  PFTpresent         (npts,nvm)                  int 0/1 -> LOGICAL
      5  t2m_min_daily      (npts,)                     REAL
      6  Tmin_spring_time   (npts,nvm)                  REAL
      7  biomass            (npts,nvm,nparts,nelements) REAL
      8  ind                (npts,nvm)                  REAL
      9  bm_to_litter       (npts,nvm,nparts,nelements) REAL

Determinism: ``encode_*`` are pure functions of the draw object — no RNG, no
clock, no global state — so the wire output is byte-identical for a
byte-identical draw.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .sampler import Inputs


DRIVER_NAME = "ascii_only_stdin"


# Positional payload order for the probe's Variant-3 wire.
_PAYLOAD_ORDER: tuple[str, ...] = Inputs.PAYLOAD_PORT_ORDER

_LOGICAL_PAYLOAD = frozenset({"PFTpresent"})


def _fmt_real(x: float) -> str:
    """Format a float as a full IEEE-754 double round-trip token."""
    return "{:.17g}".format(float(x))


def _flatten_fortran(arr: np.ndarray) -> np.ndarray:
    """Fortran column-major flatten — first index fastest."""
    return np.asarray(arr).flatten(order="F")


def encode_case(inp: Inputs) -> str:
    """Encode one draw as a single wire case (header + payload).

    Returns the per-case text (no trailing blank line; the multi-case ``encode``
    appends a final newline).
    """
    ext = inp._extent
    ok = 1 if int(inp.ok_dgvm) else 0
    gap = 1 if int(inp.lpj_gap_const_mort) else 0

    lines: list[str] = [
        "{} {} {} {}".format(ext.npts, ok, gap, _fmt_real(float(inp.dt.data)))
    ]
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
