"""distributor_ascii_stdin.py — ascii_only_stdin driver for `season`.

Maps one sampler `Inputs` draw object to the Variant-3 ASCII-on-stdin wire the
probing-fortran round-002 `season` probe consumes. Vendored from the
contract-stress-test round-001 exploring-distributions
`distributor_ascii_stdin.py` on the `main` branch; imports rewritten to use
the local sibling `sampler` module instead of a free-floating `import sampler
as S`.

Wire layout (verbatim from probe_season.F90:1174-1300):

  line 1            : "1"   (n_cases — one case per probe invocation)
  line 2 (header)   : npts nvm nslm last_ts_year dt julian_diff
  payload (positional READ order):
    14 INTENT(in) array ports  : veget_cov, veget_cov_max, moiavail_daily,
       t2m_daily, tsoil_daily, soilhum_daily, lalo, precip_daily, npp_daily,
       biomass, turnover_daily, gpp_daily, when_growthinit, begin_leaves
    37 INTENT(inout) ports     : maxmoiavail_lastyear ... onset_date, with the
       scalar tau_longterm read mid-sequence after t2m_longterm.
  Multi-D arrays are Fortran column-major flattened. Floats are %.17e.
  begin_leaves is emitted as integer 0/1 tokens, one per line, column-major.
  t2m_min_daily (body-inactive INTENT(in)) is NOT on the wire — the probe
  constructs it probe-side (round-002 response.md §3).

This distributor is NOT an atom — it has no JSON declaration and is invoked
in-process by `oracle.py`. The driver is a pure function of the draw object:
no RNG, no clock, no global state.
"""
from __future__ import annotations

import numpy as np

from . import sampler as S

DRIVER_NAME = "ascii_only_stdin"

# Positional INTENT(in) array-port order — probe_season.F90:1218-1231.
_IN_PORT_ORDER = [
    "veget_cov", "veget_cov_max", "moiavail_daily", "t2m_daily",
    "tsoil_daily", "soilhum_daily", "lalo", "precip_daily", "npp_daily",
    "biomass", "turnover_daily", "gpp_daily", "when_growthinit",
    # begin_leaves handled specially (integer tokens)
]

# Positional INTENT(inout) port order — probe_season.F90:1234-1276.
# tau_longterm sits between t2m_longterm and t2m_month (scalar READ).
_INOUT_PORT_ORDER = [
    "maxmoiavail_lastyear", "maxmoiavail_thisyear",
    "minmoiavail_lastyear", "minmoiavail_thisyear",
    "maxgppweek_lastyear", "maxgppweek_thisyear",
    "gdd0_lastyear", "gdd0_thisyear",
    "precip_lastyear", "precip_thisyear",
    "lm_lastyearmax", "lm_thisyearmax",
    "maxfpc_lastyear", "maxfpc_thisyear",
    "moiavail_month", "moiavail_week",
    "t2m_longterm",
    "__tau_longterm__",  # scalar marker
    "t2m_month", "t2m_week",
    "tsoil_month", "soilhum_month",
    "npp_longterm", "turnover_longterm",
    "gpp_week", "gdd_m5_dormance", "gdd_midwinter", "ncd_dormance",
    "ngd_minus5", "time_hum_min", "hum_min_dormance", "gdd_init_date",
    "gdd_from_growthinit",
    "Tseason", "Tseason_length", "Tseason_tmp",
    "Tmin_spring_time", "onset_date",
]


def _fmt(x: float) -> str:
    """17 significant digits — IEEE-754 double round-trip."""
    return f"{float(x):.17e}"


def _col_major_tokens(a: np.ndarray) -> str:
    """Fortran column-major flatten of a real array to ES-style tokens."""
    flat = np.asarray(a, dtype=np.float64).flatten(order="F")
    return " ".join(_fmt(v) for v in flat)


def encode(draw: S.Inputs) -> str:
    """Encode one draw object to the Variant-3 ASCII stdin string.

    Returns the complete stdin payload (trailing newline included) for a
    single-case probe invocation.
    """
    ext = draw.extent
    lines: list[str] = []
    lines.append("1")  # n_cases
    # header: npts nvm nslm last_ts_year dt julian_diff
    last_ts = 1 if draw.last_ts_year else 0
    lines.append(
        f"{ext.npts} {ext.nvm} {ext.nslm} {last_ts} "
        f"{_fmt(draw.dt)} {_fmt(draw.julian_diff)}"
    )

    # --- INTENT(in) array ports (positional) ---
    for name in _IN_PORT_ORDER:
        lines.append(_col_major_tokens(getattr(draw, name)))
    # begin_leaves: integer 0/1 tokens, one per line, column-major
    bl = np.asarray(draw.begin_leaves, dtype=bool)
    for j in range(bl.shape[1]):
        for i in range(bl.shape[0]):
            lines.append("1" if bl[i, j] else "0")

    # --- INTENT(inout) ports (positional) ---
    for name in _INOUT_PORT_ORDER:
        if name == "__tau_longterm__":
            lines.append(_fmt(draw.tau_longterm))
        else:
            lines.append(_col_major_tokens(getattr(draw, name)))

    return "\n".join(lines) + "\n"


# Per-driver protocol record — recorded for audit.
PROTOCOL_RECORD = {
    "driver_name": DRIVER_NAME,
    "wire_target": "probing-fortran round-002 season probe (Variant 3)",
    "axis_flatten_order": "fortran_column_major",
    "dtype_map": "native ascii (%.17e float / decimal int / 0-1 logical)",
    "header_fields": "npts nvm nslm last_ts_year dt julian_diff",
    "in_port_order": _IN_PORT_ORDER + ["begin_leaves"],
    "inout_port_order": _INOUT_PORT_ORDER,
    "off_wire_ports": ["t2m_min_daily (body-inactive, dropped per response.md §3)"],
    "metadata_lossy": "units NOT carried (recorded on the sampler)",
}
