"""Deterministic seeded input-distribution sampler for ORCHIDEE `season`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../season/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `_draw_one(rng, ext, last_ts_year)`
API to the atom callable contract: `run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE season` @ `src_stomate/stomate_season.f90:168-1478`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface.

Sampler-category declaration
----------------------------
    cell_iid (+ pft_partition_coherent-flavoured min/max repair on the
    moisture-availability pairs).

- `cell_iid`                  : per-cell / per-(cell, PFT) iid uniform draws
                                for value-channel ports.
- min/max repair              : the four moisture-availability INOUT pairs are
                                drawn independently and then swap-where-needed
                                so `min <= max` per (cell, PFT).

Data protocol
-------------
The sampler emits pure numpy ndarrays. Inputs is a frozen dataclass keyed by
port name. Wire-format encoding (ASCII stdin Variant-3) is the separate
distributor's job (`distributor_ascii_stdin.py`); the sampler is
wire-format-agnostic.

Mode binding
------------
`mode_index` selects the `LastTsYear` year-boundary mode flag:

| `mode_index` | `last_ts_year` |
|:-:|:-:|
| 0 | False |
| 1 | True  |

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed at the round-002 probe's pinned
# values. The probe driver hard-rejects nvm_in != nvm and nslm_in != nslm.
# ---------------------------------------------------------------------------
NVM = 13        # PFT count            — pft_parameters_var.f90:37 default
NSLM = 11       # soil-moisture levels — vertical_soil_var.f90:34 CWRR deployment
NPARTS = 8      # biomass compartments — constantes_var.f90:161 PARAMETER
NELEMENTS = 1   # element count        — constantes_var.f90:185 PARAMETER

# Deterministic-fixed scalar ports.
DT = 1.0             # stomate per-day timestep [d]    — season called with dt=1
JULIAN_DIFF = 100.0  # day-of-year offset [d]          — mid-year, no boundary

# Source-derived constant (constantes_var.f90:127/:130): floor for the
# moisture-availability min/max repair.
MIN_SECHIBA = 1.0e-8

# Mode-flag rotation — `LastTsYear` year-boundary toggle (2 entries).
# Encoded as a tuple of (probe_id, last_ts_year) rows so the same
# (probe_id, mode_index) pattern as sibling atoms carries through.
_MODES = (
    ("season.lty0", False),
    ("season.lty1", True),
)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `season`.

    `npts` is the swept spatial-extent axis; the four physical-semantic counts
    are constants held at the probe's pinned values.
    """

    npts: int
    nvm: int = NVM
    nslm: int = NSLM
    nparts: int = NPARTS
    nelements: int = NELEMENTS


@dataclass(frozen=True)
class Inputs:
    """One populated `season` port surface.

    Field set = 14 INTENT(in) array ports (minus the body-inactive
    `t2m_min_daily`, dropped per round-001 response.md §3) + 37 INTENT(inout)
    array ports + the scalar INTENT(inout) `tau_longterm` + 3 deterministic
    scalars (`dt`, `julian_diff`, mode `last_ts_year`) + the carrier `extent`.
    """

    extent: SpatialExtent
    # --- scalars (deterministic_fixed / parametric_sweep) ---
    dt: float
    julian_diff: float
    last_ts_year: bool          # parametric_sweep mode flag (LastTsYear)
    tau_longterm: float         # INTENT(inout) scalar
    probe_id: str               # trace token for the mode-index row

    # --- 14 INTENT(in) array ports (probe READ order) ---
    veget_cov: np.ndarray
    veget_cov_max: np.ndarray
    moiavail_daily: np.ndarray
    t2m_daily: np.ndarray
    tsoil_daily: np.ndarray
    soilhum_daily: np.ndarray
    lalo: np.ndarray
    precip_daily: np.ndarray
    npp_daily: np.ndarray
    biomass: np.ndarray
    turnover_daily: np.ndarray
    gpp_daily: np.ndarray
    when_growthinit: np.ndarray
    begin_leaves: np.ndarray

    # --- 37 INTENT(inout) array ports (probe READ order) ---
    maxmoiavail_lastyear: np.ndarray
    maxmoiavail_thisyear: np.ndarray
    minmoiavail_lastyear: np.ndarray
    minmoiavail_thisyear: np.ndarray
    maxgppweek_lastyear: np.ndarray
    maxgppweek_thisyear: np.ndarray
    gdd0_lastyear: np.ndarray
    gdd0_thisyear: np.ndarray
    precip_lastyear: np.ndarray
    precip_thisyear: np.ndarray
    lm_lastyearmax: np.ndarray
    lm_thisyearmax: np.ndarray
    maxfpc_lastyear: np.ndarray
    maxfpc_thisyear: np.ndarray
    moiavail_month: np.ndarray
    moiavail_week: np.ndarray
    t2m_longterm: np.ndarray
    t2m_month: np.ndarray
    t2m_week: np.ndarray
    tsoil_month: np.ndarray
    soilhum_month: np.ndarray
    npp_longterm: np.ndarray
    turnover_longterm: np.ndarray
    gpp_week: np.ndarray
    gdd_m5_dormance: np.ndarray
    gdd_midwinter: np.ndarray
    ncd_dormance: np.ndarray
    ngd_minus5: np.ndarray
    time_hum_min: np.ndarray
    hum_min_dormance: np.ndarray
    gdd_init_date: np.ndarray
    gdd_from_growthinit: np.ndarray
    Tseason: np.ndarray
    Tseason_length: np.ndarray
    Tseason_tmp: np.ndarray
    Tmin_spring_time: np.ndarray
    onset_date: np.ndarray

    # per-port unit metadata (audit aid only).
    units: dict = field(default_factory=dict)

    # Probe READ order for the ASCII distributor.
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        # INTENT(in) ports
        "veget_cov", "veget_cov_max", "moiavail_daily", "t2m_daily",
        "tsoil_daily", "soilhum_daily", "lalo", "precip_daily", "npp_daily",
        "biomass", "turnover_daily", "gpp_daily", "when_growthinit",
        "begin_leaves",
        # INTENT(inout) ports
        "maxmoiavail_lastyear", "maxmoiavail_thisyear",
        "minmoiavail_lastyear", "minmoiavail_thisyear",
        "maxgppweek_lastyear", "maxgppweek_thisyear",
        "gdd0_lastyear", "gdd0_thisyear",
        "precip_lastyear", "precip_thisyear",
        "lm_lastyearmax", "lm_thisyearmax",
        "maxfpc_lastyear", "maxfpc_thisyear",
        "moiavail_month", "moiavail_week",
        "t2m_longterm",
        "t2m_month", "t2m_week",
        "tsoil_month", "soilhum_month",
        "npp_longterm", "turnover_longterm",
        "gpp_week", "gdd_m5_dormance", "gdd_midwinter", "ncd_dormance",
        "ngd_minus5", "time_hum_min", "hum_min_dormance", "gdd_init_date",
        "gdd_from_growthinit",
        "Tseason", "Tseason_length", "Tseason_tmp",
        "Tmin_spring_time", "onset_date",
    )


# ----------------------------------------------------------------------------
# Per-port admissible-input envelope (locality.md §3.1 range-check kind).
# Each tuple (lo, hi) is a source-derived physical-realizability box. Bounds
# inherited from the round-001 exploring-distributions workspace.
# ----------------------------------------------------------------------------
_BOUNDS = {
    # INTENT(in) value-channel ports
    "veget_cov": (0.0, 1.0),
    "veget_cov_max": (0.0, 1.0),
    "moiavail_daily": (0.0, 1.0),
    "t2m_daily": (250.0, 320.0),
    "tsoil_daily": (250.0, 320.0),
    "soilhum_daily": (0.0, 1.0),
    "precip_daily": (0.0, 20.0),
    "npp_daily": (0.0, 10.0),
    "biomass": (0.0, 100.0),
    "turnover_daily": (0.0, 1.0),
    "gpp_daily": (0.0, 10.0),
    "when_growthinit": (0.0, 1000.0),
    # INTENT(inout) value-channel ports
    "maxmoiavail_lastyear": (0.0, 1.0),
    "maxmoiavail_thisyear": (0.0, 1.0),
    "minmoiavail_lastyear": (0.0, 1.0),
    "minmoiavail_thisyear": (0.0, 1.0),
    "maxgppweek_lastyear": (0.0, 50.0),
    "maxgppweek_thisyear": (0.0, 50.0),
    "gdd0_lastyear": (0.0, 1000.0),
    "gdd0_thisyear": (0.0, 1000.0),
    "precip_lastyear": (0.0, 2000.0),
    "precip_thisyear": (0.0, 2000.0),
    "lm_lastyearmax": (0.0, 200.0),
    "lm_thisyearmax": (0.0, 200.0),
    "maxfpc_lastyear": (0.0, 1.0),
    "maxfpc_thisyear": (0.0, 1.0),
    "moiavail_month": (0.0, 1.0),
    "moiavail_week": (0.0, 1.0),
    "t2m_longterm": (253.1, 303.1),
    "t2m_month": (250.0, 320.0),
    "t2m_week": (250.0, 320.0),
    "tsoil_month": (250.0, 320.0),
    "soilhum_month": (0.0, 1.0),
    "npp_longterm": (0.0, 1000.0),
    "turnover_longterm": (0.0, 1.0),
    "gpp_week": (0.0, 10.0),
    "gdd_m5_dormance": (0.0, 1000.0),
    "gdd_midwinter": (0.0, 1000.0),
    "ncd_dormance": (0.0, 1100.0),
    "ngd_minus5": (0.0, 365.0),
    "time_hum_min": (0.0, 100.0),
    "hum_min_dormance": (0.0, 1.0),
    "gdd_from_growthinit": (0.0, 1000.0),
    "Tseason": (240.0, 320.0),
    "Tseason_length": (0.0, 366.0),
    "Tseason_tmp": (0.0, 10000.0),
    "Tmin_spring_time": (0.0, 40.0),
    "onset_date": (0.0, 365.0),
}

# Per-port units (data-protocol §2.2; audit annotation, metadata-lossy on the
# ascii_only_stdin wire — recorded here so the wire-dropped units survive).
_UNITS = {
    "dt": "d", "julian_diff": "d", "tau_longterm": "d",
    "veget_cov": "1", "veget_cov_max": "1", "moiavail_daily": "1",
    "t2m_daily": "K", "tsoil_daily": "K", "soilhum_daily": "1",
    "lalo": "degree", "precip_daily": "mm d-1", "npp_daily": "gC m-2 d-1",
    "biomass": "gC m-2", "turnover_daily": "gC m-2 d-1", "gpp_daily": "gC m-2 d-1",
    "when_growthinit": "d", "begin_leaves": "bool",
    "maxmoiavail_lastyear": "1", "maxmoiavail_thisyear": "1",
    "minmoiavail_lastyear": "1", "minmoiavail_thisyear": "1",
    "maxgppweek_lastyear": "gC m-2 d-1", "maxgppweek_thisyear": "gC m-2 d-1",
    "gdd0_lastyear": "degree d", "gdd0_thisyear": "degree d",
    "precip_lastyear": "mm yr-1", "precip_thisyear": "mm yr-1",
    "lm_lastyearmax": "gC m-2", "lm_thisyearmax": "gC m-2",
    "maxfpc_lastyear": "1", "maxfpc_thisyear": "1",
    "moiavail_month": "1", "moiavail_week": "1",
    "t2m_longterm": "K", "t2m_month": "K", "t2m_week": "K",
    "tsoil_month": "K", "soilhum_month": "1", "npp_longterm": "gC m-2 yr-1",
    "turnover_longterm": "gC m-2 yr-1", "gpp_week": "gC m-2 d-1",
    "gdd_m5_dormance": "degree d", "gdd_midwinter": "degree d",
    "ncd_dormance": "d", "ngd_minus5": "d", "time_hum_min": "d",
    "hum_min_dormance": "1", "gdd_init_date": "d", "gdd_from_growthinit": "degree d",
    "Tseason": "K", "Tseason_length": "d", "Tseason_tmp": "K d",
    "Tmin_spring_time": "d", "onset_date": "d",
}

# The two moisture-availability min/max INOUT pairs.
_MINMAX_PAIRS = [
    ("minmoiavail_lastyear", "maxmoiavail_lastyear"),
    ("minmoiavail_thisyear", "maxmoiavail_thisyear"),
]

# Shape-class lookup tables.
_IN_2D_NVM = [
    "veget_cov", "veget_cov_max", "moiavail_daily", "npp_daily",
    "gpp_daily", "when_growthinit",
]
_INOUT_2D_NVM = [
    "maxmoiavail_lastyear", "maxmoiavail_thisyear",
    "minmoiavail_lastyear", "minmoiavail_thisyear",
    "maxgppweek_lastyear", "maxgppweek_thisyear",
    "lm_lastyearmax", "lm_thisyearmax",
    "maxfpc_lastyear", "maxfpc_thisyear",
    "moiavail_month", "moiavail_week",
    "npp_longterm", "gpp_week",
    "gdd_m5_dormance", "gdd_midwinter", "ncd_dormance", "ngd_minus5",
    "time_hum_min", "hum_min_dormance", "gdd_from_growthinit",
    "Tmin_spring_time", "onset_date",
]
_IN_1D = ["t2m_daily", "precip_daily"]
_INOUT_1D = [
    "gdd0_lastyear", "gdd0_thisyear", "precip_lastyear", "precip_thisyear",
    "t2m_longterm", "t2m_month", "t2m_week",
    "Tseason", "Tseason_length", "Tseason_tmp",
]
_2D_NSLM = ["tsoil_daily", "soilhum_daily", "tsoil_month", "soilhum_month"]
_4D = ["biomass", "turnover_daily", "turnover_longterm"]


def _u(rng: np.random.Generator, name: str, shape) -> np.ndarray:
    """random_iid uniform draw over the port's source-derived envelope."""
    lo, hi = _BOUNDS[name]
    return rng.uniform(lo, hi, size=shape).astype(np.float64)


def _draw_one(rng: np.random.Generator, ext: SpatialExtent,
              draw_index: int) -> Inputs:
    """One deterministic draw — a populated `season` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 2).
    """
    probe_id, last_ts_year = _MODES[draw_index % len(_MODES)]
    npts = ext.npts
    sh_nvm = (npts, NVM)
    sh_nslm = (npts, NSLM)
    sh_4d = (npts, NVM, NPARTS, NELEMENTS)

    vals: dict[str, np.ndarray] = {}

    # 2-D (npts, nvm) value-channel ports
    for name in _IN_2D_NVM + _INOUT_2D_NVM:
        vals[name] = _u(rng, name, sh_nvm)
    # 1-D (npts,) value-channel ports
    for name in _IN_1D + _INOUT_1D:
        vals[name] = _u(rng, name, (npts,))
    # 2-D (npts, nslm) ports
    for name in _2D_NSLM:
        vals[name] = _u(rng, name, sh_nslm)
    # 4-D (npts, nvm, nparts, nelements) ports
    for name in _4D:
        vals[name] = _u(rng, name, sh_4d)

    # lalo: (npts, 2) — column 0 latitude [-60,60], column 1 longitude.
    lalo = np.empty((npts, 2), dtype=np.float64)
    lalo[:, 0] = rng.uniform(-60.0, 60.0, size=npts)
    lalo[:, 1] = rng.uniform(-180.0, 180.0, size=npts)
    vals["lalo"] = lalo

    # begin_leaves: LOGICAL (npts, nvm). ~30% True.
    vals["begin_leaves"] = (rng.uniform(0.0, 1.0, size=sh_nvm) < 0.3)

    # gdd_init_date: (npts, 2). Column 0 day-of-year [1,365]; column 1 large.
    gid = np.empty((npts, 2), dtype=np.float64)
    gid[:, 0] = rng.uniform(1.0, 365.0, size=npts)
    gid[:, 1] = rng.uniform(1.0e8, 1.0e9, size=npts)
    vals["gdd_init_date"] = gid

    # tau_longterm scalar INTENT(inout).
    tau_longterm = float(rng.uniform(1.0, 1000.0))

    # cross-port invariant repair: min <= max per (cell, PFT).
    for min_name, max_name in _MINMAX_PAIRS:
        mn = vals[min_name]
        mx = vals[max_name]
        lo = np.minimum(mn, mx)
        hi = np.maximum(mn, mx)
        vals[min_name] = lo
        vals[max_name] = hi

    return Inputs(
        extent=ext,
        dt=DT,
        julian_diff=JULIAN_DIFF,
        last_ts_year=last_ts_year,
        tau_longterm=tau_longterm,
        probe_id=probe_id,
        units=dict(_UNITS),
        **vals,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the two `_MODES` rows binds the
    `last_ts_year` flag. The same `(seed, npts, mode_index)` triple always
    yields the same `Inputs` (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + scalars.

    Lands cleanly as an `npz` artifact (the framework's `npz` serializer
    accepts a dict-of-ndarrays). Scalars are kept as 0-d arrays for npz
    packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name)
    # scalar header ports
    out["dt"] = np.float64(inp.dt)
    out["julian_diff"] = np.float64(inp.julian_diff)
    out["tau_longterm"] = np.float64(inp.tau_longterm)
    out["last_ts_year"] = np.int32(1 if inp.last_ts_year else 0)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp.extent.npts)
    out["nvm"] = np.int32(inp.extent.nvm)
    out["nslm"] = np.int32(inp.extent.nslm)
    out["nparts"] = np.int32(inp.extent.nparts)
    out["nelements"] = np.int32(inp.extent.nelements)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
