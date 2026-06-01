"""Deterministic seeded input-distribution sampler for ORCHIDEE `phenology`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../phenology/
sampler.py on the `main` branch). Imports are local to this package. The
framework `run` shim at the bottom adapts the original `_draw_one(extent,
draw_index, rng)` API to the atom callable contract:
`run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE phenology` @ `src_stomate/stomate_phenology.f90:169-558`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface.

Sampler-category declaration
----------------------------
    cell_iid + registry_staged

- `cell_iid`         : per-cell iid uniform draws for value-channel ports.
- `registry_staged`  : the per-PFT `pheno_model(j)` enum table is a BAKED
                       closure of the round-002 probe (compile-time
                       PARAMETER, source-of-record default 13-PFT
                       deployment). The sampler does NOT draw it.

Data protocol
-------------
The sampler emits pure numpy ndarrays. Each port value carries `data` /
`dims` / `units` metadata in a `PortValue`. The `Inputs` frozen dataclass
keys ports by name. Wire-format encoding (ascii-only stdin) is the separate
distributor's job (`distributor_ascii_stdin.py`); the sampler is
wire-format-agnostic.

Mode binding
------------
One swept mode flag `last_ts_year_int ∈ {0, 1}` rotated through the two
`_MODES` rows (the LastTsYear evergreen-recovery branch gate at
stomate_phenology.f90:435). `dt` is held at a fixed source-admissible value
(1.0 day) — it is a header scalar but NOT a mode in this atom's parameter
binding.

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the
sampler with the same `(seed, npts, mode_index)` reproduces byte-identical
ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# These are compile-time PARAMETERs baked into the round-002 probe; nvm=13
# pins the standard 13-PFT pft.def deployment.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — pft_parameters_var.f90:37
_NLEAFAGES = 4     # leaf-age classes — constantes_var.f90:150
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements (carbon only) — constantes_var.f90:185

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the original sweep ran across these four values).
_NPTS_SWEEP = (1, 4, 16, 64)

# Fixed header scalar — phenology timestep (days). Source `dt` at
# stomate_phenology.f90:189 is INTENT(in); the round-002 probe reads it from
# the wire header. The closed-G sampler rotated dt across {0.5, 1.0, 2.0};
# here dt is held at 1.0 day (a source-admissible default) — it is NOT a
# mode binding, only `last_ts_year_int` rotates with `mode_index`.
_DT_DAYS = 1.0

# Mode-flag rotation — 2 entries (last_ts_year_int ∈ {0, 1}).
# `last_ts_year` gates the source body's §4-preamble evergreen-recovery
# block (stomate_phenology.f90:435). Probe stages it per-case from the wire
# header: `LastTsYear = (last_ts_year_int /= 0)` (probe_phenology.F90:1326).
_MODES = (
    ("phenology.m0", 0),
    ("phenology.m1", 1),
)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `phenology`.

    `npts` — horizontal land-domain cell count (free axis at the Execution
             layer). The remaining axes are physical-semantic and pinned by
             the round-002 probe's compile-time PARAMETERs.
    """

    npts: int
    nvm: int = _NVM
    nparts: int = _NPARTS
    nelements: int = _NELEMENTS
    nleafages: int = _NLEAFAGES


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `phenology` port surface — one draw.

    Keyed by source-INTENT port name. Each field is a `PortValue` (data +
    metadata). Header scalars (`dt`, `last_ts_year_int`) and the
    `SpatialExtent` carrier are scalar metadata, not part of the on-wire
    tensor payload. `gpp` and `senescence` are NOT fields (body-inactive
    INTENT(in) ports — off-wire per round-002 response.md §3).
    """

    # scalar header port
    dt: PortValue
    # INTENT(in) payload ports (probe READ order)
    PFTpresent: PortValue
    veget_cov_max: PortValue
    t2m_longterm: PortValue
    t2m_month: PortValue
    t2m_week: PortValue
    maxmoiavail_lastyear: PortValue
    minmoiavail_lastyear: PortValue
    moiavail_month: PortValue
    moiavail_week: PortValue
    gdd_m5_dormance: PortValue
    # INTENT(inout) payload ports (probe READ order)
    gdd_midwinter: PortValue
    ncd_dormance: PortValue
    ngd_minus5: PortValue
    time_hum_min: PortValue
    biomass: PortValue
    leaf_frac: PortValue
    leaf_age: PortValue
    when_growthinit: PortValue
    co2_to_bm: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    last_ts_year_int: int
    _extent: SpatialExtent

    # Probe READ order for the ascii-only-stdin distributor.
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "PFTpresent",
        "veget_cov_max",
        "t2m_longterm",
        "t2m_month",
        "t2m_week",
        "maxmoiavail_lastyear",
        "minmoiavail_lastyear",
        "moiavail_month",
        "moiavail_week",
        "gdd_m5_dormance",
        "gdd_midwinter",
        "ncd_dormance",
        "ngd_minus5",
        "time_hum_min",
        "biomass",
        "leaf_frac",
        "leaf_age",
        "when_growthinit",
        "co2_to_bm",
    )


# Indices from the source (1-based Fortran -> 0-based here).
_ILEAF = 0       # Fortran ileaf=1     constantes_var.f90:153
_ICARBON = 0     # Fortran icarbon=1   constantes_var.f90:186


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `phenology` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 2).
    Numerical bounds mirror the round-001 exploring-distributions sampler.
    """
    npts = ext.npts
    nvm = ext.nvm
    probe_id, last_ts_year_int = _MODES[draw_index % len(_MODES)]

    # --- per-cell t2m ports (random_iid, REAL(r_std) -> float64) -------------
    # Kelvin; t2m_week derived from t2m_month + delta so both arms of the
    # (t2m_week > t2m_month) tests in the helpers fire.
    t2m_longterm = rng.uniform(270.0, 295.0, size=npts)
    t2m_month = rng.uniform(270.0, 305.0, size=npts)
    delta_week = rng.uniform(-8.0, 8.0, size=npts)
    t2m_week = t2m_month + delta_week

    # --- PFTpresent (random_iid bool) ---------------------------------------
    # PFTs 2..6 mostly present (p=0.85); others minority (p=0.20).
    PFTpresent = np.zeros((npts, nvm), dtype=bool)
    for j in range(nvm):
        p_present = 0.85 if 2 <= (j + 1) <= 6 else 0.20
        PFTpresent[:, j] = rng.random(npts) < p_present

    # --- veget_cov_max (random_iid, ~15% pushed below min_sechiba=1e-8) -----
    veget_cov_max = rng.uniform(0.0, 1.0, size=(npts, nvm))
    veget_low_mask = rng.random((npts, nvm)) < 0.15
    veget_cov_max = np.where(veget_low_mask, 1.0e-9, veget_cov_max)

    # --- moisture-availability ports (random_structured: min <= max) --------
    minmoi = rng.uniform(0.0, 0.5, size=(npts, nvm))
    maxmoi = minmoi + rng.uniform(0.0, 0.5, size=(npts, nvm))
    maxmoi = np.minimum(maxmoi, 1.0)  # deterministic repair: clamp into [0,1]
    moiavail_month = rng.uniform(0.0, 1.0, size=(npts, nvm))
    moiavail_week = rng.uniform(0.0, 1.0, size=(npts, nvm))

    # --- GDD / dormancy-day ports (random_iid, non-negative) ----------------
    gdd_m5_dormance = rng.uniform(0.0, 500.0, size=(npts, nvm))
    gdd_midwinter = rng.uniform(0.0, 600.0, size=(npts, nvm))      # INOUT
    ncd_dormance = rng.uniform(0.0, 200.0, size=(npts, nvm))
    ngd_minus5 = rng.uniform(0.0, 200.0, size=(npts, nvm))
    time_hum_min = rng.uniform(0.0, 365.0, size=(npts, nvm))

    # --- when_growthinit (random_iid; ~half exceed min_growthinit_time=300) -
    when_growthinit = rng.uniform(0.0, 600.0, size=(npts, nvm))

    # --- co2_to_bm (random_iid INOUT, non-negative accumulator) -------------
    co2_to_bm = rng.uniform(0.0, 5.0, size=(npts, nvm))

    # --- biomass (npts,nvm,nparts,nelements) random_iid INOUT ---------------
    # Only the icarbon element is read; nelements=1. ileaf slot is log-spaced
    # so the `< min_sechiba` band (LastTsYear evergreen-recovery gate) is
    # covered. NOTE: source-of-truth indices are 1-based Fortran; the closed-G
    # sampler uses ICARBRES=2 (sampler-internal; source has icarbres=8) — this
    # value is irrelevant here because we only directly poke the ILEAF slot.
    biomass = rng.uniform(0.0, 50.0, size=(npts, nvm, _NPARTS, _NELEMENTS))
    log_leaf = rng.uniform(-12.0, np.log10(50.0), size=(npts, nvm))
    biomass[:, :, _ILEAF, _ICARBON] = 10.0 ** log_leaf

    # --- leaf_frac (random_structured: unit-sum closure per (cell, PFT)) ----
    raw = rng.uniform(0.05, 1.0, size=(npts, nvm, _NLEAFAGES))
    leaf_frac = raw / raw.sum(axis=2, keepdims=True)

    # --- leaf_age (random_structured: monotone-along-class) -----------------
    incr = rng.uniform(20.0, 90.0, size=(npts, nvm, _NLEAFAGES))
    leaf_age = np.cumsum(incr, axis=2)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(_DT_DAYS, dtype=np.float64), (), "d"),
        PFTpresent=pv(PFTpresent, ("npts", "nvm"), None),
        veget_cov_max=pv(veget_cov_max, ("npts", "nvm"), "1"),
        t2m_longterm=pv(t2m_longterm, ("npts",), "K"),
        t2m_month=pv(t2m_month, ("npts",), "K"),
        t2m_week=pv(t2m_week, ("npts",), "K"),
        maxmoiavail_lastyear=pv(maxmoi, ("npts", "nvm"), "1"),
        minmoiavail_lastyear=pv(minmoi, ("npts", "nvm"), "1"),
        moiavail_month=pv(moiavail_month, ("npts", "nvm"), "1"),
        moiavail_week=pv(moiavail_week, ("npts", "nvm"), "1"),
        gdd_m5_dormance=pv(gdd_m5_dormance, ("npts", "nvm"), "K d"),
        gdd_midwinter=pv(gdd_midwinter, ("npts", "nvm"), "K d"),
        ncd_dormance=pv(ncd_dormance, ("npts", "nvm"), "d"),
        ngd_minus5=pv(ngd_minus5, ("npts", "nvm"), "d"),
        time_hum_min=pv(time_hum_min, ("npts", "nvm"), "d"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        leaf_frac=pv(leaf_frac, ("npts", "nvm", "nleafages"), "1"),
        leaf_age=pv(leaf_age, ("npts", "nvm", "nleafages"), "d"),
        when_growthinit=pv(when_growthinit, ("npts", "nvm"), "d"),
        co2_to_bm=pv(co2_to_bm, ("npts", "nvm"), "gC m-2 d-1"),
        probe_id=probe_id,
        last_ts_year_int=last_ts_year_int,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the two `_MODES` rows binds the
    `last_ts_year_int` flag. The same `(seed, npts, mode_index)` triple
    always yields the same `Inputs` (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + mode scalars.

    Lands cleanly as an `npz` artifact (the framework's `npz` serializer
    accepts a dict-of-ndarrays). Scalars are kept as 0-d arrays for npz
    packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    out["dt"] = inp.dt.data
    # mode-flag header
    out["last_ts_year_int"] = np.int32(inp.last_ts_year_int)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
