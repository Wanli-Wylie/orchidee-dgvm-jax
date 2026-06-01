"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `season`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../season/jax_op.py on the
`main` branch). The numerical body is unchanged; the `OUTPUT_PORTS` tuple
and the framework `run` shim at the bottom are the only additions.
`OUTPUT_PORTS` is lifted here from the original `alignment_run.py` (its
implicit list = the `Outputs` dataclass `_dc_fields` order, which matches
the round-002 probe's stdout marker order in probe_season.F90:1305-1343).

Operator-target
---------------
`SUBROUTINE season` @ `src_stomate/stomate_season.f90:168-1478`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`
(with the embedded `downward_solar_flux` helper at
`src_global/solar.f90:288-596`).

Pattern composition: season = D2 ∘ D1 ∘ A5 ∘ A4 ∘ F5
- D2 : scalar mode-flag dispatch (firstcall / ok_stomate / ok_dgvm /
       LastTsYear). `LastTsYear` is the only sampler-swept dimension; encoded
       TRACED and dispatched by `lax.cond`. `firstcall_season`, `ok_stomate`,
       `ok_dgvm` are STATIC.
- D1 : per-PFT natural / pheno-table predicates (compile-time gated unrolls).
- A5 : per-(cell, PFT) columnwise linear-relaxation arithmetic.
- A4 : `downward_solar_flux` per-cell orbital-mechanics closure.
- F5 : fused multi-output anatomy — one trace, 39 coupled Outputs.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM=13`. Per-PFT tables are static-unrolled.
- `nslm`      : pinned at the sampler/probe level (CWRR deployment value 11);
                visible signature axis carried by tsoil/soilhum-family arrays
                and read from `.shape` at trace time.
- `nparts`    : pinned — visible signature axis on biomass / turnover arrays.
- `nelements` : pinned — visible signature axis on biomass / turnover arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_season import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 39 INTENT(inout) / INTENT(out) ports in the
# round-002 probe's stdout-emission order (probe_season.F90:1305-1343).
# Mirrors the `Outputs` dataclass field declaration order below.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "tau_longterm",
    "t2m_longterm", "t2m_month", "t2m_week",
    "Tseason", "Tseason_tmp", "Tseason_length",
    "gdd0_lastyear", "gdd0_thisyear",
    "precip_lastyear", "precip_thisyear",
    "moiavail_month", "moiavail_week",
    "maxmoiavail_lastyear", "maxmoiavail_thisyear",
    "minmoiavail_lastyear", "minmoiavail_thisyear",
    "maxgppweek_lastyear", "maxgppweek_thisyear",
    "lm_lastyearmax", "lm_thisyearmax",
    "maxfpc_lastyear", "maxfpc_thisyear",
    "npp_longterm", "gpp_week",
    "gdd_m5_dormance", "gdd_midwinter", "ncd_dormance", "ngd_minus5",
    "time_hum_min", "hum_min_dormance", "gdd_from_growthinit",
    "gdd_init_date",
    "Tmin_spring_time", "onset_date",
    "herbivores",
    "tsoil_month", "soilhum_month",
    "turnover_longterm",
)


# =============================================================================
# Closures classvar — module-scope numeric closure the source body reads from
# sibling Fortran modules, lowered per `locality.md §3.2` with per-row
# source-line provenance. Closure-staging pattern: compile-time
# class-attribute bake (`locality.md §6.1`).
#
# Values are the source-of-record defaults at the cited file:line for the
# standard 13-PFT ORCHIDEE deployment, re-read from the ORCHIDEE source at the
# pinned commit. They agree with the round-002 probe `closure_season` MODULE
# (oracle.md §3) — the probe is a cross-check, not the derivation substrate.
# =============================================================================
class Closures:
    """Source-pinned constants, tables, and the one pinned physical-semantic
    shape axis (`NVM`) for the `season` JAX candidate.

    Shape-axis discipline (`target.md §1.3`, `locality.md §3.2`):
      - `npts`      — spatial-extent / runtime-generic: read from `.shape`,
                      NEVER a Closures attribute (absent here).
      - `nvm`       — physical-semantic / oracle-promise `pinned`:
                      `Closures.NVM = 13`. The candidate is a witness of the
                      13-PFT deployment. Divergence: the source binds `nvm`
                      at runtime via `getin_p('NVM')` (control.f90:350);
                      this candidate pins it — recorded in `response.md §1`.
                      `NVM` is pinned because the per-PFT closure tables
                      (`NATURAL`, `LEAF_TAB`, ... below) are length-13
                      source literals indexed by the PFT loop; the JAX body
                      static-unrolls `for j in range(1, NVM)` and the table
                      lookups must be Python-static.
      - `nslm`, `nparts`, `nelements` — physical-semantic, NOT pinned in
                      `Closures`: they are visible signature axes carried by
                      `Inputs`/`Outputs` array fields and read from `.shape`
                      at trace time (`preserved-as-source` per the round-002
                      per-axis record; `oracle.md §8`). The body never
                      indexes `nslm` / `nparts` / `nelements` with a
                      Python-static loop, so they need not be pinned.
    """

    # --- pinned physical-semantic shape axis (support mode) -----------------
    NVM: ClassVar[int] = 13      # PFT count; pft_parameters_var.f90:37 SAVE default.
                                 # per-axis record: physical-semantic / pinned.

    # --- index-base constants (Fortran 1-based -> Python 0-based) -----------
    ILEAF: ClassVar[int] = 0          # constantes_var.f90:153  ileaf = 1
    ICARBON: ClassVar[int] = 0        # constantes_var.f90:186  icarbon = 1
    IBARE_SECHIBA: ClassVar[int] = 0  # constantes_var.f90:141  ibare_sechiba = 1

    # --- numerical / physical constants (constantes_var.f90) ---------------
    ZERO: ClassVar[float] = 0.0               # :218  zero
    UN: ClassVar[float] = 1.0                 # :220  un
    UNDEF: ClassVar[float] = -9999.0          # :125  undef
    MIN_SECHIBA: ClassVar[float] = 1.0e-8     # :127  min_sechiba
    MIN_STOMATE: ClassVar[float] = 1.0e-8     # :130  min_stomate
    LARGE_VALUE: ClassVar[float] = 1.0e33     # :131  large_value
    ZERO_CELSIUS: ClassVar[float] = 273.15    # :236  ZeroCelsius
    SPRING_DAYS_MAX: ClassVar[float] = 40.0   # :117  spring_days_max
    PI: ClassVar[float] = 3.141592653589793   # :216  pi

    # --- season scalar parameters (constantes_var.f90) ---------------------
    GPPFRAC_DORMANCE: ClassVar[float] = 0.2   # :1120 gppfrac_dormance (unused arith)
    TAU_CLIMATOLOGY: ClassVar[float] = 20.0   # :1122 tau_climatology
    HVC1: ClassVar[float] = 0.019             # :1124 hvc1
    HVC2: ClassVar[float] = 1.38              # :1126 hvc2
    LEAF_FRAC_HVC: ClassVar[float] = 0.33     # :1128 leaf_frac_hvc
    TLONG_REF_MAX: ClassVar[float] = 303.1    # :1130 tlong_ref_max
    TLONG_REF_MIN: ClassVar[float] = 253.1    # :1132 tlong_ref_min
    NCD_MAX_YEAR: ClassVar[float] = 3.0       # :1137 ncd_max_year
    GDD_THRESHOLD: ClassVar[float] = 5.0      # :1139 gdd_threshold
    GREEN_AGE_EVER: ClassVar[float] = 2.0     # :1141 green_age_ever
    GREEN_AGE_DEC: ClassVar[float] = 0.5      # :1143 green_age_dec

    # --- tau time constants (constantes_var.f90:854-872) -------------------
    TAU_HUM_MONTH: ClassVar[float] = 20.0     # tau_hum_month
    TAU_HUM_WEEK: ClassVar[float] = 7.0       # tau_hum_week
    TAU_T2M_MONTH: ClassVar[float] = 20.0     # tau_t2m_month
    TAU_T2M_WEEK: ClassVar[float] = 7.0       # tau_t2m_week
    TAU_TSOIL_MONTH: ClassVar[float] = 20.0   # tau_tsoil_month
    TAU_SOILHUM_MONTH: ClassVar[float] = 20.0  # tau_soilhum_month
    TAU_GPP_WEEK: ClassVar[float] = 7.0       # tau_gpp_week
    TAU_GDD: ClassVar[float] = 40.0           # tau_gdd
    TAU_NGD: ClassVar[float] = 50.0           # tau_ngd
    COEFF_TAU_LONGTERM: ClassVar[float] = 3.0  # coeff_tau_longterm

    # --- calendar / time (row-kind 3 — runtime-derived, gregorian non-leap) -
    ONE_YEAR: ClassVar[float] = 365.0   # time.f90:77 one_year; gregorian non-leap.
                                        # tau_longterm_max = coeff_tau_longterm
                                        # * one_year (stomate_data.f90).
    SOLAR_STEP: ClassVar[float] = 1.0   # solar.f90:355-359 step; gregorian -> 1.0.

    # --- orbital parameters (solar.f90:375/385/395, getin_p defaults) ------
    ECC: ClassVar[float] = 0.016724     # ECCENTRICITY default
    PERH: ClassVar[float] = 102.04      # PERIHELIE default
    XOB: ClassVar[float] = 23.446       # OBLIQUITY default

    # --- per-PFT tables (constantes_mtc.f90, identity pft_to_mtc, NVM=13) ---
    #     row-kind 1 source literals; cited at the constantes_mtc.f90 line.
    # natural — :93-95   (T x11, F, F)
    NATURAL: ClassVar[tuple] = (
        True, True, True, True, True, True, True,
        True, True, True, True, False, False,
    )
    # leaf_tab — :75-77
    LEAF_TAB: ClassVar[tuple] = (4, 1, 1, 2, 1, 1, 2, 1, 2, 3, 3, 3, 3)
    # pheno_type — :515-517
    PHENO_TYPE: ClassVar[tuple] = (0, 1, 3, 1, 1, 2, 1, 2, 2, 4, 4, 2, 3)
    # pheno_model — :79-82  ('none' for index 0/1/3/4/6; non-'none' elsewhere)
    PHENO_MODEL: ClassVar[tuple] = (
        "none", "none", "moi", "none", "none", "ncdgdd", "none",
        "ncdgdd", "ngd", "moigdd", "moigdd", "moigdd", "moigdd",
    )
    # ncdgdd_temp — :541-543  (undef x5, 5.0, undef, 0.0, undef x5)
    NCDGDD_TEMP: ClassVar[tuple] = (
        -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
        5.0, -9999.0, 0.0, -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
    )
    # hum_min_time — :549-551  (undef, undef, 50, undef x6, 36, 35, 75, 75)
    HUM_MIN_TIME: ClassVar[tuple] = (
        -9999.0, -9999.0, 50.0, -9999.0, -9999.0, -9999.0,
        -9999.0, -9999.0, -9999.0, 36.0, 35.0, 75.0, 75.0,
    )
    # leaflife_tab — :581-583
    LEAFLIFE_TAB: ClassVar[tuple] = (
        -9999.0, 0.5, 2.0, 0.33, 1.0, 2.0, 0.33, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    )
    # lai_max — :511-513
    LAI_MAX: ClassVar[tuple] = (
        -9999.0, 7.0, 5.0, 5.0, 4.0, 5.0, 3.5, 4.0, 3.0, 2.5, 2.0, 5.0, 5.0,
    )
    # sla — :126-128
    SLA: ClassVar[tuple] = (
        1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3,
        2.6e-2, 1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2,
    )
    # pheno_gdd_crit columns — stomate_data.f90:147-150 assembly of three
    # constantes_mtc.f90 _mtc columns (a/b/c). undef rows for indices 0..8;
    # real for 9,10,11,12. pheno_gdd_crit(j,:) all .NE. undef iff all three
    # columns are real at j.
    PHENO_GDD_CRIT_C: ClassVar[tuple] = (  # :521-523
        -9999.0, -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
        -9999.0, -9999.0, -9999.0, 320.0, 400.0, 320.0, 700.0,
    )
    PHENO_GDD_CRIT_B: ClassVar[tuple] = (  # :525-527
        -9999.0, -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
        -9999.0, -9999.0, -9999.0, 6.25, 0.0, 6.25, 0.0,
    )
    PHENO_GDD_CRIT_A: ClassVar[tuple] = (  # :529-531
        -9999.0, -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
        -9999.0, -9999.0, -9999.0, 0.03125, 0.0, 0.0315, 0.0,
    )

    # --- deployment-pinned mode flag defaults (oracle.md §3.4) -------------
    OK_STOMATE_DEFAULT: ClassVar[int] = 1   # ok_stomate = .TRUE.
    OK_DGVM_DEFAULT: ClassVar[int] = 0      # ok_dgvm = .FALSE.

    # --- derived: tau_longterm_max = coeff_tau_longterm * one_year ----------
    @classmethod
    def tau_longterm_max(cls) -> float:
        # stomate_data.f90: tau_longterm_max = coeff_tau_longterm * one_year.
        return cls.COEFF_TAU_LONGTERM * cls.ONE_YEAR


# =============================================================================
# Typed pytree I/O dataclasses.
#
# Backend: plain @dataclass(frozen=True) + manual jax.tree_util.register_dataclass
# (the closed-bundle reference convention, `workspace.md §5.2`).
#
# INTENT(inout) port-naming convention: SHARED NAME across Inputs and Outputs
# (`workspace.md §5.5`) — the source SUBROUTINE port name appears verbatim on
# both sides (e.g. `moiavail_month` on Inputs and on Outputs).
#
# `t2m_min_daily` (source INTENT(in) at stomate_season.f90:219) is
# body-inactive — DROPPED from Inputs (`locality.md §4.1`; see response.md §3).
# =============================================================================
@dataclass(frozen=True)
class Inputs:
    """Populated `season` input port surface (the body's actual reads).

    Field set = 16 active INTENT(in) array ports + 38 INTENT(inout) ports +
    3 scalars (`dt`, `tau_longterm`, `julian_diff`). `t2m_min_daily` is
    dropped (body-inactive). `npts` is NOT a field — read from `.shape[0]`.
    `last_ts_year` is NOT a field — it is a traced `**params` mode flag.

    Per-field dtype: float64 for value ports, bool for `begin_leaves`.
    Shape axes use symbolic keys; `npts` is runtime-derived, `nvm`/`nslm`/
    `nparts`/`nelements` are the source-declared extents.
    """

    # --- scalars ---
    dt: jax.Array               # ()                       :195  REAL
    tau_longterm: jax.Array     # ()                       :262  REAL INOUT-scalar
    julian_diff: jax.Array      # ()       time.f90:95  julian_diff (lifted)

    # --- 16 active INTENT(in) array ports ---
    veget_cov: jax.Array        # (npts, nvm)              :196
    veget_cov_max: jax.Array    # (npts, nvm)              :198
    moiavail_daily: jax.Array   # (npts, nvm)              :201
    t2m_daily: jax.Array        # (npts,)                  :202
    tsoil_daily: jax.Array      # (npts, nslm)             :203
    soilhum_daily: jax.Array    # (npts, nslm)             :204
    lalo: jax.Array             # (npts, 2)                :205
    precip_daily: jax.Array     # (npts,)                  :206
    npp_daily: jax.Array        # (npts, nvm)              :208
    biomass: jax.Array          # (npts, nvm, nparts, nelements)  :210
    turnover_daily: jax.Array   # (npts, nvm, nparts, nelements)  :211
    gpp_daily: jax.Array        # (npts, nvm)              :213
    when_growthinit: jax.Array  # (npts, nvm)              :216
    begin_leaves: jax.Array     # (npts, nvm)  bool        :218

    # --- 38 INTENT(inout) array ports (shared-name convention) ---
    maxmoiavail_lastyear: jax.Array   # (npts, nvm)        :231
    maxmoiavail_thisyear: jax.Array   # (npts, nvm)        :233
    minmoiavail_lastyear: jax.Array   # (npts, nvm)        :235
    minmoiavail_thisyear: jax.Array   # (npts, nvm)        :237
    maxgppweek_lastyear: jax.Array    # (npts, nvm)        :239
    maxgppweek_thisyear: jax.Array    # (npts, nvm)        :241
    gdd0_lastyear: jax.Array          # (npts,)            :243
    gdd0_thisyear: jax.Array          # (npts,)            :244
    precip_lastyear: jax.Array        # (npts,)            :245
    precip_thisyear: jax.Array        # (npts,)            :247
    lm_lastyearmax: jax.Array         # (npts, nvm)        :249
    lm_thisyearmax: jax.Array         # (npts, nvm)        :251
    maxfpc_lastyear: jax.Array        # (npts, nvm)        :253
    maxfpc_thisyear: jax.Array        # (npts, nvm)        :255
    moiavail_month: jax.Array         # (npts, nvm)        :257
    moiavail_week: jax.Array          # (npts, nvm)        :259
    t2m_longterm: jax.Array           # (npts,)            :261
    t2m_month: jax.Array              # (npts,)            :263
    t2m_week: jax.Array               # (npts,)            :264
    tsoil_month: jax.Array            # (npts, nslm)       :272
    soilhum_month: jax.Array          # (npts, nslm)       :273
    npp_longterm: jax.Array           # (npts, nvm)        :274
    turnover_longterm: jax.Array      # (npts, nvm, nparts, nelements)  :276
    gpp_week: jax.Array               # (npts, nvm)        :278
    gdd_m5_dormance: jax.Array        # (npts, nvm)        :280
    gdd_midwinter: jax.Array          # (npts, nvm)        :282
    ncd_dormance: jax.Array           # (npts, nvm)        :283
    ngd_minus5: jax.Array             # (npts, nvm)        :285
    time_hum_min: jax.Array           # (npts, nvm)        :286
    hum_min_dormance: jax.Array       # (npts, nvm)        :288
    gdd_init_date: jax.Array          # (npts, 2)          :290
    gdd_from_growthinit: jax.Array    # (npts, nvm)        :291
    Tseason: jax.Array                # (npts,)            :265
    Tseason_length: jax.Array         # (npts,)            :268
    Tseason_tmp: jax.Array            # (npts,)            :267
    Tmin_spring_time: jax.Array       # (npts, nvm)        :270
    onset_date: jax.Array             # (npts, nvm)        :271


@dataclass(frozen=True)
class Outputs:
    """`season` output port surface — 1 INTENT(out) + 38 INTENT(inout) ports
    re-emitted post-update (39 fields total). Shared-name convention.

    Order matches the round-002 probe's stdout marker order
    (`probe_season.F90` `wr*` call sequence) for harness convenience; the
    comparison surface is name-keyed (`protocol.md §6.3`), so order is not
    load-bearing for correctness.
    """

    tau_longterm: jax.Array           # ()
    t2m_longterm: jax.Array           # (npts,)
    t2m_month: jax.Array              # (npts,)
    t2m_week: jax.Array               # (npts,)
    Tseason: jax.Array                # (npts,)
    Tseason_tmp: jax.Array            # (npts,)
    Tseason_length: jax.Array         # (npts,)
    gdd0_lastyear: jax.Array          # (npts,)
    gdd0_thisyear: jax.Array          # (npts,)
    precip_lastyear: jax.Array        # (npts,)
    precip_thisyear: jax.Array        # (npts,)
    moiavail_month: jax.Array         # (npts, nvm)
    moiavail_week: jax.Array          # (npts, nvm)
    maxmoiavail_lastyear: jax.Array   # (npts, nvm)
    maxmoiavail_thisyear: jax.Array   # (npts, nvm)
    minmoiavail_lastyear: jax.Array   # (npts, nvm)
    minmoiavail_thisyear: jax.Array   # (npts, nvm)
    maxgppweek_lastyear: jax.Array    # (npts, nvm)
    maxgppweek_thisyear: jax.Array    # (npts, nvm)
    lm_lastyearmax: jax.Array         # (npts, nvm)
    lm_thisyearmax: jax.Array         # (npts, nvm)
    maxfpc_lastyear: jax.Array        # (npts, nvm)
    maxfpc_thisyear: jax.Array        # (npts, nvm)
    npp_longterm: jax.Array           # (npts, nvm)
    gpp_week: jax.Array               # (npts, nvm)
    gdd_m5_dormance: jax.Array        # (npts, nvm)
    gdd_midwinter: jax.Array          # (npts, nvm)
    ncd_dormance: jax.Array           # (npts, nvm)
    ngd_minus5: jax.Array             # (npts, nvm)
    time_hum_min: jax.Array           # (npts, nvm)
    hum_min_dormance: jax.Array       # (npts, nvm)
    gdd_from_growthinit: jax.Array    # (npts, nvm)
    gdd_init_date: jax.Array          # (npts, 2)
    Tmin_spring_time: jax.Array       # (npts, nvm)
    onset_date: jax.Array             # (npts, nvm)
    herbivores: jax.Array             # (npts, nvm)   INTENT(out)
    tsoil_month: jax.Array            # (npts, nslm)
    soilhum_month: jax.Array          # (npts, nslm)
    turnover_longterm: jax.Array      # (npts, nvm, nparts, nelements)


# --- mandatory pytree registration (workspace.md §5.4, protocol.md §3.1) ----
jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[f.name for f in _dc_fields(Inputs)],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=[f.name for f in _dc_fields(Outputs)],
    meta_fields=[],
)


# =============================================================================
# Embedded helper — downward_solar_flux (solar.f90:288-596).
#
# Multi-SUBROUTINE locality (`locality.md §5`): the helper is embedded as an
# inner module-private function. It is a cell-local computation (each grid
# point computes its own flux from its own latitude); `season` calls it with
# nband=1 and reads only `solad` (the §6 gdd_init_date update). The orbital
# constants (ecc/perh/xob/step) are SAVE-init values lowered into `Closures`
# — the source's `lstep_init` first-call orbital read; the namelist getin_p
# overrides are severed (source defaults stand, oracle.md §6).
# =============================================================================
def _downward_solar_flux(latitude: jax.Array, jday: jax.Array) -> jax.Array:
    """Direct downward solar flux `solad[:, 0]` at nband=1, rtime=12., cloud=0.

    Returns the per-cell `solad` (shape `(npts,)`). Source: `solar.f90:288-596`
    — the `lstep_init`-gated orbital block (constants lowered to `Closures`),
    the scalar orbital/calendar arithmetic (:402-487), and the per-cell
    `coszen`/`trans`/`fdiffuse` arithmetic (:491-570) + the `nband=1` waveband
    loop (:575-592). Pattern: A4 — per-cell pointwise closure, scalar orbital
    constants broadcast over the cell axis. `season` calls with `cloud=0`.
    """
    pi = Closures.PI
    pir = pi / 180.0                       # solar.f90:322  pir = pi/180.
    ecc = Closures.ECC                     # :375 (getin_p default)
    perh = Closures.PERH                   # :385
    xob = Closures.XOB                     # :395
    step = Closures.SOLAR_STEP             # :361 gregorian -> 1.0

    # -- scalar orbital/calendar arithmetic, solar.f90:408-487 --------------
    # jday is a traced scalar (julian_diff); rtime is the source-literal 12.
    rtime = 12.0
    orbit = 2.0 * pi * jday / 365.2425                       # :408
    angle = 2.0 * pi * (rtime - 12.0) / 24.0                 # :411  (== 0)
    xl = perh + 180.0                                        # :442
    so = jnp.sin(xob * pir)                                  # :444
    xllp = xl * pir                                          # :446
    xee = ecc * ecc                                          # :447
    xse = jnp.sqrt(1.0 - xee)                                # :448
    xlam = ((ecc / 2.0 + ecc * xee / 8.0) * (1.0 + xse) * jnp.sin(xllp)
            - xee / 4.0 * (0.5 + xse) * jnp.sin(2.0 * xllp)
            + ecc * xee / 8.0 * (1.0 / 3.0 + xse) * jnp.sin(3.0 * xllp))  # :450-452
    xlam = 2.0 * xlam / pir                                  # :453
    dlamm = xlam + (jnp.floor(jday).astype(jday.dtype) - 79.0) * step     # :455 INT(jday)
    anm = dlamm - xl                                         # :456
    ranm = anm * pir                                         # :457
    xee = xee * ecc                                          # :458
    ranv = (ranm + (2.0 * ecc - xee / 4.0) * jnp.sin(ranm)
            + 5.0 / 4.0 * ecc * ecc * jnp.sin(2.0 * ranm)
            + 13.0 / 12.0 * xee * jnp.sin(3.0 * ranm))       # :460-461
    anv = ranv / pir                                         # :463
    tls = anv + xl                                           # :465
    rlam = tls * pir                                         # :467
    sd = so * jnp.sin(rlam)                                  # :471
    cd = jnp.sqrt(1.0 - sd * sd)                             # :472
    deltar = jnp.arctan(sd / cd)                             # :474
    dis_st = (1.0 - ecc * ecc) / (1.0 + ecc * jnp.cos(ranv))  # :479
    ddt = 1.0 / dis_st                                       # :481
    sw = ddt * ddt * 1370.0                                  # :485
    xdecl = deltar                                           # :487

    # -- per-cell arithmetic, solar.f90:491-570 (A4 broadcast over npts) ----
    xlat = latitude * pi / 180.0                             # :495
    coszen = jnp.maximum(
        0.0,
        jnp.sin(xlat) * jnp.sin(xdecl)
        + jnp.cos(xlat) * jnp.cos(xdecl) * jnp.cos(angle),
    )                                                        # :499-500
    cloud = 0.0                                              # season passes cloud=0
    trans = 0.251 + 0.509 * (1.0 - cloud)                    # :527
    fdiffuse = 1.0045 + trans * (0.0435 + trans * (-3.5227 + trans * 2.6313))  # :545-546
    # :548  IF (trans > 0.75) fdiffuse = 0.166  — per-cell where (trans is scalar)
    fdiffuse = jnp.where(trans > 0.75, 0.166, fdiffuse)      # :548
    # -- nband=1 waveband loop, solar.f90:575-592 --------------------------
    # nband=1 -> frac = 1./REAL(nband) = 1.0 (:583).
    frac = 1.0
    solad = sw * coszen * frac * trans * (1.0 - fdiffuse)    # :590
    return solad


# =============================================================================
# Main operator.
# =============================================================================
def season(
    inputs: Inputs,
    *,
    last_ts_year: jax.Array | int | bool,
    probe_id: str = "",
    ok_stomate_i: int = Closures.OK_STOMATE_DEFAULT,
    ok_dgvm_i: int = Closures.OK_DGVM_DEFAULT,
) -> Outputs:
    """JAX candidate for `SUBROUTINE season` (stomate_season.f90:168-1478).

    Parameters
    ----------
    inputs : Inputs
        The traced typed pytree of `season` ports.
    last_ts_year : array | int | bool
        The `LastTsYear` year-boundary mode flag (`stomate_season.f90:1277`).
        TRACED — dispatched by `lax.cond` (the §21 year-end rollover branch);
        the sampler sweeps it 50/50. May be passed as a 0/1 int, a bool, or
        a traced scalar.
    probe_id : str
        Trace-label token (`target.md §7.9`); not consumed by the body.
    ok_stomate_i, ok_dgvm_i : int
        STATIC mode flags (`stomate_season.f90:1161, 1185`); the witnessed
        deployment is `ok_stomate=1, ok_dgvm=0` (oracle.md §3.4). Listed in
        `static_argnames`; the §19 branch structure is Python-static on them.

    Returns
    -------
    Outputs
        The 39-port post-update surface.
    """
    C = Closures
    npts = inputs.t2m_daily.shape[0]      # runtime-generic spatial extent
    NVM = C.NVM                           # pinned physical-semantic axis
    dt = inputs.dt
    jdiff = inputs.julian_diff
    zero = C.ZERO
    undef = C.UNDEF
    eps = jnp.finfo(jnp.float64).eps      # EPSILON(zero) — IEEE-754 double eps

    # per-PFT closure tables as jnp arrays (compile-time constants).
    natural = jnp.asarray(C.NATURAL, dtype=bool)             # (nvm,)
    leaf_tab = C.LEAF_TAB
    pheno_type = C.PHENO_TYPE
    pheno_model = C.PHENO_MODEL
    ncdgdd_temp = C.NCDGDD_TEMP
    hum_min_time = C.HUM_MIN_TIME
    leaflife_tab = C.LEAFLIFE_TAB
    lai_max = C.LAI_MAX
    sla = C.SLA
    # pheno_gdd_crit(j,:) all .NE. undef  iff all three columns real at j.
    pheno_gdd_crit_defined = tuple(
        (C.PHENO_GDD_CRIT_A[j] != undef)
        and (C.PHENO_GDD_CRIT_B[j] != undef)
        and (C.PHENO_GDD_CRIT_C[j] != undef)
        for j in range(NVM)
    )

    # working copies of every INTENT(inout) port -----------------------------
    maxmoiavail_lastyear = inputs.maxmoiavail_lastyear
    maxmoiavail_thisyear = inputs.maxmoiavail_thisyear
    minmoiavail_lastyear = inputs.minmoiavail_lastyear
    minmoiavail_thisyear = inputs.minmoiavail_thisyear
    maxgppweek_lastyear = inputs.maxgppweek_lastyear
    maxgppweek_thisyear = inputs.maxgppweek_thisyear
    gdd0_lastyear = inputs.gdd0_lastyear
    gdd0_thisyear = inputs.gdd0_thisyear
    precip_lastyear = inputs.precip_lastyear
    precip_thisyear = inputs.precip_thisyear
    lm_lastyearmax = inputs.lm_lastyearmax
    lm_thisyearmax = inputs.lm_thisyearmax
    maxfpc_lastyear = inputs.maxfpc_lastyear
    maxfpc_thisyear = inputs.maxfpc_thisyear
    moiavail_month = inputs.moiavail_month
    moiavail_week = inputs.moiavail_week
    t2m_longterm = inputs.t2m_longterm
    tau_longterm = inputs.tau_longterm
    t2m_month = inputs.t2m_month
    t2m_week = inputs.t2m_week
    tsoil_month = inputs.tsoil_month
    soilhum_month = inputs.soilhum_month
    npp_longterm = inputs.npp_longterm
    turnover_longterm = inputs.turnover_longterm
    gpp_week = inputs.gpp_week
    gdd_m5_dormance = inputs.gdd_m5_dormance
    gdd_midwinter = inputs.gdd_midwinter
    ncd_dormance = inputs.ncd_dormance
    ngd_minus5 = inputs.ngd_minus5
    time_hum_min = inputs.time_hum_min
    hum_min_dormance = inputs.hum_min_dormance
    gdd_init_date = inputs.gdd_init_date
    gdd_from_growthinit = inputs.gdd_from_growthinit
    Tseason = inputs.Tseason
    Tseason_length = inputs.Tseason_length
    Tseason_tmp = inputs.Tseason_tmp
    Tmin_spring_time = inputs.Tmin_spring_time
    onset_date = inputs.onset_date

    moiavail_daily = inputs.moiavail_daily
    t2m_daily = inputs.t2m_daily
    tsoil_daily = inputs.tsoil_daily
    soilhum_daily = inputs.soilhum_daily
    npp_daily = inputs.npp_daily
    gpp_daily = inputs.gpp_daily
    precip_daily = inputs.precip_daily
    when_growthinit = inputs.when_growthinit
    biomass = inputs.biomass
    turnover_daily = inputs.turnover_daily
    veget_cov = inputs.veget_cov
    veget_cov_max = inputs.veget_cov_max
    begin_leaves = inputs.begin_leaves

    # =====================================================================
    # §1.1  ncd_max = ncd_max_year * one_year         (stomate_season.f90:330)
    # =====================================================================
    ncd_max = C.NCD_MAX_YEAR * C.ONE_YEAR

    # =====================================================================
    # §1.3  first-call min_stomate-gated re-initializations.
    # The probe calls season_clear() per case (probe_season.F90), so
    # firstcall_season is .TRUE. on every witnessed case -> §1.3 always
    # executes. Realized unconditionally (D2-static / D4 compile-out;
    # locality.md §3.3). The diagnostic WRITEs at :341-354 are not arithmetic.
    # =====================================================================
    # :368-374  "monthly" moisture availability — SUM over PFTs 2..nvm (Python
    # slice [1:]); ABS(SUM(...)) < min_stomate -> set the WHOLE array (all PFTs)
    # to today's moisture availability.
    init_moi_month = jnp.abs(jnp.sum(moiavail_month[:, 1:])) < C.MIN_STOMATE
    moiavail_month = jnp.where(init_moi_month, moiavail_daily, moiavail_month)
    # :378-384  "weekly" moisture availability.
    init_moi_week = jnp.abs(jnp.sum(moiavail_week[:, 1:])) < C.MIN_STOMATE
    moiavail_week = jnp.where(init_moi_week, moiavail_daily, moiavail_week)
    # :389-395  "monthly" 2m temperature — SUM over all cells.
    init_t2m_month = jnp.abs(jnp.sum(t2m_month)) < C.MIN_STOMATE
    t2m_month = jnp.where(init_t2m_month, t2m_daily, t2m_month)
    # :398-404  "weekly" 2m temperature.
    init_t2m_week = jnp.abs(jnp.sum(t2m_week)) < C.MIN_STOMATE
    t2m_week = jnp.where(init_t2m_week, t2m_daily, t2m_week)
    # :408-415  "monthly" soil temperature.
    init_tsoil_month = jnp.abs(jnp.sum(tsoil_month)) < C.MIN_STOMATE
    tsoil_month = jnp.where(init_tsoil_month, tsoil_daily, tsoil_month)
    # :418-425  "monthly" soil humidity.
    init_soilhum_month = jnp.abs(jnp.sum(soilhum_month)) < C.MIN_STOMATE
    soilhum_month = jnp.where(init_soilhum_month, soilhum_daily, soilhum_month)
    # :428-431  gdd_m5_dormance — SUM over PFTs 2..nvm; -> undef on all PFTs.
    init_gdd_m5 = jnp.abs(jnp.sum(gdd_m5_dormance[:, 1:])) < C.MIN_STOMATE
    gdd_m5_dormance = jnp.where(init_gdd_m5, undef, gdd_m5_dormance)
    # :433-438  gdd_midwinter -> undef.
    init_gdd_mw = jnp.abs(jnp.sum(gdd_midwinter[:, 1:])) < C.MIN_STOMATE
    gdd_midwinter = jnp.where(init_gdd_mw, undef, gdd_midwinter)
    # :440-444  ncd_dormance -> undef.
    init_ncd = jnp.abs(jnp.sum(ncd_dormance[:, 1:])) < C.MIN_STOMATE
    ncd_dormance = jnp.where(init_ncd, undef, ncd_dormance)
    # :446-449 ngd, :451-454 npp_longterm, :456-459 turnover_longterm,
    # :461-464 gpp_week — these blocks emit only a WRITE (no array mutation):
    # the body has NO assignment in those IF blocks, so no JAX op is needed.
    # :470-477  minmoiavail_thisyear — SUM over PFTs 2..nvm; -> large_value.
    init_minmoi = jnp.abs(jnp.sum(minmoiavail_thisyear[:, 1:])) < C.MIN_STOMATE
    minmoiavail_thisyear = jnp.where(
        init_minmoi, C.LARGE_VALUE, minmoiavail_thisyear
    )

    # =====================================================================
    # §  downward_solar_flux + gdd_init_date update    (:488-494)
    # =====================================================================
    # :488  cloud(:) = zero ; :489 CALL downward_solar_flux(npts, lalo(:,1),
    # julian_diff, 12., cloud, 1, solad, solai). lalo(:,1) is column 0.
    solad = _downward_solar_flux(inputs.lalo[:, 0], jdiff)   # (npts,)
    # :491-494  WHERE (solad(:) < gdd_init_date(:,2)) update both columns.
    gid0 = gdd_init_date[:, 0]
    gid1 = gdd_init_date[:, 1]
    upd_gid = solad < gid1                                   # (npts,)
    gid0 = jnp.where(upd_gid, jdiff, gid0)
    gid1 = jnp.where(upd_gid, solad, gid1)
    gdd_init_date = jnp.stack([gid0, gid1], axis=1)

    # =====================================================================
    # §2  Moisture availability — linear relaxation (:530-550)
    # =====================================================================
    # :530-531  monthly relaxation (whole-array A5 broadcast).
    moiavail_month = (
        moiavail_month * (C.TAU_HUM_MONTH - dt) + moiavail_daily * dt
    ) / C.TAU_HUM_MONTH
    # :533-537  DO j=2,nvm WHERE(ABS(moiavail_month(:,j))<EPSILON) -> zero.
    # Per-cell predicate over PFTs 1..nvm-1; PFT 0 (Fortran j=1) untouched.
    mask = jnp.abs(moiavail_month) < eps
    pft_ge1 = (jnp.arange(NVM) >= 1)[None, :]                # (1,nvm) PFT>=1 mask
    moiavail_month = jnp.where(mask & pft_ge1, zero, moiavail_month)
    # :543-544  weekly relaxation.
    moiavail_week = (
        moiavail_week * (C.TAU_HUM_WEEK - dt) + moiavail_daily * dt
    ) / C.TAU_HUM_WEEK
    # :546-550  DO j=2,nvm WHERE(ABS(...)<EPSILON) -> zero.
    mask = jnp.abs(moiavail_week) < eps
    moiavail_week = jnp.where(mask & pft_ge1, zero, moiavail_week)

    # =====================================================================
    # §3  2-meter temperatures — linear relaxation (:576-641)
    # =====================================================================
    # :576  tau_longterm = MIN(tau_longterm+dt, tau_longterm_max).
    tau_longterm = jnp.minimum(tau_longterm + dt, C.tau_longterm_max())
    # :579-580  t2m_longterm relaxation.
    t2m_longterm = (
        t2m_longterm * (tau_longterm - dt) + t2m_daily * dt
    ) / tau_longterm
    # :583  clamp to [tlong_ref_min, tlong_ref_max].
    t2m_longterm = jnp.maximum(
        C.TLONG_REF_MIN, jnp.minimum(C.TLONG_REF_MAX, t2m_longterm)
    )
    # :585-588  xios send + histwrite — diagnostic side-effects, severed.
    # :594-595  t2m_month relaxation.
    t2m_month = (
        t2m_month * (C.TAU_T2M_MONTH - dt) + t2m_daily * dt
    ) / C.TAU_T2M_MONTH
    # :597-599  WHERE(ABS(t2m_month)<EPSILON) -> zero (per-cell, all cells).
    t2m_month = jnp.where(jnp.abs(t2m_month) < eps, zero, t2m_month)
    # :602-606  onset_date: WHERE(begin_leaves) julian_diff ELSEWHERE 0.
    onset_date = jnp.where(begin_leaves, jdiff, zero)
    # :609-612  "seasonal" temperature accumulation — per-cell WHERE.
    Tseason_warm = t2m_week > C.ZERO_CELSIUS
    Tseason_tmp = jnp.where(Tseason_warm, Tseason_tmp + t2m_week, Tseason_tmp)
    Tseason_length = jnp.where(
        Tseason_warm, Tseason_length + dt, Tseason_length
    )
    # :615-630  Tmin in spring — DO j=1,nvm IF(leaf_tab(j)==1 .AND.
    # pheno_type(j)==2). Per-PFT static gate (Python `if` on Closures tables,
    # D2-static): only broadleaf-summergreen PFTs are treated.
    tmin_cols = [Tmin_spring_time[:, j] for j in range(NVM)]
    for j in range(NVM):                       # static unroll over NVM (D2-static)
        if leaf_tab[j] == 1 and pheno_type[j] == 2:
            col = tmin_cols[j]
            # :620-624  WHERE(col>0 .AND. col<spring_days_max) col+1 ELSE 0.
            grow = (col > 0) & (col < C.SPRING_DAYS_MAX)
            col = jnp.where(grow, col + 1.0, zero)
            # :626-628  WHERE(begin_leaves(:,j)) col = 1.
            col = jnp.where(begin_leaves[:, j], 1.0, col)
            tmin_cols[j] = col
    Tmin_spring_time = jnp.stack(tmin_cols, axis=1)
    # :636-637  t2m_week relaxation.
    t2m_week = (
        t2m_week * (C.TAU_T2M_WEEK - dt) + t2m_daily * dt
    ) / C.TAU_T2M_WEEK
    # :639-641  WHERE(ABS(t2m_week)<EPSILON) -> zero.
    t2m_week = jnp.where(jnp.abs(t2m_week) < eps, zero, t2m_week)

    # =====================================================================
    # §4  monthly soil temperature (:651-656)
    # =====================================================================
    tsoil_month = (
        tsoil_month * (C.TAU_TSOIL_MONTH - dt) + tsoil_daily * dt
    ) / C.TAU_TSOIL_MONTH
    tsoil_month = jnp.where(jnp.abs(tsoil_month) < eps, zero, tsoil_month)

    # =====================================================================
    # §5  monthly soil humidity (:665-670)
    # =====================================================================
    soilhum_month = (
        soilhum_month * (C.TAU_SOILHUM_MONTH - dt) + soilhum_daily * dt
    ) / C.TAU_SOILHUM_MONTH
    soilhum_month = jnp.where(jnp.abs(soilhum_month) < eps, zero, soilhum_month)

    # §6  time_lowgpp — the source DO loop at :693-710 is fully commented out
    # (NVMODIF); no arithmetic. No JAX op.

    # =====================================================================
    # §7  growing degree days gdd_m5_dormance + gdd_from_growthinit
    #     (:729-797)  DO j=2,nvm  — per-PFT static unroll (D2-static gate on
    #     Closures tables) over per-cell WHERE updates (A5).
    # =====================================================================
    t2m_warm0 = t2m_daily > C.ZERO_CELSIUS                              # (npts,)
    t2m_warm_m5 = t2m_daily > (C.ZERO_CELSIUS - C.GDD_THRESHOLD)        # (npts,)
    gid0_eq_jdiff = gdd_init_date[:, 0] == jdiff                        # (npts,)
    gfg_cols = [gdd_from_growthinit[:, j] for j in range(NVM)]
    gdd_m5_cols = [gdd_m5_dormance[:, j] for j in range(NVM)]
    for j in range(1, NVM):                    # DO j=2,nvm  (Fortran 1-based)
        wgi_j = when_growthinit[:, j]
        # :731-743  gdd_from_growthinit — IF(.NOT. natural(j)) ELSE undef.
        if not C.NATURAL[j]:
            gfg = gfg_cols[j]
            # :733-735  WHERE(when_growthinit==0) gfg = zero.
            gfg = jnp.where(wgi_j == zero, zero, gfg)
            # :737-740  WHERE(t2m_daily>ZeroCelsius) gfg += dt*(t2m-ZC).
            gfg = jnp.where(
                t2m_warm0, gfg + dt * (t2m_daily - C.ZERO_CELSIUS), gfg
            )
            gfg_cols[j] = gfg
        else:
            gfg_cols[j] = jnp.full((npts,), undef)
        # :749-786  IF(ALL(pheno_gdd_crit(j,:) .NE. undef)) — gdd_m5_dormance.
        if pheno_gdd_crit_defined[j]:
            g5 = gdd_m5_cols[j]
            # :755-759  WHERE(gdd_init_date(:,1)==julian_diff) g5 = zero.
            g5 = jnp.where(gid0_eq_jdiff, zero, g5)
            # :765-769  WHERE(when_growthinit==0) g5 = undef.
            g5 = jnp.where(wgi_j == zero, undef, g5)
            # :775-779  WHERE(t2m_daily>(ZC-gdd_threshold) .AND. g5/=undef)
            #           g5 += dt*(t2m-(ZC-gdd_threshold)).
            cond_upd = t2m_warm_m5 & (g5 != undef)
            g5 = jnp.where(
                cond_upd,
                g5 + dt * (t2m_daily - (C.ZERO_CELSIUS - C.GDD_THRESHOLD)),
                g5,
            )
            # :781-784  WHERE(g5/=undef) g5 *= (tau_gdd-dt)/tau_gdd.
            g5 = jnp.where(
                g5 != undef, g5 * (C.TAU_GDD - dt) / C.TAU_GDD, g5
            )
            gdd_m5_cols[j] = g5
    gdd_from_growthinit = jnp.stack(gfg_cols, axis=1)
    # :793-797  DO j=2,nvm WHERE(ABS(gdd_m5_dormance(:,j))<EPSILON) -> zero.
    gdd_m5_dormance = jnp.stack(gdd_m5_cols, axis=1)
    mask = jnp.abs(gdd_m5_dormance) < eps
    gdd_m5_dormance = jnp.where(mask & pft_ge1, zero, gdd_m5_dormance)

    # =====================================================================
    # §8  gdd_midwinter (:817-862)  DO j=2,nvm IF(ncdgdd_temp(j)/=undef).
    # =====================================================================
    gdd_mw_cols = [gdd_midwinter[:, j] for j in range(NVM)]
    for j in range(1, NVM):
        if ncdgdd_temp[j] != undef:
            gmw = gdd_mw_cols[j]
            # :830-834  WHERE(gdd_init_date(:,1)==julian_diff) gmw = zero.
            gmw = jnp.where(gid0_eq_jdiff, zero, gmw)
            # :840-845  WHERE(t2m_month>t2m_week .AND. t2m_month>t2m_longterm)
            #           gmw = undef  ("midsummer").
            midsummer = (t2m_month > t2m_week) & (t2m_month > t2m_longterm)
            gmw = jnp.where(midsummer, undef, gmw)
            # :851-858  WHERE(gmw/=undef .AND. t2m_daily>ncdgdd_temp(j)+ZC)
            #           gmw += dt*(t2m_daily-(ncdgdd_temp(j)+ZC)).
            thr = ncdgdd_temp[j] + C.ZERO_CELSIUS
            cond_upd = (gmw != undef) & (t2m_daily > thr)
            gmw = jnp.where(cond_upd, gmw + dt * (t2m_daily - thr), gmw)
            gdd_mw_cols[j] = gmw
    gdd_midwinter = jnp.stack(gdd_mw_cols, axis=1)

    # =====================================================================
    # §9  ncd_dormance (:878-915)  DO j=2,nvm IF(ncdgdd_temp(j)/=undef).
    # =====================================================================
    ncd_cols = [ncd_dormance[:, j] for j in range(NVM)]
    for j in range(1, NVM):
        if ncdgdd_temp[j] != undef:
            ncd = ncd_cols[j]
            wgi_j = when_growthinit[:, j]
            # :886-890  WHERE(gdd_init_date(:,1)==julian_diff) ncd = zero.
            ncd = jnp.where(gid0_eq_jdiff, zero, ncd)
            # :896-900  WHERE(when_growthinit==0) ncd = undef.
            ncd = jnp.where(wgi_j == zero, undef, ncd)
            # :906-911  WHERE(ncd/=undef .AND. t2m_daily<=ncdgdd_temp(j)+ZC)
            #           ncd = MIN(ncd+dt, ncd_max).
            thr = ncdgdd_temp[j] + C.ZERO_CELSIUS
            cond_upd = (ncd != undef) & (t2m_daily <= thr)
            ncd = jnp.where(
                cond_upd, jnp.minimum(ncd + dt, ncd_max), ncd
            )
            ncd_cols[j] = ncd
    ncd_dormance = jnp.stack(ncd_cols, axis=1)

    # =====================================================================
    # §10  ngd_minus5 (:930-957)  DO j=2,nvm — no per-PFT gate.
    # =====================================================================
    ngd_cols = [ngd_minus5[:, j] for j in range(NVM)]
    for j in range(1, NVM):
        ngd = ngd_cols[j]
        # :937-939  WHERE(gdd_init_date(:,1)==julian_diff) ngd = zero.
        ngd = jnp.where(gid0_eq_jdiff, zero, ngd)
        # :945-947  WHERE(t2m_daily>(ZC-gdd_threshold)) ngd += dt.
        ngd = jnp.where(t2m_warm_m5, ngd + dt, ngd)
        # :949  ngd *= (tau_ngd-dt)/tau_ngd  (unconditional).
        ngd = ngd * (C.TAU_NGD - dt) / C.TAU_NGD
        ngd_cols[j] = ngd
    ngd_minus5 = jnp.stack(ngd_cols, axis=1)
    # :953-957  DO j=2,nvm WHERE(ABS(ngd_minus5(:,j))<EPSILON) -> zero.
    mask = jnp.abs(ngd_minus5) < eps
    ngd_minus5 = jnp.where(mask & pft_ge1, zero, ngd_minus5)

    # =====================================================================
    # §11  hum_min_dormance + time_hum_min (:978-1017)
    #      DO j=2,nvm IF(hum_min_time(j)/=undef).
    # =====================================================================
    thm_cols = [time_hum_min[:, j] for j in range(NVM)]
    hmd_cols = [hum_min_dormance[:, j] for j in range(NVM)]
    for j in range(1, NVM):
        if hum_min_time[j] != undef:
            thm = thm_cols[j]
            hmd = hmd_cols[j]
            wgi_j = when_growthinit[:, j]
            mam_j = moiavail_month[:, j]
            # :986-991  WHERE(when_growthinit==0) thm=zero; hmd=moiavail_month.
            init_dorm = wgi_j == zero
            thm = jnp.where(init_dorm, zero, thm)
            hmd = jnp.where(init_dorm, mam_j, hmd)
            # :999-1003  WHERE(hmd/=undef) thm += dt.
            thm = jnp.where(hmd != undef, thm + dt, thm)
            # :1007-1013  WHERE(hmd/=undef .AND. moiavail_month<=hmd)
            #             hmd=moiavail_month; thm=zero.
            min_reached = (hmd != undef) & (mam_j <= hmd)
            hmd = jnp.where(min_reached, mam_j, hmd)
            thm = jnp.where(min_reached, zero, thm)
            thm_cols[j] = thm
            hmd_cols[j] = hmd
    time_hum_min = jnp.stack(thm_cols, axis=1)
    hum_min_dormance = jnp.stack(hmd_cols, axis=1)

    # =====================================================================
    # §12  long-term NPP relaxation (:1043-1051)
    # =====================================================================
    npp_longterm = (
        npp_longterm * (tau_longterm - dt)
        + (npp_daily * C.ONE_YEAR) * dt
    ) / tau_longterm
    # :1047-1051  DO j=2,nvm WHERE(ABS(npp_longterm(:,j))<EPSILON) -> zero.
    mask = jnp.abs(npp_longterm) < eps
    npp_longterm = jnp.where(mask & pft_ge1, zero, npp_longterm)

    # =====================================================================
    # §13  long-term turnover relaxation (:1062-1070)
    # =====================================================================
    turnover_longterm = (
        turnover_longterm * (tau_longterm - dt)
        + (turnover_daily * C.ONE_YEAR) * dt
    ) / tau_longterm
    # :1066-1070  DO j=2,nvm WHERE(ABS(turnover_longterm(:,j,:,:))<EPSILON)
    #             -> zero.  PFT axis is axis 1; PFT>=1 masked.
    mask = jnp.abs(turnover_longterm) < eps
    pft_ge1_4d = pft_ge1[:, :, None, None]            # (1,nvm,1,1)
    turnover_longterm = jnp.where(
        mask & pft_ge1_4d, zero, turnover_longterm
    )

    # =====================================================================
    # §14  weekly GPP (:1085-1100)
    # =====================================================================
    # :1085-1094  WHERE(veget_cov_max>zero) relax ELSEWHERE zero.
    gpp_week = jnp.where(
        veget_cov_max > zero,
        (gpp_week * (C.TAU_GPP_WEEK - dt) + gpp_daily * dt) / C.TAU_GPP_WEEK,
        zero,
    )
    # :1096-1100  DO j=2,nvm WHERE(ABS(gpp_week(:,j))<EPSILON) -> zero.
    mask = jnp.abs(gpp_week) < eps
    gpp_week = jnp.where(mask & pft_ge1, zero, gpp_week)

    # =====================================================================
    # §15  max/min moisture availability (:1115-1121)
    # =====================================================================
    maxmoiavail_thisyear = jnp.where(
        moiavail_daily > maxmoiavail_thisyear, moiavail_daily,
        maxmoiavail_thisyear,
    )
    minmoiavail_thisyear = jnp.where(
        moiavail_daily < minmoiavail_thisyear, moiavail_daily,
        minmoiavail_thisyear,
    )

    # =====================================================================
    # §16  annual max weekly GPP (:1129-1131)
    # =====================================================================
    maxgppweek_thisyear = jnp.where(
        gpp_week > maxgppweek_thisyear, gpp_week, maxgppweek_thisyear
    )

    # =====================================================================
    # §17  annual GDD0 (:1140-1142)
    # =====================================================================
    gdd0_thisyear = jnp.where(
        t2m_warm0, gdd0_thisyear + dt * (t2m_daily - C.ZERO_CELSIUS),
        gdd0_thisyear,
    )

    # =====================================================================
    # §18  annual precipitation (:1149)
    # =====================================================================
    precip_thisyear = precip_thisyear + dt * precip_daily

    # =====================================================================
    # §19  annual max leaf mass + max fractional plant cover (:1161-1257).
    #      D2-static dispatch on ok_stomate / ok_dgvm. The witnessed
    #      deployment is ok_stomate=1, ok_dgvm=0 -> the §19.3 arm.
    # =====================================================================
    # :1161-1170  IF(ok_dgvm) fracnat — only computed under DGVM. Skipped
    # under ok_dgvm=0; fracnat is used only inside the §19.2 DGVM arm.
    if ok_dgvm_i:
        fracnat = jnp.full((npts,), C.UN)
        for j in range(1, NVM):                           # :1164-1168
            if not C.NATURAL[j]:
                fracnat = fracnat - veget_cov_max[:, j]
    if ok_stomate_i:
        if ok_dgvm_i:
            # :1187-1231  §19.2 — DGVM+STOMATE arm (per-PFT static unroll).
            mfl_cols = [maxfpc_lastyear[:, j] for j in range(NVM)]
            mft_cols = [maxfpc_thisyear[:, j] for j in range(NVM)]
            lmt_cols = [lm_thisyearmax[:, j] for j in range(NVM)]
            for j in range(1, NVM):
                # :1199-1207  IF(natural(j)) maxfpc update.
                if C.NATURAL[j]:
                    inv_tau = C.ONE_YEAR / C.LEAFLIFE_TAB[j]
                    mfl = mfl_cols[j]
                    cond = (fracnat > C.MIN_STOMATE) & (
                        biomass[:, j, C.ILEAF, C.ICARBON]
                        > lm_lastyearmax[:, j] * 0.75
                    )
                    mfl = jnp.where(
                        cond,
                        (mfl * (inv_tau - dt)
                         + veget_cov[:, j] / fracnat * dt) / inv_tau,
                        mfl,
                    )
                    mfl_cols[j] = mfl
                    mft_cols[j] = mfl                       # :1205
                # :1222-1229  lm_thisyearmax update.
                inv_tau = C.ONE_YEAR / C.LEAFLIFE_TAB[j]
                lmt = lmt_cols[j]
                bm_leaf = biomass[:, j, C.ILEAF, C.ICARBON]
                upd = jnp.where(
                    bm_leaf > lmt * 0.75,
                    (lmt * (inv_tau - dt) + bm_leaf * dt) / inv_tau,
                    lmt,
                )
                lmt = jnp.where(lmt > C.MIN_STOMATE, upd, bm_leaf)
                lmt_cols[j] = lmt
            maxfpc_lastyear = jnp.stack(mfl_cols, axis=1)
            maxfpc_thisyear = jnp.stack(mft_cols, axis=1)
            lm_thisyearmax = jnp.stack(lmt_cols, axis=1)
        else:
            # :1239-1243  §19.3 — STOMATE-only arm (witnessed deployment).
            #             DO j=2,nvm WHERE(biomass>lm_thisyearmax) lm=biomass.
            bm_leaf = biomass[:, :, C.ILEAF, C.ICARBON]      # (npts,nvm)
            upd_lm = (bm_leaf > lm_thisyearmax) & pft_ge1
            lm_thisyearmax = jnp.where(upd_lm, bm_leaf, lm_thisyearmax)
    else:
        # :1253-1255  §19.4 — STOMATE-off arm: lm = lai_max(j)/sla(j).
        lm_cols = [lm_thisyearmax[:, j] for j in range(NVM)]
        for j in range(1, NVM):
            lm_cols[j] = jnp.full((npts,), C.LAI_MAX[j] / C.SLA[j])
        lm_thisyearmax = jnp.stack(lm_cols, axis=1)

    # =====================================================================
    # §20  annual max fractional plant cover (:1265-1267)
    # =====================================================================
    maxfpc_thisyear = jnp.where(
        veget_cov > maxfpc_thisyear, veget_cov, maxfpc_thisyear
    )

    # =====================================================================
    # §21  year-end rollover (:1277-1379)  IF(LastTsYear).
    #      D2 traced mode dispatch — lax.cond on `last_ts_year`.
    # =====================================================================
    def _year_end(state):
        (maxmoiavail_lastyear, maxmoiavail_thisyear,
         minmoiavail_lastyear, minmoiavail_thisyear,
         maxgppweek_lastyear, maxgppweek_thisyear,
         gdd0_lastyear, gdd0_thisyear, precip_lastyear, precip_thisyear,
         lm_lastyearmax, lm_thisyearmax, maxfpc_lastyear, maxfpc_thisyear,
         Tseason, Tseason_tmp, Tseason_length,
         Tmin_spring_time, onset_date) = state
        tc = C.TAU_CLIMATOLOGY
        # :1294-1296  climatology relaxations.
        maxmoiavail_lastyear = (
            maxmoiavail_lastyear * (tc - 1.0) + maxmoiavail_thisyear
        ) / tc
        minmoiavail_lastyear = (
            minmoiavail_lastyear * (tc - 1.0) + minmoiavail_thisyear
        ) / tc
        maxgppweek_lastyear = (
            maxgppweek_lastyear * (tc - 1.0) + maxgppweek_thisyear
        ) / tc
        # :1301-1307  copy this -> last.
        gdd0_lastyear = gdd0_thisyear
        precip_lastyear = precip_thisyear
        lm_lastyearmax = lm_thisyearmax
        maxfpc_lastyear = maxfpc_thisyear
        # :1310-1313  Tseason = Tseason_tmp / Tseason_length where length>eps.
        Tseason = jnp.where(
            Tseason_length > C.MIN_SECHIBA,
            Tseason_tmp / jnp.where(
                Tseason_length > C.MIN_SECHIBA, Tseason_length, 1.0
            ),
            zero,
        )
        # :1321-1337  reset "this year" variables.
        maxmoiavail_thisyear = jnp.zeros_like(maxmoiavail_thisyear)
        minmoiavail_thisyear = jnp.full_like(
            minmoiavail_thisyear, C.LARGE_VALUE
        )
        maxgppweek_thisyear = jnp.zeros_like(maxgppweek_thisyear)
        gdd0_thisyear = jnp.zeros_like(gdd0_thisyear)
        precip_thisyear = jnp.zeros_like(precip_thisyear)
        lm_thisyearmax = jnp.zeros_like(lm_thisyearmax)
        maxfpc_thisyear = jnp.zeros_like(maxfpc_thisyear)
        Tseason_tmp = jnp.zeros_like(Tseason_tmp)
        Tseason_length = jnp.zeros_like(Tseason_length)
        Tmin_spring_time = jnp.zeros_like(Tmin_spring_time)
        onset_date = jnp.zeros_like(onset_date)
        # :1349-1353  DO j=2,nvm IF(.NOT.natural(j)) maxfpc_lastyear(:,j)=0.
        not_nat = jnp.asarray(
            [(j >= 1) and (not C.NATURAL[j]) for j in range(NVM)], dtype=bool
        )[None, :]
        maxfpc_lastyear = jnp.where(not_nat, zero, maxfpc_lastyear)
        # :1366-1377  sumfpc scaling block is fully commented out — no op.
        return (maxmoiavail_lastyear, maxmoiavail_thisyear,
                minmoiavail_lastyear, minmoiavail_thisyear,
                maxgppweek_lastyear, maxgppweek_thisyear,
                gdd0_lastyear, gdd0_thisyear, precip_lastyear, precip_thisyear,
                lm_lastyearmax, lm_thisyearmax, maxfpc_lastyear,
                maxfpc_thisyear, Tseason, Tseason_tmp, Tseason_length,
                Tmin_spring_time, onset_date)

    def _no_year_end(state):
        return state

    _state = (maxmoiavail_lastyear, maxmoiavail_thisyear,
              minmoiavail_lastyear, minmoiavail_thisyear,
              maxgppweek_lastyear, maxgppweek_thisyear,
              gdd0_lastyear, gdd0_thisyear, precip_lastyear, precip_thisyear,
              lm_lastyearmax, lm_thisyearmax, maxfpc_lastyear, maxfpc_thisyear,
              Tseason, Tseason_tmp, Tseason_length,
              Tmin_spring_time, onset_date)
    last_ts = jnp.asarray(last_ts_year) != 0
    (maxmoiavail_lastyear, maxmoiavail_thisyear,
     minmoiavail_lastyear, minmoiavail_thisyear,
     maxgppweek_lastyear, maxgppweek_thisyear,
     gdd0_lastyear, gdd0_thisyear, precip_lastyear, precip_thisyear,
     lm_lastyearmax, lm_thisyearmax, maxfpc_lastyear, maxfpc_thisyear,
     Tseason, Tseason_tmp, Tseason_length,
     Tmin_spring_time, onset_date) = jax.lax.cond(
        last_ts, _year_end, _no_year_end, _state
    )

    # =====================================================================
    # §22  herbivore activity (:1395-1474)  DO j=2,nvm IF(natural(j)).
    # =====================================================================
    # :1395-1397  zero-init the three local PFT arrays.
    nlflong_cols = [jnp.zeros((npts,)) for _ in range(NVM)]
    weighttot_cols = [jnp.zeros((npts,)) for _ in range(NVM)]
    green_age_cols = [jnp.zeros((npts,)) for _ in range(NVM)]
    # :1399-1433  per-PFT weighttot / nlflong / green_age (static gate).
    for j in range(1, NVM):
        if C.NATURAL[j]:
            weighttot_cols[j] = lm_lastyearmax[:, j]            # :1405
            nlflong_cols[j] = npp_longterm[:, j] * C.LEAF_FRAC_HVC  # :1412
            # :1425-1429  IF(pheno_model(j)=='none') green_age_ever ELSE _dec.
            if C.PHENO_MODEL[j] == "none":
                green_age_cols[j] = C.GREEN_AGE_EVER * lm_lastyearmax[:, j]
            else:
                green_age_cols[j] = C.GREEN_AGE_DEC * lm_lastyearmax[:, j]
    weighttot = jnp.stack(weighttot_cols, axis=1)
    nlflong_nat = jnp.stack(nlflong_cols, axis=1)
    green_age = jnp.stack(green_age_cols, axis=1)
    # :1435-1439  WHERE(weighttot>min_sechiba) green_age/=weighttot ELSE un.
    green_age = jnp.where(
        weighttot > C.MIN_SECHIBA,
        green_age / jnp.where(weighttot > C.MIN_SECHIBA, weighttot, 1.0),
        C.UN,
    )
    # :1456-1474  per-PFT herbivores (static gate on natural(j)).
    herb_cols = []
    for j in range(NVM):
        if j >= 1 and C.NATURAL[j]:
            nlf_j = nlflong_nat[:, j]
            # :1460-1465  WHERE(nlflong_nat>zero) consumption + herbivores
            #             ELSEWHERE herbivores = 100000.
            consumption = C.HVC1 * jnp.where(
                nlf_j > zero, nlf_j, 1.0
            ) ** C.HVC2
            herb_j = jnp.where(
                nlf_j > zero,
                C.ONE_YEAR * green_age[:, j] * nlf_j
                / jnp.where(consumption != zero, consumption, 1.0),
                100000.0,
            )
        else:
            # :1469  herbivores(:,j) = 100000.  (non-natural or PFT 0)
            herb_j = jnp.full((npts,), 100000.0)
        herb_cols.append(herb_j)
    herbivores = jnp.stack(herb_cols, axis=1)
    # :1474  herbivores(:,ibare_sechiba) = zero.  ibare_sechiba -> PFT 0.
    herbivores = herbivores.at[:, C.IBARE_SECHIBA].set(zero)

    # =====================================================================
    # F5 fused multi-output anatomy — build the Outputs pytree (one trace).
    # =====================================================================
    return Outputs(
        tau_longterm=tau_longterm,
        t2m_longterm=t2m_longterm,
        t2m_month=t2m_month,
        t2m_week=t2m_week,
        Tseason=Tseason,
        Tseason_tmp=Tseason_tmp,
        Tseason_length=Tseason_length,
        gdd0_lastyear=gdd0_lastyear,
        gdd0_thisyear=gdd0_thisyear,
        precip_lastyear=precip_lastyear,
        precip_thisyear=precip_thisyear,
        moiavail_month=moiavail_month,
        moiavail_week=moiavail_week,
        maxmoiavail_lastyear=maxmoiavail_lastyear,
        maxmoiavail_thisyear=maxmoiavail_thisyear,
        minmoiavail_lastyear=minmoiavail_lastyear,
        minmoiavail_thisyear=minmoiavail_thisyear,
        maxgppweek_lastyear=maxgppweek_lastyear,
        maxgppweek_thisyear=maxgppweek_thisyear,
        lm_lastyearmax=lm_lastyearmax,
        lm_thisyearmax=lm_thisyearmax,
        maxfpc_lastyear=maxfpc_lastyear,
        maxfpc_thisyear=maxfpc_thisyear,
        npp_longterm=npp_longterm,
        gpp_week=gpp_week,
        gdd_m5_dormance=gdd_m5_dormance,
        gdd_midwinter=gdd_midwinter,
        ncd_dormance=ncd_dormance,
        ngd_minus5=ngd_minus5,
        time_hum_min=time_hum_min,
        hum_min_dormance=hum_min_dormance,
        gdd_from_growthinit=gdd_from_growthinit,
        gdd_init_date=gdd_init_date,
        Tmin_spring_time=Tmin_spring_time,
        onset_date=onset_date,
        herbivores=herbivores,
        tsoil_month=tsoil_month,
        soilhum_month=soilhum_month,
        turnover_longterm=turnover_longterm,
    )


# --- JIT wrapper — static_argnames covers the trace token + the 2 static mode
#     flags (ok_stomate, ok_dgvm). `last_ts_year` is TRACED (lax.cond inside the
#     body); not a static arg. ---
JITTED_OP = jax.jit(
    season,
    static_argnames=("probe_id", "ok_stomate_i", "ok_dgvm_i"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (numpy ndarrays + scalars) into the JAX `Inputs`.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is fixed by the port table: float64 for value ports, bool for
    `begin_leaves`.
    """
    def f64(name):
        return jnp.asarray(getattr(draw, name), dtype=jnp.float64)

    kw = {name: f64(name) for name in (
        "veget_cov", "veget_cov_max", "moiavail_daily", "t2m_daily",
        "tsoil_daily", "soilhum_daily", "lalo", "precip_daily", "npp_daily",
        "biomass", "turnover_daily", "gpp_daily", "when_growthinit",
        "maxmoiavail_lastyear", "maxmoiavail_thisyear",
        "minmoiavail_lastyear", "minmoiavail_thisyear",
        "maxgppweek_lastyear", "maxgppweek_thisyear",
        "gdd0_lastyear", "gdd0_thisyear", "precip_lastyear", "precip_thisyear",
        "lm_lastyearmax", "lm_thisyearmax", "maxfpc_lastyear", "maxfpc_thisyear",
        "moiavail_month", "moiavail_week", "t2m_longterm", "t2m_month",
        "t2m_week", "tsoil_month", "soilhum_month", "npp_longterm",
        "turnover_longterm", "gpp_week", "gdd_m5_dormance", "gdd_midwinter",
        "ncd_dormance", "ngd_minus5", "time_hum_min", "hum_min_dormance",
        "gdd_init_date", "gdd_from_growthinit", "Tseason", "Tseason_length",
        "Tseason_tmp", "Tmin_spring_time", "onset_date",
    )}
    kw["begin_leaves"] = jnp.asarray(draw.begin_leaves, dtype=bool)
    kw["dt"] = jnp.asarray(float(draw.dt), dtype=jnp.float64)
    kw["tau_longterm"] = jnp.asarray(float(draw.tau_longterm), dtype=jnp.float64)
    kw["julian_diff"] = jnp.asarray(float(draw.julian_diff), dtype=jnp.float64)
    return Inputs(**kw)


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs
# the JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts),
                       mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        last_ts_year=jnp.asarray(1 if draw.last_ts_year else 0),
        probe_id=draw.probe_id,
        ok_stomate_i=Closures.OK_STOMATE_DEFAULT,
        ok_dgvm_i=Closures.OK_DGVM_DEFAULT,
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
