"""JAX candidate re-implementation of ORCHIDEE `SUBROUTINE phenology`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../phenology/jax_op.py on the
`main` branch). The numerical body (driver + six per-branch onset helpers)
is unchanged; the framework `run` shim at the bottom is the only addition.
`OUTPUT_PORTS` is lifted here from the original `alignment_run.py` so the
port list lives next to the op rather than in a harness.

Operator-target
---------------
`SUBROUTINE phenology` @ `src_stomate/stomate_phenology.f90:169-558`
(driver) + 6 per-branch onset helpers (`pheno_hum`, `pheno_moi`,
`pheno_humgdd`, `pheno_moigdd`, `pheno_ncdgdd`, `pheno_ngd`)
@ ORCHIDEE source-of-record, anyearth monorepo HEAD
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: phenology = D3 ∘ D1 ∘ A5
- D3  : per-PFT `SELECT CASE (pheno_model(j))` is a 7-way enum dispatch.
        `pheno_model` is a Closures-pinned compile-time table; the
        per-PFT loop is statically unrolled and each iteration's onset
        helper is selected at trace time by a Python `if`.
- D1  : per-cell field-valued predicates (`PFTpresent`, `allow_initpheno`,
        `begin_leaves`, biomass thresholds, …) realised as `jnp.where`
        masked updates over the `npts` axis.
- A5  : per-PFT pointwise per-cell arithmetic, broadcast `jnp` arithmetic
        over the cell axis.
- The §4-preamble LastTsYear evergreen-recovery block adds a D2 scalar
  whole-block gate over the same D1/A5 structure.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM=13`.
- `nleafages` : pinned — `Closures.NLEAFAGES=4`.
- `nparts`    : pinned — `Closures.NPARTS=8`.
- `nelements` : pinned — `Closures.NELEMENTS=1`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_phenology import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 6 INTENT(inout) ports re-emitted + 1 INTENT(out)
# port `begin_leaves`. Vendored from the original `alignment_run.py`
# `OUTPUT_PORTS` constant so the port list lives next to the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "gdd_midwinter", "biomass", "leaf_frac", "leaf_age",
    "when_growthinit", "co2_to_bm", "begin_leaves",
)


# =============================================================================
# Closures classvar  (locality.md §3.2 / §6.1 — compile-time class-attribute
# bake; Pattern A). Per-row source provenance in writing-jax response.md §3.
# =============================================================================
class Closures:
    """Module-scope numeric closure the source body reads from sibling
    Fortran modules, lowered as a Python class-attribute structure.
    """

    # --- physical-semantic shape axes (pinned) -------------------------------
    NVM: ClassVar[int] = 13         # PFT count        - pft_parameters_var.f90:37
    NPARTS: ClassVar[int] = 8       # biomass parts    - constantes_var.f90:161
    NELEMENTS: ClassVar[int] = 1    # carbon element   - constantes_var.f90:185
    NLEAFAGES: ClassVar[int] = 4    # leaf-age classes - constantes_var.f90:150

    # --- index-base constants (Fortran 1-based -> Python 0-based) ------------
    ILEAF: ClassVar[int] = 0        # Fortran ileaf=1     constantes_var.f90:153
    IROOT: ClassVar[int] = 5        # Fortran iroot=6     constantes_var.f90:158
    ICARBRES: ClassVar[int] = 7     # Fortran icarbres=8  constantes_var.f90:160
    ICARBON: ClassVar[int] = 0      # Fortran icarbon=1   constantes_var.f90:186

    # --- scalar physics constants (constantes_var.f90 literals) -------------
    UNDEF: ClassVar[float] = -9999.0          # constantes_var.f90:125
    MIN_SECHIBA: ClassVar[float] = 1.0e-8     # constantes_var.f90:127
    ZERO_CELSIUS: ClassVar[float] = 273.15    # constantes_var.f90:236
    MIN_GROWTHINIT_TIME: ClassVar[float] = 300.0   # constantes_var.f90:999
    MOIAVAIL_ALWAYS_TREE: ClassVar[float] = 1.0    # constantes_var.f90:1001
    MOIAVAIL_ALWAYS_GRASS: ClassVar[float] = 0.6   # constantes_var.f90:1004
    T_ALWAYS_ADD: ClassVar[float] = 10.0           # constantes_var.f90:1009
    GDDNCD_REF: ClassVar[float] = 603.0            # constantes_var.f90:1014
    GDDNCD_CURVE: ClassVar[float] = 0.0091         # constantes_var.f90:1016
    GDDNCD_OFFSET: ClassVar[float] = 64.0          # constantes_var.f90:1018

    # --- PFT-table closures (13-PFT; values read off probe_phenology.F90
    #     MODULE pft_parameters; constantes_mtc.f90 via pft_to_mtc identity).
    # pheno_model_mtc  (constantes_mtc.f90:79-82)
    PHENO_MODEL: ClassVar[tuple[str, ...]] = (
        "none", "none", "moi", "none", "none",
        "ncdgdd", "none", "ncdgdd", "ngd", "moigdd",
        "moigdd", "moigdd", "moigdd",
    )
    # is_tree = (leaf_tab_mtc <= 2)  (pft_parameters.f90:341-345)
    IS_TREE: ClassVar[tuple[bool, ...]] = (
        False, True, True, True, True, True, True,
        True, True, False, False, False, False,
    )
    # sla_mtc  (constantes_mtc.f90:126-128)
    SLA: ClassVar[tuple[float, ...]] = (
        1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2,
        2.6e-2, 9.26e-3, 2.6e-2, 1.9e-2, 2.6e-2,
        2.6e-2, 2.6e-2, 2.6e-2,
    )
    # lai_initmin: 0.3 (tree) / 0.1 (grass)  (stomate_data.f90:547-551)
    LAI_INITMIN: ClassVar[tuple[float, ...]] = (
        0.1, 0.3, 0.3, 0.3, 0.3, 0.3,
        0.3, 0.3, 0.3, 0.1, 0.1, 0.1, 0.1,
    )
    # always_init_mtc  (constantes_mtc.f90:636-638)
    ALWAYS_INIT: ClassVar[tuple[bool, ...]] = (
        True, True, True, True, True, True, True,
        True, True, True, False, True, True,
    )
    # hum_frac_mtc  (constantes_mtc.f90:545-547)
    HUM_FRAC: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, 0.5, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, 0.5, 0.5, 0.5, 0.5,
    )
    # hum_min_time_mtc  (constantes_mtc.f90:549-551)
    HUM_MIN_TIME: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, 50.0, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, 36.0, 35.0, 75.0, 75.0,
    )
    # pheno_gdd_crit(nvm,3): col1=c, col2=b, col3=a  (stomate_data.f90:148-150)
    PHENO_GDD_CRIT_C: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, 320.0, 400.0, 320.0, 700.0,
    )
    PHENO_GDD_CRIT_B: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, 6.25, 0.0, 6.25, 0.0,
    )
    PHENO_GDD_CRIT_A: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, 0.03125, 0.0, 0.0315, 0.0,
    )
    # pheno_moigdd_t_crit_mtc  (constantes_mtc.f90:533-535)
    PHENO_MOIGDD_T_CRIT: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, UNDEF, UNDEF, 22.0, UNDEF, UNDEF,
    )
    # ngd_crit_mtc  (constantes_mtc.f90:537-539)
    NGD_CRIT: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
        UNDEF, 17.0, UNDEF, UNDEF, UNDEF, UNDEF,
    )
    # ncdgdd_temp_mtc  (constantes_mtc.f90:541-543) — staged for audit parity;
    # the `pheno_ncdgdd` source body does NOT read it.
    NCDGDD_TEMP: ClassVar[tuple[float, ...]] = (
        UNDEF, UNDEF, UNDEF, UNDEF, UNDEF, 5.0, UNDEF,
        0.0, UNDEF, UNDEF, UNDEF, UNDEF, UNDEF,
    )


# =============================================================================
# Typed I/O — Inputs / Outputs pytree dataclasses.
# `gpp` and `senescence` are body-inactive INTENT(in) source ports DROPPED
# from `Inputs` (locality.md §4.1 aggressive-extraction default).
# =============================================================================
@dataclass(frozen=True)
class Inputs:
    """phenology input port surface (typed pytree)."""

    dt: jax.Array               # ()                                REAL
    PFTpresent: jax.Array       # (npts, nvm)              bool     LOGICAL
    veget_cov_max: jax.Array    # (npts, nvm)              float64
    t2m_longterm: jax.Array     # (npts,)                  float64
    t2m_month: jax.Array        # (npts,)                  float64
    t2m_week: jax.Array         # (npts,)                  float64
    maxmoiavail_lastyear: jax.Array   # (npts, nvm)        float64
    minmoiavail_lastyear: jax.Array   # (npts, nvm)        float64
    moiavail_month: jax.Array   # (npts, nvm)              float64
    moiavail_week: jax.Array    # (npts, nvm)              float64
    gdd_m5_dormance: jax.Array  # (npts, nvm)              float64
    gdd_midwinter: jax.Array    # (npts, nvm)   INOUT      float64
    ncd_dormance: jax.Array     # (npts, nvm)              float64
    ngd_minus5: jax.Array       # (npts, nvm)              float64
    time_hum_min: jax.Array     # (npts, nvm)              float64
    biomass: jax.Array          # (npts,nvm,nparts,nelements) INOUT  float64
    leaf_frac: jax.Array        # (npts, nvm, nleafages)   INOUT     float64
    leaf_age: jax.Array         # (npts, nvm, nleafages)   INOUT     float64
    when_growthinit: jax.Array  # (npts, nvm)   INOUT      float64
    co2_to_bm: jax.Array        # (npts, nvm)   INOUT      float64


@dataclass(frozen=True)
class Outputs:
    """phenology output port surface (typed pytree)."""

    gdd_midwinter: jax.Array    # (npts, nvm)              INOUT
    biomass: jax.Array          # (npts,nvm,nparts,nelements)  INOUT
    leaf_frac: jax.Array        # (npts, nvm, nleafages)   INOUT
    leaf_age: jax.Array         # (npts, nvm, nleafages)   INOUT
    when_growthinit: jax.Array  # (npts, nvm)              INOUT
    co2_to_bm: jax.Array        # (npts, nvm)              INOUT
    begin_leaves: jax.Array     # (npts, nvm)  bool        OUT


_INPUTS_FIELDS = tuple(f.name for f in dataclasses.fields(Inputs))
_OUTPUTS_FIELDS = tuple(f.name for f in dataclasses.fields(Outputs))

jax.tree_util.register_dataclass(
    Inputs, data_fields=list(_INPUTS_FIELDS), meta_fields=[])
jax.tree_util.register_dataclass(
    Outputs, data_fields=list(_OUTPUTS_FIELDS), meta_fields=[])


# =============================================================================
# Onset helpers — pheno_hum / pheno_moi / pheno_humgdd / pheno_moigdd /
# pheno_ncdgdd / pheno_ngd  (locality.md §5 — embedded as inner functions).
# =============================================================================
def _moiavail_always(j: int) -> float:
    """Critical monthly moisture availability for tree vs grass."""
    return (Closures.MOIAVAIL_ALWAYS_TREE if Closures.IS_TREE[j]
            else Closures.MOIAVAIL_ALWAYS_GRASS)


def _pheno_hum(j: int, inp: Inputs, allow_initpheno: jax.Array) -> jax.Array:
    """`SUBROUTINE pheno_hum` — `hum` onset model.
    Source: stomate_phenology.f90:617-757.
    """
    moiavail_always = _moiavail_always(j)
    mw = inp.moiavail_week[:, j]
    mm = inp.moiavail_month[:, j]
    availability_crit = (
        inp.minmoiavail_lastyear[:, j]
        + Closures.HUM_FRAC[j]
        * (inp.maxmoiavail_lastyear[:, j] - inp.minmoiavail_lastyear[:, j]))
    onset = ((mw >= availability_crit) & (mm < mw)) | (mm >= moiavail_always)
    return inp.PFTpresent[:, j] & allow_initpheno[:, j] & onset


def _pheno_moi(j: int, inp: Inputs, allow_initpheno: jax.Array) -> jax.Array:
    """`SUBROUTINE pheno_moi` — `moi` onset model.
    Source: stomate_phenology.f90:806-926.
    """
    moiavail_always = _moiavail_always(j)
    mw = inp.moiavail_week[:, j]
    mm = inp.moiavail_month[:, j]
    thm = inp.time_hum_min[:, j]
    onset = (((mw > mm) & (thm > Closures.HUM_MIN_TIME[j]))
             | (mm >= moiavail_always))
    return inp.PFTpresent[:, j] & allow_initpheno[:, j] & onset


def _pheno_humgdd(j: int, inp: Inputs, allow_initpheno: jax.Array,
                  t_always: float) -> jax.Array:
    """`SUBROUTINE pheno_humgdd` — `humgdd` onset model.
    Source: stomate_phenology.f90:997-1167.
    """
    moiavail_always = _moiavail_always(j)
    gdd = inp.gdd_m5_dormance[:, j]
    mw = inp.moiavail_week[:, j]
    mm = inp.moiavail_month[:, j]
    moiavail_crit = (
        inp.minmoiavail_lastyear[:, j]
        + Closures.HUM_FRAC[j]
        * (inp.maxmoiavail_lastyear[:, j] - inp.minmoiavail_lastyear[:, j]))
    tl = inp.t2m_longterm - Closures.ZERO_CELSIUS
    gdd_crit = (Closures.PHENO_GDD_CRIT_C[j]
                + tl * Closures.PHENO_GDD_CRIT_B[j]
                + tl * tl * Closures.PHENO_GDD_CRIT_A[j])
    tw = inp.t2m_week
    tm = inp.t2m_month
    onset = (
        (gdd >= gdd_crit)
        & ((tw > tm) | (tm > t_always))
        & (((mw >= moiavail_crit) & (mm < moiavail_crit))
           | (mm >= moiavail_always)))
    gdd_defined = gdd != Closures.UNDEF
    return inp.PFTpresent[:, j] & allow_initpheno[:, j] & gdd_defined & onset


def _pheno_moigdd(j: int, inp: Inputs, allow_initpheno: jax.Array,
                  t_always: float) -> jax.Array:
    """`SUBROUTINE pheno_moigdd` — `moigdd` onset model.
    Source: stomate_phenology.f90:1232-1389.
    """
    gdd = inp.gdd_m5_dormance[:, j]
    thm = inp.time_hum_min[:, j]
    mw = inp.moiavail_week[:, j]
    mm = inp.moiavail_month[:, j]
    moiavail_always = _moiavail_always(j)
    tl = inp.t2m_longterm - Closures.ZERO_CELSIUS
    gdd_crit = (Closures.PHENO_GDD_CRIT_C[j]
                + tl * Closures.PHENO_GDD_CRIT_B[j]
                + tl * tl * Closures.PHENO_GDD_CRIT_A[j])
    tw = inp.t2m_week
    tm = inp.t2m_month
    t_crit = Closures.PHENO_MOIGDD_T_CRIT[j]
    onset = (
        (gdd >= gdd_crit)
        & ((tw > tm) | (tm > t_always))
        & (((thm > Closures.HUM_MIN_TIME[j]) & (mw > mm))
           | (mm >= moiavail_always))
        & ((t_crit == Closures.UNDEF)
           | (tm > (Closures.ZERO_CELSIUS + t_crit))))
    gdd_defined = gdd != Closures.UNDEF
    return inp.PFTpresent[:, j] & allow_initpheno[:, j] & gdd_defined & onset


def _pheno_ncdgdd(j: int, inp: Inputs, allow_initpheno: jax.Array,
                  gdd_midwinter_col: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`SUBROUTINE pheno_ncdgdd` — `ncdgdd` onset model.
    Source: stomate_phenology.f90:1467-1562. Mutates `gdd_midwinter(i,j)`.
    Returns (begin_leaves(:,j), gdd_midwinter(:,j)).
    """
    ncd = inp.ncd_dormance[:, j]
    gddmw = gdd_midwinter_col
    tm = inp.t2m_month
    tw = inp.t2m_week
    gdd_min = (Closures.GDDNCD_REF
               / jnp.exp(Closures.GDDNCD_CURVE * ncd)
               - Closures.GDDNCD_OFFSET)
    onset_raw = (gddmw >= gdd_min) & (tw > tm)
    gate = (inp.PFTpresent[:, j] & allow_initpheno[:, j]
            & (gddmw != Closures.UNDEF) & (ncd != Closures.UNDEF))
    begin = gate & onset_raw
    new_gddmw = jnp.where(begin, Closures.UNDEF, gddmw)
    return begin, new_gddmw


def _pheno_ngd(j: int, inp: Inputs, allow_initpheno: jax.Array) -> jax.Array:
    """`SUBROUTINE pheno_ngd` — `ngd` onset model.
    Source: stomate_phenology.f90:1615-1697.
    """
    ngd = inp.ngd_minus5[:, j]
    tm = inp.t2m_month
    tw = inp.t2m_week
    onset = (ngd >= Closures.NGD_CRIT[j]) & (tw > tm)
    return inp.PFTpresent[:, j] & allow_initpheno[:, j] & onset


# =============================================================================
# Driver — SUBROUTINE phenology  (stomate_phenology.f90:169-558)
# =============================================================================
def phenology(inputs: Inputs, **params) -> Outputs:
    """JAX candidate for ORCHIDEE `SUBROUTINE phenology`.

    Canonical signature `def phenology(inputs: Inputs, **params) -> Outputs`.
    `**params` admits a trace-only `probe_id` key (consumed only as a JIT
    trace label) and `last_ts_year_int` (the source `LastTsYear` flag).

    `last_ts_year_int` — the source `LastTsYear` flag. The body's
    §4-preamble evergreen-recovery block (`:435-447`) is guarded by
    `IF ( LastTsYear ) THEN`. Encoded `mode_param` (static `**params`
    keyword): one JIT trace per value.
    """
    _ = params.get("probe_id")            # trace-only label
    last_ts_year = int(params.get("last_ts_year_int", 0)) != 0

    NVM = Closures.NVM
    ILEAF, IROOT, ICARBRES, ICARBON = (
        Closures.ILEAF, Closures.IROOT, Closures.ICARBRES, Closures.ICARBON)

    dt = inputs.dt
    npts = inputs.PFTpresent.shape[0]

    # INOUT ports threaded as immutable working arrays.
    gdd_midwinter = inputs.gdd_midwinter
    biomass = inputs.biomass
    leaf_frac = inputs.leaf_frac
    leaf_age = inputs.leaf_age
    when_growthinit = inputs.when_growthinit
    co2_to_bm = inputs.co2_to_bm

    # -------------------------------------------------------------------------
    # §2.1  allow_initpheno  (driver :309-318)
    # -------------------------------------------------------------------------
    allow_initpheno = when_growthinit > Closures.MIN_GROWTHINIT_TIME
    pft0_false = jnp.zeros((npts, 1), dtype=bool)
    allow_initpheno = jnp.concatenate(
        [pft0_false, allow_initpheno[:, 1:]], axis=1)

    # -------------------------------------------------------------------------
    # §2.2  when_growthinit(:,:) = when_growthinit(:,:) + dt   (driver :335)
    # -------------------------------------------------------------------------
    when_growthinit = when_growthinit + dt

    # -------------------------------------------------------------------------
    # §3  Leaf onset  (driver :344-414)
    # -------------------------------------------------------------------------
    t_always = Closures.ZERO_CELSIUS + Closures.T_ALWAYS_ADD
    begin_cols: list[jax.Array] = [
        jnp.zeros(npts, dtype=bool)]      # :345 PFT-0 column stays .FALSE.

    for j in range(1, NVM):
        model = Closures.PHENO_MODEL[j]
        if model == "hum":
            begin_j = _pheno_hum(j, inputs, allow_initpheno)
        elif model == "moi":
            begin_j = _pheno_moi(j, inputs, allow_initpheno)
        elif model == "ncdgdd":
            begin_j, new_gddmw_j = _pheno_ncdgdd(
                j, inputs, allow_initpheno, gdd_midwinter[:, j])
            gdd_midwinter = gdd_midwinter.at[:, j].set(new_gddmw_j)
        elif model == "ngd":
            begin_j = _pheno_ngd(j, inputs, allow_initpheno)
        elif model == "humgdd":
            begin_j = _pheno_humgdd(j, inputs, allow_initpheno, t_always)
        elif model == "moigdd":
            begin_j = _pheno_moigdd(j, inputs, allow_initpheno, t_always)
        elif model == "none":
            begin_j = jnp.zeros(npts, dtype=bool)
        else:
            raise ValueError(f"phenology: unknown pheno_model {model!r}")
        begin_cols.append(begin_j)
    begin_leaves = jnp.stack(begin_cols, axis=1)    # (npts, nvm)

    # -------------------------------------------------------------------------
    # §4-preamble  LastTsYear evergreen-recovery block  (driver :435-447)
    # -------------------------------------------------------------------------
    if last_ts_year:
        for j in range(1, NVM):
            if not (Closures.ALWAYS_INIT[j]
                    and Closures.PHENO_MODEL[j] == "none"):
                continue
            lm_min_j = Closures.LAI_INITMIN[j] / Closures.SLA[j]
            leaf_bm = biomass[:, j, ILEAF, ICARBON]
            fire = ((inputs.veget_cov_max[:, j] > Closures.MIN_SECHIBA)
                    & (leaf_bm < Closures.MIN_SECHIBA))
            root_bm = biomass[:, j, IROOT, ICARBON]
            biomass = biomass.at[:, j, ILEAF, ICARBON].set(
                jnp.where(fire, leaf_bm + lm_min_j, leaf_bm))
            biomass = biomass.at[:, j, IROOT, ICARBON].set(
                jnp.where(fire, root_bm + lm_min_j, root_bm))
            co2_to_bm = co2_to_bm.at[:, j].set(
                jnp.where(fire,
                          co2_to_bm[:, j] + (lm_min_j * 2.0) / dt,
                          co2_to_bm[:, j]))

    # -------------------------------------------------------------------------
    # §4  Leaf growth + biomass allocation when leaf biomass is low
    #   (driver :450-553)
    # -------------------------------------------------------------------------
    for j in range(1, NVM):
        begin_j = begin_leaves[:, j]
        lm_min_j = Closures.LAI_INITMIN[j] / Closures.SLA[j]

        leaf_bm = biomass[:, j, ILEAF, ICARBON]
        root_bm = biomass[:, j, IROOT, ICARBON]
        carbres_bm = biomass[:, j, ICARBRES, ICARBON]

        low_leaf = begin_j & (leaf_bm < lm_min_j)
        bm_wanted = 2.0 * lm_min_j
        ai_j = Closures.ALWAYS_INIT[j]
        take_atm = low_leaf & (carbres_bm < bm_wanted) if ai_j \
            else jnp.zeros(npts, dtype=bool)
        co2_to_bm = co2_to_bm.at[:, j].set(
            jnp.where(take_atm,
                      co2_to_bm[:, j] + (bm_wanted - carbres_bm) / dt,
                      co2_to_bm[:, j]))
        carbres_bm = jnp.where(take_atm, bm_wanted, carbres_bm)
        bm_use = jnp.minimum(carbres_bm, bm_wanted)
        leaf_bm = jnp.where(low_leaf, leaf_bm + bm_use / 2.0, leaf_bm)
        root_bm = jnp.where(low_leaf, root_bm + bm_use / 2.0, root_bm)
        carbres_bm = jnp.where(low_leaf, carbres_bm - bm_use, carbres_bm)
        biomass = biomass.at[:, j, ILEAF, ICARBON].set(leaf_bm)
        biomass = biomass.at[:, j, IROOT, ICARBON].set(root_bm)
        biomass = biomass.at[:, j, ICARBRES, ICARBON].set(carbres_bm)
        age_reset = low_leaf
        when_growthinit = when_growthinit.at[:, j].set(
            jnp.where(begin_j, 0.0, when_growthinit[:, j]))

        lf0 = leaf_frac[:, j, 0]
        leaf_frac = leaf_frac.at[:, j, 0].set(
            jnp.where(age_reset, 1.0, lf0))
        for m in range(1, Closures.NLEAFAGES):
            lfm = leaf_frac[:, j, m]
            leaf_frac = leaf_frac.at[:, j, m].set(
                jnp.where(age_reset, 0.0, lfm))
        for m in range(Closures.NLEAFAGES):
            lam = leaf_age[:, j, m]
            leaf_age = leaf_age.at[:, j, m].set(
                jnp.where(age_reset, 0.0, lam))

    return Outputs(
        gdd_midwinter=gdd_midwinter,
        biomass=biomass,
        leaf_frac=leaf_frac,
        leaf_age=leaf_age,
        when_growthinit=when_growthinit,
        co2_to_bm=co2_to_bm,
        begin_leaves=begin_leaves,
    )


# --- JIT wrapper — static_argnames covers the trace token + the 1 mode flag;
#     the flag genuinely changes graph structure (the LastTsYear scalar
#     whole-block gate is a Python `if`) -> static. ---
JITTED_OP = jax.jit(
    phenology,
    static_argnames=("probe_id", "last_ts_year_int"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is fixed by the port table: float64 for value ports, bool for
    `PFTpresent`.
    """
    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=bool),
        veget_cov_max=f64("veget_cov_max"),
        t2m_longterm=f64("t2m_longterm"),
        t2m_month=f64("t2m_month"),
        t2m_week=f64("t2m_week"),
        maxmoiavail_lastyear=f64("maxmoiavail_lastyear"),
        minmoiavail_lastyear=f64("minmoiavail_lastyear"),
        moiavail_month=f64("moiavail_month"),
        moiavail_week=f64("moiavail_week"),
        gdd_m5_dormance=f64("gdd_m5_dormance"),
        gdd_midwinter=f64("gdd_midwinter"),
        ncd_dormance=f64("ncd_dormance"),
        ngd_minus5=f64("ngd_minus5"),
        time_hum_min=f64("time_hum_min"),
        biomass=f64("biomass"),
        leaf_frac=f64("leaf_frac"),
        leaf_age=f64("leaf_age"),
        when_growthinit=f64("when_growthinit"),
        co2_to_bm=f64("co2_to_bm"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs
# the JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}.

    The probe emits `begin_leaves` as float64 0./1. tokens (MERGE at
    probe_phenology.F90:1408) for marker-section uniformity; this side
    casts the JAX bool output to float64 to match, so the per-port
    differential comparison sees the same dtype and value set.
    """
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        last_ts_year_int=int(draw.last_ts_year_int),
    )
    result: dict[str, Any] = {}
    for name in OUTPUT_PORTS:
        arr = np.asarray(getattr(out, name))
        if name == "begin_leaves":
            # probe emits 1./0. float64 (MERGE 1._r_std,0._r_std); JAX op
            # emits bool — cast for matching dtype on the comparison surface.
            arr = arr.astype(np.float64)
        result[name] = arr
    return result
