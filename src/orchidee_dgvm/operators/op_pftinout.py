"""JAX candidate re-implementation of ORCHIDEE `SUBROUTINE pftinout`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../pftinout/jax_op.py on the
`main` branch). The numerical body is unchanged; the framework `run` shim
at the bottom is the only addition. `OUTPUT_PORTS` is lifted here from the
original `alignment_run.py` so the port list lives next to the op rather than
in a harness.

Operator-target
---------------
`SUBROUTINE pftinout` @ `src_stomate/lpj_pftinout.f90:128-485`
@ ORCHIDEE source-of-record, anyearth monorepo HEAD
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: pftinout = D2 ∘ D1 ∘ C4 ∘ A5
- D2  : scalar `treat_expansion` mode-flag dispatch — encoded via `lax.cond`
        over a traced int argument (one compiled body covers both arms).
- D1  : per-cell / per-PFT data predicates (`natural(j)`, `is_tree(j)`,
        `PFTpresent`, `need_adjacent`) realized as `jnp.where`.
- C4  : neighbour-table stencil (`neighbours(i,k)` indexed reads of
        `everywhere`, gather-then-mask via `jnp.take`).
- A5  : per-PFT columnwise arithmetic — whole-array broadcast over the
        `(npts, nvm)` axes.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `NbNeighb`  : pinned (source aborts if != 8) — slots 1,3,5,7 indexed.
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
from jax import lax

from orchidee_dgvm.samplers.sampler_pftinout import draw_inputs

# float64 is mandatory — the JAX-side analog of the Fortran
# `-fdefault-real-8 -fdefault-double-8` flag pair.
jax.config.update("jax_enable_x64", True)


# ===========================================================================
# Output-port surface — the 15 INTENT(out)+INTENT(inout) re-emitted ports plus
# the avail_grass diagnostic, in the round-002 probe's stdout-emission order.
# Vendored from the original `alignment_run.py` `OUTPUT_PORTS` constant so the
# port list lives next to the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "avail_tree", "avail_grass", "biomass", "ind", "age", "leaf_frac",
    "npp_longterm", "lm_lastyearmax", "senescence", "PFTpresent",
    "everywhere", "when_growthinit", "need_adjacent", "RIP_time",
    "co2_to_bm", "veget_cov_max",
)


# ===========================================================================
# Closures — module-scope numeric closure the pftinout body reads from sibling
# ORCHIDEE modules. Values lifted from the ORCHIDEE source-of-record (matches
# the round-002 probe's lowering at probe_pftinout.F90).
# ===========================================================================
class Closures:
    """Lowered module-scope closure for `pftinout` (compile-time bake)."""

    # ---- shape-axis extents ----
    NVM: ClassVar[int] = 13                       # pft_parameters_var.f90:37
    NPARTS: ClassVar[int] = 8                     # constantes_var.f90:161
    NELEMENTS: ClassVar[int] = 1                  # constantes_var.f90:185
    NLEAFAGES: ClassVar[int] = 4                  # constantes_var.f90:150

    # ---- index-base constants (Fortran 1-based -> Python 0-based) ----
    ILEAF: ClassVar[int] = 0                      # ileaf=1       (:153)
    ISAPABOVE: ClassVar[int] = 1                  # isapabove=2   (:154)
    ISAPBELOW: ClassVar[int] = 2                  # isapbelow=3   (:155)
    IHEARTABOVE: ClassVar[int] = 3                # iheartabove=4 (:156)
    IHEARTBELOW: ClassVar[int] = 4                # iheartbelow=5 (:157)
    IROOT: ClassVar[int] = 5                      # iroot=6       (:158)
    IFRUIT: ClassVar[int] = 6                     # ifruit=7      (:159)
    ICARBRES: ClassVar[int] = 7                   # icarbres=8    (:160)
    ICARBON: ClassVar[int] = 0                    # icarbon=1     (:186)

    # ---- definitional / physical scalar constants ----
    ZERO: ClassVar[float] = 0.0
    UN: ClassVar[float] = 1.0
    MIN_STOMATE: ClassVar[float] = 1.0e-8
    LARGE_VALUE: ClassVar[float] = 1.0e33
    EULER: ClassVar[float] = 2.71828182845904523

    # ---- source-PARAMETER-derived constants ----
    ADAPTED_CRIT: ClassVar[float] = 1.0 - (1.0 / 2.71828182845904523)
    REGENERATE_CRIT: ClassVar[float] = 1.0 / 2.71828182845904523

    # ---- namelist-overridable scalar closures (deployment-pinned defaults) ----
    MIN_AVAIL: ClassVar[float] = 0.01                 # :754
    IND_0: ClassVar[float] = 0.02                     # :756
    RIP_TIME_MIN: ClassVar[float] = 1.25              # :760
    NPP_LONGTERM_INIT: ClassVar[float] = 10.0         # :762
    EVERYWHERE_INIT: ClassVar[float] = 0.05           # :764
    FPC_CRIT: ClassVar[float] = 0.95                  # :840

    # one_year — 365.0 under the declared 365-day (no-leap) calendar
    # deployment. Appears only as a divisor (`dt/one_year`).
    ONE_YEAR: ClassVar[float] = 365.0

    # ---- 13-PFT roster tables (standard 13-PFT deployment) ----
    NATURAL: ClassVar[tuple] = (
        True, True, True, True, True, True, True,
        True, True, True, True, False, False,
    )
    IS_TREE: ClassVar[tuple] = (
        False, True, True, True, True, True, True,
        True, True, False, False, False, False,
    )
    SLA: ClassVar[tuple] = (
        1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3,
        2.6e-2, 1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2,
    )
    EXT_COEFF: ClassVar[tuple] = (0.5,) * 13

    # ---- bm_sapl(nvm, nparts, nelements) sapling biomass table ----
    # row-kind-3 runtime-derived closure computed by the source sapling-init
    # arithmetic (stomate_data.f90:252-312). Populated by _compute_bm_sapl()
    # at module import (the source-faithful fallback — see jax_op.py provenance
    # note from the original writing-jax workspace).
    BM_SAPL: ClassVar[tuple] = ()  # filled below by _compute_bm_sapl()


# -----------------------------------------------------------------------------
# bm_sapl init — source-preserving extraction of stomate_data.f90:252-312.
# -----------------------------------------------------------------------------
def _compute_bm_sapl() -> tuple:
    """Run the source sapling-init arithmetic (stomate_data.f90:252-312).

    Returns the bm_sapl table as a nested tuple of shape (NVM, NPARTS, 1).
    """
    nvm = 13
    nparts = 8
    ileaf, isapabove, isapbelow = 0, 1, 2
    iheartabove, iheartbelow, iroot, ifruit, icarbres = 3, 4, 5, 6, 7

    pi = 3.141592653589793238
    pipe_tune1 = 100.0
    pipe_tune2 = 40.0
    pipe_tune3 = 0.5
    pipe_density = 2.0e5
    pipe_k1 = 8.0e3
    alpha_grass = 0.5
    alpha_tree = 1.0
    mass_ratio_heart_sap = 3.0
    bm_sapl_carbres = 5.0
    bm_sapl_sapabove = 0.5
    bm_sapl_heartabove = 2.0
    bm_sapl_heartbelow = 2.0
    init_sapl_mass_leaf_nat = 0.1
    init_sapl_mass_leaf_agri = 1.0
    init_sapl_mass_carbres = 5.0
    init_sapl_mass_root = 0.1
    init_sapl_mass_fruit = 0.3
    dia_coeff = (4.0, 0.5)
    bm_sapl_leaf = (4.0, 4.0, 0.8, 5.0)

    is_tree = (False, True, True, True, True, True, True,
               True, True, False, False, False, False)
    natural = (True, True, True, True, True, True, True,
               True, True, True, True, False, False)
    pheno_type = (0, 1, 3, 1, 1, 2, 1, 2, 2, 4, 4, 2, 3)
    sla = (1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3,
           2.6e-2, 1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2)

    bm_sapl = [[[0.0] for _ in range(nparts)] for _ in range(nvm)]

    for j in range(1, nvm):  # j=2..nvm 1-based -> 1..nvm-1 0-based
        if is_tree[j]:
            alpha = alpha_tree
            bm_sapl[j][ileaf][0] = (
                (bm_sapl_leaf[0] * pipe_tune1
                 * (mass_ratio_heart_sap * bm_sapl_leaf[1] * sla[j]
                    / (pi * pipe_k1)) ** bm_sapl_leaf[2])
                / sla[j]
            ) ** bm_sapl_leaf[3]
            if pheno_type[j] != 1:
                bm_sapl[j][icarbres][0] = (
                    bm_sapl_carbres * bm_sapl[j][ileaf][0])
            else:
                bm_sapl[j][icarbres][0] = 0.0
            csa_sap = bm_sapl[j][ileaf][0] / (pipe_k1 / sla[j])
            dia = (
                mass_ratio_heart_sap * csa_sap * dia_coeff[0] / pi
            ) ** dia_coeff[1]
            bm_sapl[j][isapabove][0] = (
                bm_sapl_sapabove * pipe_density * csa_sap
                * pipe_tune2 * dia ** pipe_tune3
            )
            bm_sapl[j][isapbelow][0] = bm_sapl[j][isapabove][0]
            bm_sapl[j][iheartabove][0] = (
                bm_sapl_heartabove * bm_sapl[j][isapabove][0])
            bm_sapl[j][iheartbelow][0] = (
                bm_sapl_heartbelow * bm_sapl[j][isapbelow][0])
        else:
            alpha = alpha_grass
            if natural[j]:
                bm_sapl[j][ileaf][0] = init_sapl_mass_leaf_nat / sla[j]
            else:
                bm_sapl[j][ileaf][0] = init_sapl_mass_leaf_agri / sla[j]
            bm_sapl[j][icarbres][0] = (
                init_sapl_mass_carbres * bm_sapl[j][ileaf][0])
            bm_sapl[j][isapabove][0] = 0.0
            bm_sapl[j][isapbelow][0] = 0.0
            bm_sapl[j][iheartabove][0] = 0.0
            bm_sapl[j][iheartbelow][0] = 0.0
        bm_sapl[j][iroot][0] = (
            init_sapl_mass_root * (1.0 / alpha) * bm_sapl[j][ileaf][0])
        bm_sapl[j][ifruit][0] = init_sapl_mass_fruit * bm_sapl[j][ileaf][0]
    return tuple(tuple(tuple(e) for e in part) for part in bm_sapl)


Closures.BM_SAPL = _compute_bm_sapl()


# ===========================================================================
# Typed I/O — Inputs / Outputs frozen dataclasses, registered as JAX pytrees.
# ===========================================================================
@dataclass(frozen=True)
class Inputs:
    """`pftinout` input port surface — one case. All fields jax.Array."""

    # --- INTENT(in) scalar ---
    dt: jax.Array
    # --- INTENT(in) field ports ---
    adapted: jax.Array
    regenerate: jax.Array
    neighbours: jax.Array
    cn_ind: jax.Array
    # --- INTENT(inout) field ports ---
    veget_cov_max: jax.Array
    biomass: jax.Array
    ind: jax.Array
    age: jax.Array
    leaf_frac: jax.Array
    npp_longterm: jax.Array
    lm_lastyearmax: jax.Array
    senescence: jax.Array
    PFTpresent: jax.Array
    everywhere: jax.Array
    when_growthinit: jax.Array
    need_adjacent: jax.Array
    RIP_time: jax.Array
    co2_to_bm: jax.Array


@dataclass(frozen=True)
class Outputs:
    """`pftinout` output port surface — INTENT(out) + INTENT(inout) ports."""

    avail_tree: jax.Array
    avail_grass: jax.Array
    biomass: jax.Array
    ind: jax.Array
    age: jax.Array
    leaf_frac: jax.Array
    npp_longterm: jax.Array
    lm_lastyearmax: jax.Array
    senescence: jax.Array
    PFTpresent: jax.Array
    everywhere: jax.Array
    when_growthinit: jax.Array
    need_adjacent: jax.Array
    RIP_time: jax.Array
    co2_to_bm: jax.Array
    veget_cov_max: jax.Array


_INPUTS_FIELDS = [f.name for f in dataclasses.fields(Inputs)]
_OUTPUTS_FIELDS = [f.name for f in dataclasses.fields(Outputs)]
jax.tree_util.register_dataclass(
    Inputs, data_fields=_INPUTS_FIELDS, meta_fields=[])
jax.tree_util.register_dataclass(
    Outputs, data_fields=_OUTPUTS_FIELDS, meta_fields=[])


# ===========================================================================
# Helpers — closure-table accessors lowered as jnp arrays.
# ===========================================================================
def _natural_vec() -> jax.Array:
    return jnp.asarray(Closures.NATURAL, dtype=jnp.bool_)


def _is_tree_vec() -> jax.Array:
    return jnp.asarray(Closures.IS_TREE, dtype=jnp.bool_)


def _sla_vec() -> jax.Array:
    return jnp.asarray(Closures.SLA, dtype=jnp.float64)


def _ext_coeff_vec() -> jax.Array:
    return jnp.asarray(Closures.EXT_COEFF, dtype=jnp.float64)


def _bm_sapl_arr() -> jax.Array:
    return jnp.asarray(Closures.BM_SAPL, dtype=jnp.float64)


# ===========================================================================
# The JAX op — `pftinout`.
# ===========================================================================
def pftinout(inputs: Inputs, *, treat_expansion_i: int = 0,
             firstcall_i: int = 0, probe_id: str = "") -> Outputs:
    """Re-implement `SUBROUTINE pftinout` (lpj_pftinout.f90:128-485).

    `treat_expansion_i` is TRACED (default) — one compiled body covers both
    arms via `lax.cond`. `firstcall_i` and `probe_id` are trace-only tokens
    with no numerical effect.
    """
    _ = firstcall_i
    _ = probe_id

    C = Closures
    nvm = C.NVM

    # --- bring inputs into the body, dtype-coerced ---
    dt = jnp.asarray(inputs.dt, dtype=jnp.float64)
    adapted = jnp.asarray(inputs.adapted, dtype=jnp.float64)
    regenerate = jnp.asarray(inputs.regenerate, dtype=jnp.float64)
    neighbours = jnp.asarray(inputs.neighbours, dtype=jnp.int32)
    cn_ind = jnp.asarray(inputs.cn_ind, dtype=jnp.float64)
    veget_cov_max = jnp.asarray(inputs.veget_cov_max, dtype=jnp.float64)
    biomass = jnp.asarray(inputs.biomass, dtype=jnp.float64)
    ind = jnp.asarray(inputs.ind, dtype=jnp.float64)
    age = jnp.asarray(inputs.age, dtype=jnp.float64)
    leaf_frac = jnp.asarray(inputs.leaf_frac, dtype=jnp.float64)
    npp_longterm = jnp.asarray(inputs.npp_longterm, dtype=jnp.float64)
    lm_lastyearmax = jnp.asarray(inputs.lm_lastyearmax, dtype=jnp.float64)
    senescence = jnp.asarray(inputs.senescence, dtype=jnp.bool_)
    PFTpresent = jnp.asarray(inputs.PFTpresent, dtype=jnp.bool_)
    everywhere = jnp.asarray(inputs.everywhere, dtype=jnp.float64)
    when_growthinit = jnp.asarray(inputs.when_growthinit, dtype=jnp.float64)
    need_adjacent = jnp.asarray(inputs.need_adjacent, dtype=jnp.bool_)
    RIP_time = jnp.asarray(inputs.RIP_time, dtype=jnp.float64)
    co2_to_bm = jnp.asarray(inputs.co2_to_bm, dtype=jnp.float64)

    npts = adapted.shape[0]

    natural = _natural_vec()
    is_tree = _is_tree_vec()
    sla = _sla_vec()
    ext_coeff = _ext_coeff_vec()
    bm_sapl = _bm_sapl_arr()

    pft_idx = jnp.arange(nvm)
    j_active = (pft_idx >= 1)[None, :]
    natural_b = natural[None, :]
    is_tree_b = is_tree[None, :]

    # =====================================================================
    # 2. Total woody fpc and space availability on grid (:203-235)
    # =====================================================================
    agri_mask = j_active & (~natural_b)
    fracnat = C.UN - jnp.sum(
        jnp.where(agri_mask, veget_cov_max, 0.0), axis=1)

    wood_mask = j_active & natural_b & is_tree_b
    fracnat_ok = (fracnat > C.MIN_STOMATE)[:, None]
    fracnat_safe = jnp.where(
        fracnat[:, None] > C.MIN_STOMATE, fracnat[:, None], C.UN)
    wood_term = (
        cn_ind * ind / fracnat_safe
        * (C.UN - jnp.exp(-lm_lastyearmax * sla[None, :]
                          * ext_coeff[None, :]))
    )
    sumfrac_wood = jnp.sum(
        jnp.where(wood_mask & fracnat_ok, wood_term, 0.0), axis=1)

    avail_grass = jnp.maximum(C.UN - sumfrac_wood, C.MIN_AVAIL)
    avail_tree = jnp.maximum(C.FPC_CRIT - sumfrac_wood, C.MIN_AVAIL)

    # =====================================================================
    # 3. Time since last elimination (:237-239)
    # =====================================================================
    RIP_time = RIP_time + dt / C.ONE_YEAR

    # =====================================================================
    # 4. Agricultural PFTs — prescribed-grass initialization (:241-281)
    # =====================================================================
    agri_grass_pft = j_active & (~natural_b) & (~is_tree_b)
    prescribe = (
        agri_grass_pft
        & (veget_cov_max > C.MIN_STOMATE)
        & (~PFTpresent)
    )

    ind_presc = veget_cov_max
    veget_safe = jnp.where(
        veget_cov_max > C.MIN_STOMATE, veget_cov_max, C.UN)
    bm_sapl_b = bm_sapl[None, :, :, :]
    ratio_presc = (ind_presc / veget_safe)[:, :, None, None]
    biomass_presc = bm_sapl_b * ratio_presc
    co2_presc_add = jnp.sum(
        biomass_presc[:, :, :, C.ICARBON], axis=2) / dt

    presc4 = prescribe[:, :, None, None]
    biomass = jnp.where(presc4, biomass_presc, biomass)
    co2_to_bm = jnp.where(prescribe, co2_to_bm + co2_presc_add, co2_to_bm)
    ind = jnp.where(prescribe, ind_presc, ind)
    PFTpresent = jnp.where(prescribe, True, PFTpresent)
    everywhere = jnp.where(prescribe, C.UN, everywhere)
    senescence = jnp.where(prescribe, False, senescence)
    age = jnp.where(prescribe, C.ZERO, age)

    # =====================================================================
    # 5. Eliminate PFTs (:283-302)
    # =====================================================================
    eliminate = (
        (j_active & natural_b)
        & PFTpresent
        & (adapted < C.ADAPTED_CRIT)
    )
    ind = jnp.where(eliminate, C.ZERO, ind)

    # =====================================================================
    # 6. Introduce PFTs (:304-471)
    # =====================================================================
    avail = jnp.where(
        is_tree[None, :],
        avail_tree[:, None],
        avail_grass[:, None],
    )

    # --- 6.1 neighbour-seed count — C4 neighbour-table stencil ---
    nb_threshold = C.UN - C.MIN_STOMATE
    cardinal_slots = (0, 2, 4, 6)  # Fortran 1,3,5,7
    n_present = jnp.zeros((npts, nvm), dtype=jnp.int32)
    for k in cardinal_slots:
        nb_k = neighbours[:, k]
        idx0 = jnp.clip(nb_k - 1, 0, npts - 1)
        ev_nb = jnp.take(everywhere, idx0, axis=0)
        has_nb = (nb_k > 0)[:, None]
        invaded = has_nb & (ev_nb >= nb_threshold)
        n_present = n_present + invaded.astype(jnp.int32)

    wants_intro = (
        (~PFTpresent)
        & (adapted > C.ADAPTED_CRIT)
        & (regenerate > C.REGENERATE_CRIT)
    )
    can_introduce = jnp.where(
        need_adjacent,
        wants_intro & (n_present > 0),
        wants_intro,
    )

    can_introduce = can_introduce & (RIP_time >= C.RIP_TIME_MIN)
    can_introduce = can_introduce & (j_active & natural_b)

    PFTpresent = jnp.where(can_introduce, True, PFTpresent)
    senescence = jnp.where(can_introduce, False, senescence)
    ind_intro = C.IND_0 * (dt / C.ONE_YEAR) * avail
    ind = jnp.where(can_introduce, ind_intro, ind)

    bm_sapl_carbon = bm_sapl[:, :, C.ICARBON]
    bm_sapl_carbon_b = bm_sapl_carbon[None, :, :]
    veget_ratio = jnp.where(
        veget_cov_max > C.MIN_STOMATE,
        ind / veget_safe,
        ind,
    )
    biomass_intro = bm_sapl_carbon_b * veget_ratio[:, :, None]
    ci4 = can_introduce[:, :, None]
    biomass_carbon_new = jnp.where(
        ci4, biomass_intro, biomass[:, :, :, C.ICARBON])
    biomass = biomass.at[:, :, :, C.ICARBON].set(biomass_carbon_new)

    co2_intro_add = jnp.sum(biomass_intro, axis=2) / dt
    co2_to_bm = jnp.where(can_introduce, co2_to_bm + co2_intro_add, co2_to_bm)

    when_growthinit = jnp.where(
        can_introduce, C.LARGE_VALUE, when_growthinit)
    age = jnp.where(can_introduce, C.ZERO, age)
    leaf_frac_age0_new = jnp.where(
        can_introduce, C.UN, leaf_frac[:, :, 0])
    leaf_frac = leaf_frac.at[:, :, 0].set(leaf_frac_age0_new)
    npp_longterm = jnp.where(
        can_introduce, C.NPP_LONGTERM_INIT, npp_longterm)
    bm_sapl_leaf = bm_sapl[:, C.ILEAF, C.ICARBON]
    lm_intro = bm_sapl_leaf[None, :] * ind
    lm_lastyearmax = jnp.where(can_introduce, lm_intro, lm_lastyearmax)

    # --- 6.4 expansion of the PFT — D2 treat_expansion mode dispatch ---
    treat_expansion = jnp.asarray(treat_expansion_i) != 0

    def _expansion_on(ev):
        return jnp.where(can_introduce, C.EVERYWHERE_INIT, ev)

    def _expansion_off(ev):
        return jnp.where(can_introduce, C.UN, ev)

    everywhere = lax.cond(
        treat_expansion, _expansion_on, _expansion_off, everywhere)

    # =====================================================================
    # 7. If a PFT has been present once, it survives (:473-481)
    # =====================================================================
    need_adjacent = jnp.where(PFTpresent, False, need_adjacent)

    return Outputs(
        avail_tree=avail_tree,
        avail_grass=avail_grass,
        biomass=biomass,
        ind=ind,
        age=age,
        leaf_frac=leaf_frac,
        npp_longterm=npp_longterm,
        lm_lastyearmax=lm_lastyearmax,
        senescence=senescence,
        PFTpresent=PFTpresent,
        everywhere=everywhere,
        when_growthinit=when_growthinit,
        need_adjacent=need_adjacent,
        RIP_time=RIP_time,
        co2_to_bm=co2_to_bm,
        veget_cov_max=veget_cov_max,
    )


# --- JIT wrapper — `firstcall_i` and `probe_id` are static (trace tokens);
#     `treat_expansion_i` is TRACED so one compiled body covers both arms. ---
JITTED_OP = jax.jit(
    pftinout,
    static_argnames=("firstcall_i", "probe_id"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""

    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        adapted=f64("adapted"),
        regenerate=f64("regenerate"),
        neighbours=jnp.asarray(draw.neighbours.data, dtype=jnp.int32),
        cn_ind=f64("cn_ind"),
        veget_cov_max=f64("veget_cov_max"),
        biomass=f64("biomass"),
        ind=f64("ind"),
        age=f64("age"),
        leaf_frac=f64("leaf_frac"),
        npp_longterm=f64("npp_longterm"),
        lm_lastyearmax=f64("lm_lastyearmax"),
        senescence=jnp.asarray(draw.senescence.data, dtype=jnp.bool_),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=jnp.bool_),
        everywhere=f64("everywhere"),
        when_growthinit=f64("when_growthinit"),
        need_adjacent=jnp.asarray(draw.need_adjacent.data, dtype=jnp.bool_),
        RIP_time=f64("RIP_time"),
        co2_to_bm=f64("co2_to_bm"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs
# the JIT-compiled JAX op and returns one ndarray per declared output port.
#
# Per-port dtype convention (matches the round-002 probe stdout emission):
# logical ports `senescence`, `PFTpresent`, `need_adjacent` are emitted as
# float64 (1.0 / 0.0) so the differential against the Fortran oracle is on a
# uniform float64 surface.
# ---------------------------------------------------------------------------
_LOGICAL_OUTPUT_PORTS = frozenset({"senescence", "PFTpresent", "need_adjacent"})


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        treat_expansion_i=int(draw.treat_expansion),
        firstcall_i=int(draw.firstcall),
        probe_id=draw.probe_id,
    )
    result: dict[str, Any] = {}
    for name in OUTPUT_PORTS:
        v = np.asarray(getattr(out, name))
        if v.dtype == np.bool_ or name in _LOGICAL_OUTPUT_PORTS:
            v = v.astype(np.float64)
        else:
            v = v.astype(np.float64)
        result[name] = v
    return result
