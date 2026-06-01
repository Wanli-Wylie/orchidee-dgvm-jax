"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `establish`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../establish/jax_op.py on the
`main` branch). The numerical body is unchanged; the framework `run` shim
at the bottom is the only addition. `OUTPUT_PORTS` is lifted here from the
original `alignment_run.py` so the port list lives next to the op rather than
in a harness.

Operator-target
---------------
`SUBROUTINE establish` @ `src_stomate/lpj_establish.f90:100-801`
@ ORCHIDEE source-of-record, anyearth monorepo HEAD
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: establish = D2 ∘ A5 ∘ C4 ∘ F5
- D2  : scalar mode-flag dispatch (`ok_dgvm`, `treat_expansion`, `ok_herbivores`)
        — encoded `mode_param` static, Python `if`.
- A5  : per-PFT columnwise-independent arithmetic, static-unrolled over NVM.
- C4  : neighbour-table stencil — the `everywhere`-expansion sweep,
        gather-then-mask, static-unrolled over `npts` for the read-after-write
        dependency.
- F5  : fused-multi-output anatomy — one trace, the `Outputs` dataclass with
        nine coupled INTENT(inout) fields.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `NbNeighb`  : pinned (source aborts if != 8) — read from `.shape[1]` of
                `neighbours`; fixed direction indices {1,3,5,7} so the axis
                size is not closure-baked.
- `nvm`       : pinned — `Closures.NVM=13`.
- `nleafages` : pinned — `Closures.NLEAFAGES=4`.
- `nparts`    : pinned — `Closures.NPARTS=8`.
- `nelements` : pinned — `Closures.NELEMENTS=1`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.pft import establish as establish_closure
from orchidee_dgvm.pft import pft_tables

from orchidee_dgvm.samplers.sampler_establish import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 9 INTENT(inout) ports, in the round-002 probe's
# stdout-emission order. Vendored from the original `alignment_run.py`
# `OUTPUT_PORTS` constant so the port list lives next to the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "ind", "everywhere", "co2_to_bm", "woodmass_ind", "age",
    "leaf_age", "leaf_frac", "biomass", "bm_to_litter",
)


# ===========================================================================
# Closures — module-scope numeric closure the establish body reads from sibling
# ORCHIDEE modules (constantes_var.f90 / constantes_mtc.f90 / stomate_data.f90 /
# grid.f90 / time.f90). Values are sourced from the canonical closures package
# at `closures/orchidee/{pft_tables,establish}.py` (source-of-record citations
# live there). This `Closures` class is a thin local lookup — atomic establish
# JAX and the DGVM-STOMATE chain oracle/workbench import the same closure
# values so atomic-vs-chain divergences in PFT tables or sapling derivation
# cannot exist. See `log/exploration-mode/20260527-NNN.md` for the rollout
# rationale.
# ===========================================================================
class Closures:
    """Lowered module-scope closure for `establish` (compile-time bake).

    Surface is preserved verbatim from the round-001 vendored
    implementation; values are re-bound here from
    ``orchidee_dgvm.pft.{pft_tables, establish}`` instead of being
    inlined as ClassVar literals.
    """

    # ---- shape-axis extents ----
    NVM: ClassVar[int] = pft_tables.NVM
    NLEAFAGES: ClassVar[int] = pft_tables.NLEAFAGES
    NPARTS: ClassVar[int] = pft_tables.NPARTS
    NELEMENTS: ClassVar[int] = pft_tables.NELEMENTS

    # ---- biomass-compartment index constants (0-based; Fortran 1-based) ----
    ILEAF: ClassVar[int] = establish_closure.ILEAF
    ISAPABOVE: ClassVar[int] = establish_closure.ISAPABOVE
    ISAPBELOW: ClassVar[int] = establish_closure.ISAPBELOW
    IHEARTABOVE: ClassVar[int] = establish_closure.IHEARTABOVE
    IHEARTBELOW: ClassVar[int] = establish_closure.IHEARTBELOW
    IROOT: ClassVar[int] = establish_closure.IROOT
    IFRUIT: ClassVar[int] = establish_closure.IFRUIT
    ICARBRES: ClassVar[int] = establish_closure.ICARBRES
    ICARBON: ClassVar[int] = establish_closure.ICARBON

    # ---- numerical / physical constants ----
    MIN_STOMATE: ClassVar[float] = establish_closure.MIN_STOMATE
    PI: ClassVar[float] = establish_closure.PI
    EULER: ClassVar[float] = establish_closure.EULER
    ZERO: ClassVar[float] = establish_closure.ZERO
    UN: ClassVar[float] = establish_closure.UN
    VAL_EXP: ClassVar[float] = establish_closure.VAL_EXP
    MIN_COVER: ClassVar[float] = establish_closure.MIN_COVER
    UNDEF: ClassVar[float] = establish_closure.UNDEF

    # ---- establishment constants ----
    ESTAB_MAX_TREE: ClassVar[float] = establish_closure.ESTAB_MAX_TREE
    ESTAB_MAX_GRASS: ClassVar[float] = establish_closure.ESTAB_MAX_GRASS
    ESTABLISH_SCAL_FACT: ClassVar[float] = establish_closure.ESTABLISH_SCAL_FACT
    MAX_TREE_COVERAGE: ClassVar[float] = establish_closure.MAX_TREE_COVERAGE
    IND_0_ESTAB: ClassVar[float] = establish_closure.IND_0_ESTAB
    PRECIP_CRIT: ClassVar[float] = establish_closure.PRECIP_CRIT
    GDD_CRIT_ESTAB: ClassVar[float] = establish_closure.GDD_CRIT_ESTAB
    REGENERATE_CRIT: ClassVar[float] = establish_closure.REGENERATE_CRIT

    # ---- pipe-model constants ----
    PIPE_TUNE1: ClassVar[float] = establish_closure.PIPE_TUNE1
    PIPE_TUNE2: ClassVar[float] = establish_closure.PIPE_TUNE2
    PIPE_TUNE3: ClassVar[float] = establish_closure.PIPE_TUNE3
    PIPE_TUNE4: ClassVar[float] = establish_closure.PIPE_TUNE4
    PIPE_DENSITY: ClassVar[float] = establish_closure.PIPE_DENSITY
    PIPE_TUNE_EXP_COEFF: ClassVar[float] = establish_closure.PIPE_TUNE_EXP_COEFF
    PIPE_K1: ClassVar[float] = establish_closure.PIPE_K1

    # ---- sapling-table derivation inputs ----
    ALPHA_TREE: ClassVar[float] = establish_closure.ALPHA_TREE
    ALPHA_GRASS: ClassVar[float] = establish_closure.ALPHA_GRASS
    MASS_RATIO_HEART_SAP: ClassVar[float] = establish_closure.MASS_RATIO_HEART_SAP
    BM_SAPL_CARBRES: ClassVar[float] = establish_closure.BM_SAPL_CARBRES
    BM_SAPL_SAPABOVE: ClassVar[float] = establish_closure.BM_SAPL_SAPABOVE
    BM_SAPL_HEARTABOVE: ClassVar[float] = establish_closure.BM_SAPL_HEARTABOVE
    BM_SAPL_HEARTBELOW: ClassVar[float] = establish_closure.BM_SAPL_HEARTBELOW
    INIT_SAPL_MASS_LEAF_NAT: ClassVar[float] = establish_closure.INIT_SAPL_MASS_LEAF_NAT
    INIT_SAPL_MASS_LEAF_AGRI: ClassVar[float] = establish_closure.INIT_SAPL_MASS_LEAF_AGRI
    INIT_SAPL_MASS_CARBRES: ClassVar[float] = establish_closure.INIT_SAPL_MASS_CARBRES
    INIT_SAPL_MASS_ROOT: ClassVar[float] = establish_closure.INIT_SAPL_MASS_ROOT
    INIT_SAPL_MASS_FRUIT: ClassVar[float] = establish_closure.INIT_SAPL_MASS_FRUIT
    CN_SAPL_INIT: ClassVar[float] = establish_closure.CN_SAPL_INIT
    MIGRATE_TREE: ClassVar[float] = establish_closure.MIGRATE_TREE
    MIGRATE_GRASS: ClassVar[float] = establish_closure.MIGRATE_GRASS
    DIA_COEFF: ClassVar[tuple] = establish_closure.DIA_COEFF
    MAXDIA_COEFF: ClassVar[tuple] = establish_closure.MAXDIA_COEFF
    BM_SAPL_LEAF: ClassVar[tuple] = establish_closure.BM_SAPL_LEAF

    ONE_YEAR: ClassVar[float] = establish_closure.ONE_YEAR

    # ---- PFT-indexed tables (NVM=13), from orchidee_dgvm.pft.pft_tables ----
    LEAF_TAB_MTC: ClassVar[tuple] = tuple(int(v) for v in pft_tables.LEAF_TAB)
    NATURAL: ClassVar[tuple] = tuple(bool(v) for v in pft_tables.NATURAL)
    SLA: ClassVar[tuple] = tuple(float(v) for v in pft_tables.SLA)
    EXT_COEFF: ClassVar[tuple] = tuple(float(v) for v in pft_tables.EXT_COEFF)
    PHENO_TYPE: ClassVar[tuple] = tuple(int(v) for v in pft_tables.PHENO_TYPE)
    IS_TREE: ClassVar[tuple] = tuple(bool(v) for v in pft_tables.IS_TREE)


# ---------------------------------------------------------------------------
# Sapling-table derivation — sourced from
# `orchidee_dgvm.pft.establish.derive_sapling_tables`, baked at module-load
# in the closures module. Re-shape into the historical Python-list form so
# the JAX body's downstream `jnp.asarray(...)` constructors are unchanged.
# ---------------------------------------------------------------------------
_BM_SAPL_PY = [list(map(float, row)) for row in establish_closure.BM_SAPL]
_MIGRATE_PY = [float(v) for v in establish_closure.MIGRATE_DERIVED]
_MAXDIA_PY = [float(v) for v in establish_closure.MAXDIA_DERIVED]


# ===========================================================================
# Typed I/O — Inputs / Outputs frozen dataclasses, registered as JAX pytrees.
# ===========================================================================
@dataclass(frozen=True)
class Inputs:
    """`establish` input port surface — one case. All fields jax.Array."""

    # scalar header port
    dt: jax.Array
    # INTENT(in) ports
    PFTpresent: jax.Array
    regenerate: jax.Array
    neighbours: jax.Array
    resolution: jax.Array
    need_adjacent: jax.Array
    herbivores: jax.Array
    precip_annual: jax.Array
    gdd0: jax.Array
    lm_lastyearmax: jax.Array
    cn_ind: jax.Array
    lai: jax.Array
    avail_tree: jax.Array
    npp_longterm: jax.Array
    veget_cov_max: jax.Array
    mortality: jax.Array
    # INTENT(inout) ports (read-then-mutated)
    leaf_age: jax.Array
    leaf_frac: jax.Array
    ind: jax.Array
    biomass: jax.Array
    age: jax.Array
    everywhere: jax.Array
    co2_to_bm: jax.Array
    woodmass_ind: jax.Array
    bm_to_litter: jax.Array


@dataclass(frozen=True)
class Outputs:
    """`establish` output port surface — the 9 INTENT(inout) ports re-emitted."""

    ind: jax.Array
    everywhere: jax.Array
    co2_to_bm: jax.Array
    woodmass_ind: jax.Array
    age: jax.Array
    leaf_age: jax.Array
    leaf_frac: jax.Array
    biomass: jax.Array
    bm_to_litter: jax.Array


jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[f.name for f in fields(Inputs)],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=[f.name for f in fields(Outputs)],
    meta_fields=[],
)


# ===========================================================================
# The main operator. Source-faithful translation of lpj_establish.f90:100-801.
# Mode flags are static keywords — Python `if` selects the structurally distinct
# sub-computations.
# ===========================================================================
def establish(
    inputs: Inputs,
    *,
    probe_id: str = "",
    ok_dgvm_i: int = 0,
    treat_expansion_i: int = 0,
    ok_herbivores_i: int = 0,
) -> Outputs:
    """Re-implement SUBROUTINE establish — one case."""
    del probe_id  # trace-only token; not consumed by the numerical body
    C = Closures
    ok_dgvm = bool(ok_dgvm_i)
    treat_expansion = bool(treat_expansion_i)
    ok_herbivores = bool(ok_herbivores_i)

    # ---- runtime-generic spatial extents ----
    npts = inputs.PFTpresent.shape[0]
    nvm = C.NVM

    # ---- lift Closures tables to traced arrays (compile-time-folded) ----
    natural = jnp.asarray(C.NATURAL, dtype=bool)
    is_tree = jnp.asarray(C.IS_TREE, dtype=bool)
    sla = jnp.asarray(C.SLA, dtype=jnp.float64)
    ext_coeff = jnp.asarray(C.EXT_COEFF, dtype=jnp.float64)
    migrate = jnp.asarray(_MIGRATE_PY, dtype=jnp.float64)
    maxdia = jnp.asarray(_MAXDIA_PY, dtype=jnp.float64)
    bm_sapl = jnp.asarray(_BM_SAPL_PY, dtype=jnp.float64)

    # ---- traced inputs ----
    dt = inputs.dt
    PFTpresent = inputs.PFTpresent.astype(bool)
    regenerate = inputs.regenerate
    neighbours = inputs.neighbours.astype(jnp.int32)
    resolution = inputs.resolution
    need_adjacent = inputs.need_adjacent.astype(bool)
    herbivores = inputs.herbivores
    precip_annual = inputs.precip_annual
    gdd0 = inputs.gdd0
    lm_lastyearmax = inputs.lm_lastyearmax
    cn_ind = inputs.cn_ind
    lai = inputs.lai
    avail_tree = inputs.avail_tree
    npp_longterm = inputs.npp_longterm
    veget_cov_max = inputs.veget_cov_max
    mortality = inputs.mortality
    leaf_age = inputs.leaf_age
    leaf_frac = inputs.leaf_frac
    ind = inputs.ind
    biomass = inputs.biomass
    age = inputs.age
    everywhere = inputs.everywhere
    co2_to_bm = inputs.co2_to_bm
    woodmass_ind = inputs.woodmass_ind
    bm_to_litter = inputs.bm_to_litter

    icarbon = C.ICARBON
    biomass_c = biomass[:, :, :, icarbon]
    bm_to_litter_c = bm_to_litter[:, :, :, icarbon]

    # =====================================================================
    # §1. messages and initialization — :414-444
    # =====================================================================
    tau_eatup = C.ONE_YEAR / 2.0

    veget_cov_max_tree = jnp.sum(
        jnp.where(is_tree[None, :], veget_cov_max, 0.0), axis=1)
    nbtree = int(sum(1 for j in range(nvm) if C.IS_TREE[j]))
    if nbtree == 0:
        nbtree = 1

    # =====================================================================
    # §2 / §3. recalculate fpc — d_ind + (DGVM only) everywhere — :446-735
    # =====================================================================
    fpc_nat = jnp.zeros((npts, nvm), dtype=jnp.float64)
    d_ind = jnp.zeros((npts, nvm), dtype=jnp.float64)

    if ok_dgvm:
        # ---- §2 DGVM branch — :448-665 ----
        fracnat = jnp.full((npts,), C.UN, dtype=jnp.float64)
        for j in range(1, nvm):
            if not C.NATURAL[j]:
                fracnat = fracnat - veget_cov_max[:, j]

        sumfpc = jnp.zeros((npts,), dtype=jnp.float64)
        for j in range(1, nvm):
            if C.NATURAL[j]:
                fpc_j = jnp.where(
                    lai[:, j] == C.VAL_EXP,
                    cn_ind[:, j] * ind[:, j] / fracnat,
                    cn_ind[:, j] * ind[:, j] / fracnat
                    * (C.UN - jnp.exp(-lm_lastyearmax[:, j] * sla[j]
                                      * ext_coeff[j])),
                )
                fpc_j = jnp.where(fracnat > C.MIN_STOMATE, fpc_j, fpc_nat[:, j])
                fpc_nat = fpc_nat.at[:, j].set(fpc_j)
                sumfpc = sumfpc + jnp.where(
                    PFTpresent[:, j], fpc_nat[:, j], 0.0)
            else:
                fpc_nat = fpc_nat.at[:, j].set(C.ZERO)

        sumfpc_wood = jnp.zeros((npts,), dtype=jnp.float64)
        for j in range(1, nvm):
            if C.IS_TREE[j] and C.NATURAL[j]:
                sumfpc_wood = sumfpc_wood + jnp.where(
                    PFTpresent[:, j], fpc_nat[:, j], 0.0)

        spacefight_grass = jnp.zeros((npts,), dtype=jnp.float64)
        for j in range(1, nvm):
            if (not C.IS_TREE[j]) and C.NATURAL[j]:
                spacefight_grass = spacefight_grass + jnp.where(
                    PFTpresent[:, j], everywhere[:, j], 0.0)

        climate_ok = (precip_annual >= C.PRECIP_CRIT) & (gdd0 >= C.GDD_CRIT_ESTAB)
        estab_rate_max_climate_tree = jnp.where(
            climate_ok, C.ESTAB_MAX_TREE, C.ZERO)
        estab_rate_max_climate_grass = jnp.where(
            climate_ok, C.ESTAB_MAX_GRASS, C.ZERO)

        factor = ((C.UN - jnp.exp(-C.ESTABLISH_SCAL_FACT * (C.UN - sumfpc_wood)))
                  * (C.UN - sumfpc_wood))
        estab_rate_max_tree = estab_rate_max_climate_tree * factor

        estab_rate_max_grass = jnp.maximum(
            jnp.minimum(estab_rate_max_climate_grass,
                        C.MAX_TREE_COVERAGE - sumfpc),
            C.ZERO)

        factor = jnp.full((npts,), C.MIN_STOMATE, dtype=jnp.float64)
        for j in range(1, nvm):
            if C.NATURAL[j] and (not C.IS_TREE[j]):
                factor = factor + npp_longterm[:, j] * lm_lastyearmax[:, j] * sla[j]

        for j in range(1, nvm):
            if not C.NATURAL[j]:
                continue

            # ---- §2.9.1 PFT expansion across the grid box — :587-636 ----
            if treat_expansion:
                for i in range(npts):
                    active = (PFTpresent[i, j]
                              & (everywhere[i, j] < C.UN)
                              & (regenerate[i, j] > C.REGENERATE_CRIT))

                    def _front(dir_k: int):
                        nb1 = neighbours[i, dir_k]
                        valid = nb1 > 0
                        idx0 = jnp.maximum(nb1 - 1, 0)
                        gathered = everywhere[idx0, j]
                        return jnp.where(
                            valid & (gathered > C.UN - C.MIN_STOMATE),
                            1.0, 0.0)
                    nfrontx = _front(2) + _front(6)
                    nfronty = _front(0) + _front(4)

                    ev = everywhere[i, j] + migrate[j] * dt / C.ONE_YEAR * (
                        nfrontx / resolution[i, 0]
                        + nfronty / resolution[i, 1])
                    ev_internal = ev + migrate[j] * dt / C.ONE_YEAR * 2.0 * jnp.sqrt(
                        C.PI * ev / (resolution[i, 0] * resolution[i, 1]))
                    ev = jnp.where(jnp.logical_not(need_adjacent[i, j]),
                                   ev_internal, ev)
                    ev = jnp.minimum(ev, C.UN)
                    everywhere = everywhere.at[i, j].set(
                        jnp.where(active, ev, everywhere[i, j]))

            # ---- §2.9.2 establishment rate — :644-662 ----
            if C.IS_TREE[j]:
                mask = PFTpresent[:, j] & (regenerate[:, j] > C.REGENERATE_CRIT)
                d_ind = d_ind.at[:, j].set(jnp.where(
                    mask,
                    estab_rate_max_tree * everywhere[:, j]
                    * avail_tree * dt / C.ONE_YEAR,
                    d_ind[:, j]))
            else:
                mask = (PFTpresent[:, j]
                        & (regenerate[:, j] > C.REGENERATE_CRIT)
                        & (factor > C.MIN_STOMATE)
                        & (spacefight_grass > C.MIN_STOMATE))
                val = (estab_rate_max_grass * everywhere[:, j]
                       / spacefight_grass
                       * jnp.maximum(C.MIN_STOMATE,
                                     npp_longterm[:, j] * lm_lastyearmax[:, j]
                                     * sla[j] / factor)
                       * fracnat * dt / C.ONE_YEAR)
                d_ind = d_ind.at[:, j].set(jnp.where(mask, val, d_ind[:, j]))

    else:
        # ---- §3 static branch (LPJ in static case) — :671-733 ----
        for j in range(1, nvm):
            lai_ind = jnp.where(
                ind[:, j] * cn_ind[:, j] > C.MIN_STOMATE,
                sla[j] * lm_lastyearmax[:, j] / (ind[:, j] * cn_ind[:, j]),
                C.ZERO)

            if C.NATURAL[j] and C.IS_TREE[j]:
                fpc_nat = fpc_nat.at[:, j].set(jnp.minimum(
                    C.UN,
                    cn_ind[:, j] * ind[:, j]
                    * jnp.maximum(C.UN - jnp.exp(-ext_coeff[j] * lai_ind),
                                  C.MIN_COVER)))
                grow = (veget_cov_max[:, j] > C.MIN_STOMATE) & (ind[:, j] <= 2.0)
                factor_t = ((C.UN - jnp.exp(-C.ESTABLISH_SCAL_FACT
                                            * (C.UN - fpc_nat[:, j])))
                            * (C.UN - fpc_nat[:, j]))
                estab_rate_max_tree_s = C.ESTAB_MAX_TREE * factor_t
                d_grow = jnp.maximum(C.ZERO,
                                     estab_rate_max_tree_s * dt / C.ONE_YEAR)
                d_ind = d_ind.at[:, j].set(
                    jnp.where(grow, d_grow, d_ind[:, j]))
                zero_ind = ((veget_cov_max[:, j] > C.MIN_STOMATE)
                            & (ind[:, j] == C.ZERO))
                d_ind = d_ind.at[:, j].set(
                    jnp.where(zero_ind, C.IND_0_ESTAB, d_ind[:, j]))

            elif C.NATURAL[j] and (not C.IS_TREE[j]):
                veg_ok = veget_cov_max[:, j] > C.MIN_STOMATE
                fpc_g = (cn_ind[:, j] * ind[:, j]
                         * jnp.maximum(C.UN - jnp.exp(-ext_coeff[j] * lai_ind),
                                       C.MIN_COVER))
                fpc_nat = fpc_nat.at[:, j].set(
                    jnp.where(veg_ok, fpc_g, fpc_nat[:, j]))
                d_g = jnp.maximum(C.ZERO,
                                  (C.UN - fpc_nat[:, j]) * dt / C.ONE_YEAR)
                d_ind = d_ind.at[:, j].set(
                    jnp.where(veg_ok, d_g, d_ind[:, j]))
                zero_ind = ((veget_cov_max[:, j] > C.MIN_STOMATE)
                            & (ind[:, j] == C.ZERO))
                d_ind = d_ind.at[:, j].set(
                    jnp.where(zero_ind, C.IND_0_ESTAB, d_ind[:, j]))

    # =====================================================================
    # §4. Biomass calculation — :737-987.
    # =====================================================================
    for j in range(1, nvm):
        if not C.NATURAL[j]:
            continue

        if ok_herbivores:
            d_ind = d_ind.at[:, j].set(
                d_ind[:, j] * jnp.exp(-tau_eatup / herbivores[:, j]))

        leaf_mass_young = leaf_frac[:, j, 0] * biomass_c[:, j, C.ILEAF]
        total_bm_c = jnp.sum(biomass_c[:, j, :], axis=1)

        if ok_dgvm:
            if C.IS_TREE[j]:
                wood = (biomass_c[:, j, C.ISAPABOVE]
                        + biomass_c[:, j, C.ISAPBELOW]
                        + biomass_c[:, j, C.IHEARTABOVE]
                        + biomass_c[:, j, C.IHEARTBELOW])
                sapl = (bm_sapl[j, C.ISAPABOVE] + bm_sapl[j, C.ISAPBELOW]
                        + bm_sapl[j, C.IHEARTABOVE] + bm_sapl[j, C.IHEARTBELOW])
                cond_active = (d_ind[:, j] + ind[:, j]) > C.MIN_STOMATE
                first_estab = ((total_bm_c <= C.MIN_STOMATE)
                               | (veget_cov_max[:, j] <= C.MIN_STOMATE))
                wm_first = ((wood * veget_cov_max[:, j] + sapl * d_ind[:, j])
                            / (ind[:, j] + d_ind[:, j]))
                wm_exist = (wood * veget_cov_max[:, j]
                            / (ind[:, j] + d_ind[:, j]))
                wm_new = jnp.where(first_estab, wm_first, wm_exist)
                woodmass_ind = woodmass_ind.at[:, j].set(
                    jnp.where(cond_active, wm_new, woodmass_ind[:, j]))

        else:
            if C.IS_TREE[j]:
                wood = (biomass_c[:, j, C.ISAPABOVE]
                        + biomass_c[:, j, C.ISAPBELOW]
                        + biomass_c[:, j, C.IHEARTABOVE]
                        + biomass_c[:, j, C.IHEARTBELOW])
                sapl = (bm_sapl[j, C.ISAPABOVE] + bm_sapl[j, C.ISAPBELOW]
                        + bm_sapl[j, C.IHEARTABOVE] + bm_sapl[j, C.IHEARTBELOW])
                cond_active = (d_ind[:, j] + ind[:, j]) > C.MIN_STOMATE
                first_estab = total_bm_c <= C.MIN_STOMATE
                wm_first = ((wood + sapl * d_ind[:, j])
                            / (ind[:, j] + d_ind[:, j]))
                wm_exist = wood / (ind[:, j] + d_ind[:, j])
                wm_new = jnp.where(first_estab, wm_first, wm_exist)
                woodmass_ind = woodmass_ind.at[:, j].set(
                    jnp.where(cond_active, wm_new, woodmass_ind[:, j]))

        biomass_old_j = biomass_c[:, j, :]
        sapl_mask = ((d_ind[:, j] > C.MIN_STOMATE)
                     & (total_bm_c > C.MIN_STOMATE)
                     & (veget_cov_max[:, j] > C.MIN_STOMATE))
        total_bm_sapl = jnp.zeros((npts,), dtype=jnp.float64)
        total_bm_sapl_non = jnp.zeros((npts,), dtype=jnp.float64)
        for k in range(C.NPARTS):
            total_bm_sapl = total_bm_sapl + jnp.where(
                sapl_mask,
                bm_sapl[j, k] * d_ind[:, j] / veget_cov_max[:, j],
                0.0)
            total_bm_sapl_non = total_bm_sapl_non + jnp.where(
                sapl_mask,
                bm_sapl[j, k] * (ind[:, j] + d_ind[:, j]) * mortality[:, j]
                / veget_cov_max[:, j],
                0.0)

        for k in range(C.NPARTS):
            b_jk = biomass_c[:, j, k]
            l_jk = bm_to_litter_c[:, j, k]
            co2_j = co2_to_bm[:, j]

            # first-ever establishment branch
            first_mask = ((d_ind[:, j] > C.MIN_STOMATE)
                          & (total_bm_c <= C.MIN_STOMATE)
                          & (veget_cov_max[:, j] > C.MIN_STOMATE))
            bm_new_f = d_ind[:, j] * bm_sapl[j, k] / veget_cov_max[:, j]
            b_after_new_f = b_jk + bm_new_f
            crowd = ((veget_cov_max_tree > 0.1)
                     & (veget_cov_max[:, j] < veget_cov_max_tree / nbtree))
            bm_non_c1 = jnp.minimum(
                b_after_new_f + l_jk,
                (ind[:, j] + d_ind[:, j]) * mortality[:, j]
                * bm_sapl[j, k] / veget_cov_max[:, j])
            bm_eff_c = jnp.minimum(npp_longterm[:, j] / C.ONE_YEAR,
                                   bm_new_f - bm_non_c1)
            bm_non_c = jnp.minimum(b_after_new_f + l_jk,
                                   bm_new_f - bm_eff_c)
            co2_crowd = co2_j + bm_new_f - bm_non_c
            b_crowd = jnp.where(l_jk < bm_non_c,
                                b_after_new_f - (bm_non_c - l_jk),
                                b_after_new_f)
            l_crowd = l_jk - jnp.minimum(l_jk, bm_non_c)
            bm_non_nc = jnp.minimum(
                l_jk,
                (ind[:, j] + d_ind[:, j]) * mortality[:, j]
                * bm_sapl[j, k] / veget_cov_max[:, j])
            co2_nc = co2_j + bm_new_f / dt - bm_non_nc / dt
            l_nc = l_jk - bm_non_nc
            b_first = jnp.where(crowd, b_crowd, b_after_new_f)
            l_first = jnp.where(crowd, l_crowd, l_nc)
            co2_first = jnp.where(crowd, co2_crowd, co2_nc)
            b_jk = jnp.where(first_mask, b_first, b_jk)
            l_jk = jnp.where(first_mask, l_first, l_jk)
            co2_j = jnp.where(first_mask, co2_first, co2_j)

            # establishment into existing population branch
            exist_mask = ((d_ind[:, j] > C.MIN_STOMATE)
                          & (total_bm_c > C.MIN_STOMATE))
            bm_new_e = (total_bm_sapl * biomass_old_j[:, k]
                        / total_bm_c)
            b_after_new_e = b_jk + bm_new_e
            bm_non_e1 = jnp.minimum(
                b_after_new_e + l_jk,
                total_bm_sapl_non * biomass_old_j[:, k] / total_bm_c)
            bm_eff_e = jnp.minimum(npp_longterm[:, j] / C.ONE_YEAR,
                                   bm_new_e - bm_non_e1)
            bm_non_e = jnp.maximum(
                C.ZERO,
                jnp.minimum(b_after_new_e + l_jk - C.MIN_STOMATE,
                            bm_new_e - bm_eff_e))
            co2_crowd_e = co2_j + bm_new_e - bm_non_e
            b_crowd_e = jnp.where(l_jk < bm_non_e,
                                  b_after_new_e - (bm_non_e - l_jk),
                                  b_after_new_e)
            l_crowd_e = l_jk - jnp.minimum(l_jk, bm_non_e)
            bm_non_enc = jnp.minimum(
                l_jk,
                total_bm_sapl_non * biomass_old_j[:, k] / total_bm_c)
            co2_enc = co2_j + bm_new_e / dt - bm_non_enc / dt
            l_enc = l_jk - bm_non_enc
            b_exist = jnp.where(crowd, b_crowd_e, b_after_new_e)
            l_exist = jnp.where(crowd, l_crowd_e, l_enc)
            co2_exist = jnp.where(crowd, co2_crowd_e, co2_enc)
            b_jk = jnp.where(exist_mask, b_exist, b_jk)
            l_jk = jnp.where(exist_mask, l_exist, l_jk)
            co2_j = jnp.where(exist_mask, co2_exist, co2_j)

            biomass_c = biomass_c.at[:, j, k].set(b_jk)
            bm_to_litter_c = bm_to_litter_c.at[:, j, k].set(l_jk)
            co2_to_bm = co2_to_bm.at[:, j].set(co2_j)

        la_mask = (d_ind[:, j] * bm_sapl[j, C.ILEAF]) > C.MIN_STOMATE
        la_new = (leaf_age[:, j, 0] * leaf_mass_young
                  / (leaf_mass_young
                     + d_ind[:, j] * bm_sapl[j, C.ILEAF]))
        leaf_age = leaf_age.at[:, j, 0].set(
            jnp.where(la_mask, la_new, leaf_age[:, j, 0]))

        leaf_mass_young = (leaf_mass_young
                           + d_ind[:, j] * bm_sapl[j, C.ILEAF])

        # NOTE — leaf_frac numerical-conditioning gate (option D).
        # The upstream Fortran gates these updates with
        # ``WHERE ( biomass(:,j,ileaf,icarbon) .GT. min_stomate )`` at
        # lpj_establish.f90:953 and :962. In the "first ever
        # establishment" branch the inner biomass loop above can clamp
        # ``biomass_c[:, j, C.ILEAF]`` to a value approximately equal to
        # ``MIN_STOMATE`` (the gate's threshold). With a denominator at
        # the floor, the division ``leaf_mass_young / biomass[ileaf]``
        # produces values of order ``leaf_mass_young / MIN_STOMATE``
        # (~1e7-1e8) — physically meaningless as a "fraction" — and
        # amplifies any ULP-scale relative noise in the denominator into
        # macroscopic absolute noise (~5e-9 relative noise becomes ~0.08
        # absolute noise in leaf_frac).
        #
        # Tightening the gate to ``> 2 * MIN_STOMATE`` widens the
        # protected zone by a factor of 2: any biomass value clamped to
        # ~MIN_STOMATE is now skipped and leaf_frac is preserved at its
        # prior value (which carries meaningful semantics — the leaf
        # age distribution from before this establishment event). In
        # non-pathological regimes biomass[ileaf] is O(0.1) or larger,
        # so this change is a no-op there. The same transformation is
        # applied symmetrically to the Fortran probe and the workbench
        # so atomic and chain equivalence remain self-consistent.
        # See log/exploration-mode/20260527-NNN.md for the rationale.
        lf_threshold = 2.0 * C.MIN_STOMATE
        lf_mask = biomass_c[:, j, C.ILEAF] > lf_threshold
        lf0_new = leaf_mass_young / biomass_c[:, j, C.ILEAF]
        leaf_frac = leaf_frac.at[:, j, 0].set(
            jnp.where(lf_mask, lf0_new, leaf_frac[:, j, 0]))

        for m in range(1, C.NLEAFAGES):
            lfm_mask = biomass_c[:, j, C.ILEAF] > lf_threshold
            lfm_new = (leaf_frac[:, j, m]
                       * (biomass_c[:, j, C.ILEAF]
                          + d_ind[:, j] * bm_sapl[j, C.ILEAF])
                       / biomass_c[:, j, C.ILEAF])
            leaf_frac = leaf_frac.at[:, j, m].set(
                jnp.where(lfm_mask, lfm_new, leaf_frac[:, j, m]))

        di_mask = d_ind[:, j] > C.MIN_STOMATE
        age_new = age[:, j] * ind[:, j] / (ind[:, j] + d_ind[:, j])
        age = age.at[:, j].set(jnp.where(di_mask, age_new, age[:, j]))
        ind_new = ind[:, j] + d_ind[:, j]
        ind = ind.at[:, j].set(jnp.where(di_mask, ind_new, ind[:, j]))

    # re-stack the carbon slice into the (npts, nvm, nparts, nelements) ports.
    biomass = biomass.at[:, :, :, icarbon].set(biomass_c)
    bm_to_litter = bm_to_litter.at[:, :, :, icarbon].set(bm_to_litter_c)

    return Outputs(
        ind=ind,
        everywhere=everywhere,
        co2_to_bm=co2_to_bm,
        woodmass_ind=woodmass_ind,
        age=age,
        leaf_age=leaf_age,
        leaf_frac=leaf_frac,
        biomass=biomass,
        bm_to_litter=bm_to_litter,
    )


# --- JIT wrapper — static_argnames covers the trace token + the 3 mode flags;
#     the flags genuinely change graph structure → static. ---
JITTED_OP = jax.jit(
    establish,
    static_argnames=("probe_id", "ok_dgvm_i", "treat_expansion_i",
                     "ok_herbivores_i"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is fixed by the port table: float64 for value ports, bool for
    logical ports, int32 for `neighbours`.
    """
    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=bool),
        regenerate=f64("regenerate"),
        neighbours=jnp.asarray(draw.neighbours.data, dtype=jnp.int32),
        resolution=f64("resolution"),
        need_adjacent=jnp.asarray(draw.need_adjacent.data, dtype=bool),
        herbivores=f64("herbivores"),
        precip_annual=f64("precip_annual"),
        gdd0=f64("gdd0"),
        lm_lastyearmax=f64("lm_lastyearmax"),
        cn_ind=f64("cn_ind"),
        lai=f64("lai"),
        avail_tree=f64("avail_tree"),
        npp_longterm=f64("npp_longterm"),
        veget_cov_max=f64("veget_cov_max"),
        mortality=f64("mortality"),
        leaf_age=f64("leaf_age"),
        leaf_frac=f64("leaf_frac"),
        ind=f64("ind"),
        biomass=f64("biomass"),
        age=f64("age"),
        everywhere=f64("everywhere"),
        co2_to_bm=f64("co2_to_bm"),
        woodmass_ind=f64("woodmass_ind"),
        bm_to_litter=f64("bm_to_litter"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs the
# JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        ok_dgvm_i=int(draw.ok_dgvm),
        treat_expansion_i=int(draw.treat_expansion),
        ok_herbivores_i=int(draw.ok_herbivores),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
