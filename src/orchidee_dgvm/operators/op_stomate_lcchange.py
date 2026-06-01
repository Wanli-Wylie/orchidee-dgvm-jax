"""jax_op.py — JAX-candidate re-implementation of ORCHIDEE `stomate_lcchange`.

Operator-target (writing-jax round-001, `target.md §1`):

    lcchange_main @ source/orchidee/ORCHIDEE/src_stomate/stomate_lcchange.f90
    :76-376 @ commit 79e97066f747f84894ecdbcbda0d54f9f7db5d18

Single-SUBROUTINE target (`grep -n "SUBROUTINE " stomate_lcchange.f90` reports
only `lcchange_main`). The body issues no `CALL`; there are no source helper
SUBROUTINEs to embed (`locality.md §5` is a declared null).

Behavior commitment (`target.md §5`): this JAX op, on inputs drawn from the
exploring-distributions round-001 sampler, reproduces the probing-fortran
round-002 source-faithful probe's output within the configured per-port
tolerance. The JAX body is derived line-mappably from the ORCHIDEE
source-of-record; the closed G round-003 `jax_op.py` was non-authoritative
legacy context only (`target.md §5.2`).

Pattern-catalog composition (`locality.md §3.1`, six-family alphabet):

    lcchange = B5 ∘ F2 ∘ D1 ∘ A5

  - A5  per-PFT columnwise arithmetic — the `DO j=2,nvm` body, static-unrolled
        over `Closures.NVM` (a `pinned` physical-semantic axis).
  - D1  per-(cell,PFT) data predicates — `delta_veg(j) > min_stomate` /
        `< -min_stomate`, `veget_cov_max_old(i,j) < min_stomate`,
        `veget_cov_max_new(i,j) < min_stomate` — realized as `jnp.where`.
        The operator has NO discrete mode flag; every branch is a per-cell
        data predicate (probing-fortran round-002 response.md §8 note 1).
  - F2  masked donor reduction + conservation manifold — `delta_veg_sum =
        SUM(delta_veg, MASK=delta_veg<0)` and the dilution accumulations.
  - B5  fixed-shift age-chain conveyor — the `DO l=0,8` / `DO l=0,98`
        product-pool decade/century conveyors, vectorized as array shifts.

Shape-axis encoding (`target.md §1.3` per-axis inference rule):

  - `npts`  spatial-extent, `oracle-promise: runtime-generic` — read from
            `.shape[0]` at trace time; NOT in `Closures`. The op is the same
            mechanism at any npts; the per-cell loop carries no cross-cell
            dependency, so the body is one whole-array broadcast over npts.
  - `nvm`   physical-semantic, `oracle-promise: pinned` — `Closures.NVM = 13`,
            a static deployment commitment (ORCHIDEE 2.0 standard 13-PFT). The
            source binds nvm at runtime via getin_p('NVM'); this candidate
            pins it. The divergence (codebase-binding runtime vs
            oracle-promise pinned) is recorded in response.md §1.
  - `nparts, nelements, nleafages, nlitt, nlevs, ncarb` and the four
            product-pool age extents (10/100/0:10/0:100): physical-semantic,
            `oracle-promise: preserved-as-source` — each is a source-`PARAMETER`
            (or source body literal); each is a `Closures` static extent,
            bound exactly as the source binds it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_stomate_lcchange import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 26 ports (6 INTENT(out) + 20 INTENT(inout)) in the
# round-002 probe's stdout-emission order. Vendored from the original
# `alignment_run.py` `OUTPUT_PORTS` constant so the port list lives next to the
# op rather than in a harness.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "convflux", "cflux_prod10", "cflux_prod100", "convfluxpft",
    "fDeforestToProduct", "fLulccResidue", "biomass", "ind", "age",
    "PFTpresent", "senescence", "when_growthinit", "everywhere", "co2_to_bm",
    "bm_to_litter", "turnover_daily", "cn_ind", "flux10", "flux100",
    "prod10", "prod100", "leaf_frac", "npp_longterm", "lm_lastyearmax",
    "litter", "carbon",
)
LOGICAL_OUTPUT_PORTS: frozenset[str] = frozenset({"PFTpresent", "senescence"})


# ===========================================================================
# Closures — module-scope numeric closure the source body reads from sibling
# Fortran modules, lowered to ClassVar attributes (`locality.md §3.2 / §6`,
# Pattern A — compile-time class-attribute bake). Per-row source provenance
# inherited from the probing-fortran round-002 oracle.md §3 (the round-002
# probe's `MODULE lcchange_closure`, which lowers the same symbols).
# ===========================================================================
class Closures:
    """Lowered closure for `lcchange_main`. Pattern A (`locality.md §6.1`).

    Deployment witnessed: ORCHIDEE 2.0 standard 13-PFT configuration. The
    `lcchange_main` body reads only shape constants, biomass-component indices,
    physical scalars, and `one_year` from sibling modules — no PFT-indexed
    tables (the body reads no `coeff_lcchange_*`, `is_tree`, or `cn_sapl`...).

    NOTE: the round-002 probe's `MODULE lcchange_closure` lowers `is_tree`,
    `cn_sapl`, `coeff_lcchange_1/10/100` as well — but those are read by the
    `lcchange_main` body at `:218,:221,:297-300`. They ARE read; see the
    PFT-table block below.
    """

    # --- physical-semantic shape-axis extents ------------------------------
    # NVM: pinned (oracle-promise: pinned). Source binds it at runtime via
    # getin_p('NVM'); SAVE default 13 at pft_parameters_var.f90:37. The bake
    # is an explicit deployment commitment (target.md §1.3 rule 2).
    NVM: ClassVar[int] = 13          # PFT count       — pft_parameters_var.f90:37
    # preserved-as-source: each is a source-`PARAMETER`, bound as the source binds it.
    NPARTS: ClassVar[int] = 8        # biomass parts   — constantes_var.f90:161
    NELEMENTS: ClassVar[int] = 1     # biomass elements— constantes_var.f90:185
    NLEAFAGES: ClassVar[int] = 4     # leaf-age classes— constantes_var.f90:150
    NLITT: ClassVar[int] = 2         # litter pools    — constantes_var.f90:176
    NLEVS: ClassVar[int] = 2         # litter levels   — constantes_var.f90:171
    NCARB: ClassVar[int] = 3         # soil-carbon pools — constantes_var.f90:182
    # product-pool age extents — source body literals (DO l=0,8 / DO l=0,98).
    FLUX10_AGES: ClassVar[int] = 10      # flux10  DIMENSION(npts,10)
    FLUX100_AGES: ClassVar[int] = 100    # flux100 DIMENSION(npts,100)
    PROD10_AGES: ClassVar[int] = 11      # prod10  DIMENSION(npts,0:10)
    PROD100_AGES: ClassVar[int] = 101    # prod100 DIMENSION(npts,0:100)

    # --- biomass-component indices (Fortran 1-based -> Python 0-based) -------
    # Source: constantes_var.f90:153-160, :186. Comment carries the source
    # 1-based value for the reader.
    ILEAF: ClassVar[int] = 0         # Fortran ileaf       = 1  — constantes_var.f90:153
    ISAPABOVE: ClassVar[int] = 1     # Fortran isapabove   = 2  — constantes_var.f90:154
    ISAPBELOW: ClassVar[int] = 2     # Fortran isapbelow   = 3  — constantes_var.f90:155
    IHEARTABOVE: ClassVar[int] = 3   # Fortran iheartabove = 4  — constantes_var.f90:156
    IHEARTBELOW: ClassVar[int] = 4   # Fortran iheartbelow = 5  — constantes_var.f90:157
    IROOT: ClassVar[int] = 5         # Fortran iroot       = 6  — constantes_var.f90:158
    IFRUIT: ClassVar[int] = 6        # Fortran ifruit      = 7  — constantes_var.f90:159
    ICARBRES: ClassVar[int] = 7      # Fortran icarbres    = 8  — constantes_var.f90:160
    ICARBON: ClassVar[int] = 0       # Fortran icarbon     = 1  — constantes_var.f90:186

    # --- physical / numerical scalar constants ------------------------------
    # Source: constantes_var.f90. Definitional / source-literal parameter
    # assignments (not shape axes; `locality.md §3.2` unconditional lowering).
    ZERO: ClassVar[float] = 0.0              # constantes_var.f90:218
    UN: ClassVar[float] = 1.0               # constantes_var.f90:220
    MIN_STOMATE: ClassVar[float] = 1.0e-8   # constantes_var.f90:130
    LARGE_VALUE: ClassVar[float] = 1.0e33   # constantes_var.f90:131
    UNDEF: ClassVar[float] = -9999.0        # constantes_var.f90:125
    # npp_longterm_init: SAVE default 10. at constantes_var.f90:762
    # (getin_p('NPP_LONGTERM_INIT') namelist-overridable; in-source default baked).
    NPP_LONGTERM_INIT: ClassVar[float] = 10.0   # constantes_var.f90:762
    # one_year: runtime-derived (round-kind 3). REAL one_year at time.f90:77,
    # set by ioget_calendar; default Gregorian calendar value 365.2425
    # (IOIPSL calendar.f90:70). Baked under the default-calendar assumption,
    # matching the round-002 probe (its oracle.md §3.5).
    ONE_YEAR: ClassVar[float] = 365.2425    # time.f90:77 + calendar.f90:70

    # --- PFT (nvm-shaped) closure tables ------------------------------------
    # Deployment: ORCHIDEE 2.0 standard 13-PFT, identity pft_to_mtc.
    # Values inherited verbatim from probing-fortran round-002 oracle.md §3.6
    # (the round-002 probe's `MODULE lcchange_closure`, which derives them from
    # the cited source spans). Parameter assignments (not shape axes).
    #
    # is_tree(j): pft_parameters.f90:341-344, is_tree = leaf_tab<=2 with
    #   leaf_tab = leaf_tab_mtc = (/4,1,1,2,1,1,2,1,2,3,3,3,3/)
    #   => F,T,T,T,T,T,T,T,T,F,F,F,F. Read at body line :218.
    IS_TREE: ClassVar[tuple] = (
        False, True, True, True, True, True, True, True, True,
        False, False, False, False,
    )
    # cn_sapl(j): stomate_data.f90:348-363 — cn_sapl_init (=0.5) if is_tree(j)
    #   else 1.0 => (/1.0, 0.5×8, 1.0×4/). Read at body line :221.
    CN_SAPL: ClassVar[tuple] = (
        1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        1.0, 1.0, 1.0, 1.0,
    )
    # coeff_lcchange_1/10/100(j): pft_parameters.f90:476-478 from the MTC
    #   tables constantes_mtc.f90:486-496 (identity pft_to_mtc). undef (-9999)
    #   at Fortran index 1; the body's DO j=2,nvm never reads j=1, so the
    #   sentinel is never consumed. Read at body lines :297-300. Each tuple is
    #   the MTC table transcribed verbatim from constantes_mtc.f90, 0-indexed.
    #   coeff_lcchange_1_mtc  — constantes_mtc.f90:487-488
    COEFF_LCCHANGE_1: ClassVar[tuple] = (
        -9999.0, 0.897, 0.897, 0.597, 0.597, 0.597, 0.597,
        0.597, 0.597, 0.597, 0.597, 0.597, 0.597,
    )
    #   coeff_lcchange_10_mtc — constantes_mtc.f90:491-492
    #   (/undef, 0.103, 0.103, 0.299×7, 0.403, 0.299, 0.403/)
    COEFF_LCCHANGE_10: ClassVar[tuple] = (
        -9999.0, 0.103, 0.103, 0.299, 0.299, 0.299, 0.299,
        0.299, 0.299, 0.299, 0.403, 0.299, 0.403,
    )
    #   coeff_lcchange_100_mtc — constantes_mtc.f90:495-496
    #   (/undef, 0.0, 0.0, 0.104×7, 0.0, 0.104, 0.0/)
    COEFF_LCCHANGE_100: ClassVar[tuple] = (
        -9999.0, 0.0, 0.0, 0.104, 0.104, 0.104, 0.104,
        0.104, 0.104, 0.104, 0.0, 0.104, 0.0,
    )


# ===========================================================================
# Typed pytree I/O — `Inputs` / `Outputs` frozen dataclasses registered as JAX
# pytrees (`protocol.md §3.1`, `workspace.md §5`). Plain `@dataclass(frozen=True)`
# + manual `jax.tree_util.register_dataclass` — the reference convention.
#
# INTENT(inout) port naming: SHARED NAME across Inputs and Outputs (the
# `establish` closed-bundle convention, `workspace.md §5.5`) — source port
# names preserved verbatim.
# ===========================================================================
@dataclass(frozen=True)
class Inputs:
    """Input port surface of `lcchange_main` — 3 INTENT(in) + 20 INTENT(inout)
    ports (the 6 INTENT(out) ports are not on `Inputs`). `dt_days` is a scalar
    field of `Inputs` (closed-bundle convention for `dt`; `target.md §7.8`).

    Per-field: shape spec (axis-key tuple), expected dtype, source INTENT line.
    All value ports are float64; logical ports bool. No int ports.
    """

    # header scalar
    dt_days: jax.Array          # ()                                  :91  REAL

    # INTENT(in)
    bm_sapl: jax.Array          # (nvm, nparts, nelements)            :93  REAL
    veget_cov_max_old: jax.Array  # (npts, nvm)                       :95  REAL
    veget_cov_max_new: jax.Array  # (npts, nvm)                       :97  REAL

    # INTENT(inout) — read-and-mutated; also fields of Outputs
    biomass: jax.Array          # (npts, nvm, nparts, nelements)      :117 REAL
    ind: jax.Array              # (npts, nvm)                         :118 REAL
    age: jax.Array              # (npts, nvm)                         :119 REAL
    PFTpresent: jax.Array       # (npts, nvm)                         :122 LOGICAL
    senescence: jax.Array       # (npts, nvm)                         :120 LOGICAL
    when_growthinit: jax.Array  # (npts, nvm)                         :125 REAL
    everywhere: jax.Array       # (npts, nvm)                         :123 REAL
    co2_to_bm: jax.Array        # (npts, nvm)                         :127 REAL
    bm_to_litter: jax.Array     # (npts, nvm, nparts, nelements)      :129 REAL
    turnover_daily: jax.Array   # (npts, nvm, nparts, nelements)      :108 REAL
    cn_ind: jax.Array           # (npts, nvm)                         :131 REAL
    flux10: jax.Array           # (npts, 10)                          :141 REAL
    flux100: jax.Array          # (npts, 100)                         :143 REAL
    prod10: jax.Array           # (npts, 0:10) -> (npts, 11)          :133 REAL
    prod100: jax.Array          # (npts, 0:100) -> (npts, 101)        :137 REAL
    leaf_frac: jax.Array        # (npts, nvm, nleafages)              :145 REAL
    npp_longterm: jax.Array     # (npts, nvm)                         :149 REAL
    lm_lastyearmax: jax.Array   # (npts, nvm)                         :147 REAL
    litter: jax.Array           # (npts, nlitt, nvm, nlevs, nelements):151 REAL
    carbon: jax.Array           # (npts, ncarb, nvm)                  :153 REAL


@dataclass(frozen=True)
class Outputs:
    """Output port surface of `lcchange_main` — 6 INTENT(out) + 20 INTENT(inout)
    ports re-emitted post-update = 26 fields. Order matches the round-002
    probe's stdout marker emit order (oracle.md §4.4): INTENT(out) first.
    """

    # INTENT(out)
    convflux: jax.Array         # (npts,)                             :102 REAL
    cflux_prod10: jax.Array     # (npts,)                             :104 REAL
    cflux_prod100: jax.Array    # (npts,)                             :106 REAL
    convfluxpft: jax.Array      # (npts, nvm)                         :109 REAL
    fDeforestToProduct: jax.Array  # (npts, nvm)                      :111 REAL
    fLulccResidue: jax.Array    # (npts, nvm)                         :113 REAL

    # INTENT(inout) re-emitted
    biomass: jax.Array          # (npts, nvm, nparts, nelements)      :117
    ind: jax.Array              # (npts, nvm)                         :118
    age: jax.Array              # (npts, nvm)                         :119
    PFTpresent: jax.Array       # (npts, nvm)                         :122 LOGICAL
    senescence: jax.Array       # (npts, nvm)                         :120 LOGICAL
    when_growthinit: jax.Array  # (npts, nvm)                         :125
    everywhere: jax.Array       # (npts, nvm)                         :123
    co2_to_bm: jax.Array        # (npts, nvm)                         :127
    bm_to_litter: jax.Array     # (npts, nvm, nparts, nelements)      :129
    turnover_daily: jax.Array   # (npts, nvm, nparts, nelements)      :108
    cn_ind: jax.Array           # (npts, nvm)                         :131
    flux10: jax.Array           # (npts, 10)                          :141
    flux100: jax.Array          # (npts, 100)                         :143
    prod10: jax.Array           # (npts, 11)                          :133
    prod100: jax.Array          # (npts, 101)                         :137
    leaf_frac: jax.Array        # (npts, nvm, nleafages)              :145
    npp_longterm: jax.Array     # (npts, nvm)                         :149
    lm_lastyearmax: jax.Array   # (npts, nvm)                         :147
    litter: jax.Array           # (npts, nlitt, nvm, nlevs, nelements):151
    carbon: jax.Array           # (npts, ncarb, nvm)                  :153


# --- mandatory pytree registration (`protocol.md §3.1`, `workspace.md §5.4`) --
# data_fields lists every field in declaration order; meta_fields empty.
_INPUTS_FIELDS = [f.name for f in fields(Inputs)]
_OUTPUTS_FIELDS = [f.name for f in fields(Outputs)]
jax.tree_util.register_dataclass(Inputs, data_fields=_INPUTS_FIELDS, meta_fields=[])
jax.tree_util.register_dataclass(Outputs, data_fields=_OUTPUTS_FIELDS, meta_fields=[])


# ===========================================================================
# main operator — `def stomate_lcchange(inputs, **params) -> Outputs`
# JIT-compatible (`build.md §6.1`). The operator has no mode flag; `**params`
# carries only the trace-only `probe_id` token (`target.md §7.9`).
# ===========================================================================
def stomate_lcchange(inputs: Inputs, **params) -> Outputs:
    """Re-implementation of `lcchange_main` (`stomate_lcchange.f90:76-376`).

    `**params`: `probe_id` (trace-only token, not consumed by the body).

    The per-cell loop `DO i=1,npts` (:191-363) carries NO cross-cell
    dependency — every cell reads/writes only its own slot. The body is
    therefore written as a whole-array broadcast over the leading `npts` axis
    (`locality.md §3.4` whole-array-broadcast form); no `vmap`, no `lax.scan`
    over npts. The `DO j=2,nvm` loops are static-unrolled over `Closures.NVM`
    (`locality.md §3.4` static-unroll form — NVM is a `Closures` identity
    extent, the body indexes per-`j`).
    """
    _ = params.get("probe_id", None)  # trace-only token; body never reads it

    C = Closures
    NVM = C.NVM
    NPARTS = C.NPARTS
    NELEMENTS = C.NELEMENTS
    eps = C.MIN_STOMATE

    dt_days = inputs.dt_days
    vco_old = inputs.veget_cov_max_old        # (npts, nvm)
    vco_new = inputs.veget_cov_max_new        # (npts, nvm)
    bm_sapl = inputs.bm_sapl                  # (nvm, nparts, nelements)

    npts = vco_old.shape[0]                   # spatial-extent — read from .shape

    # mutable working copies of the INTENT(inout) state
    biomass = inputs.biomass
    ind = inputs.ind
    age = inputs.age
    PFTpresent = inputs.PFTpresent
    senescence = inputs.senescence
    when_growthinit = inputs.when_growthinit
    everywhere = inputs.everywhere
    co2_to_bm = inputs.co2_to_bm
    bm_to_litter = inputs.bm_to_litter
    turnover_daily = inputs.turnover_daily
    cn_ind = inputs.cn_ind
    flux10 = inputs.flux10
    flux100 = inputs.flux100
    prod10 = inputs.prod10
    prod100 = inputs.prod100
    leaf_frac = inputs.leaf_frac
    npp_longterm = inputs.npp_longterm
    lm_lastyearmax = inputs.lm_lastyearmax
    litter = inputs.litter
    carbon = inputs.carbon

    # --- 1. initialization (:175-185) --------------------------------------
    # prod10(:,0)=zero; prod100(:,0)=zero  (:175-176)
    prod10 = prod10.at[:, 0].set(C.ZERO)
    prod100 = prod100.at[:, 0].set(C.ZERO)
    # convflux/convfluxpft/cflux_prod10/cflux_prod100/fDeforest*/fLulcc* = zero
    convflux = jnp.zeros((npts,), dtype=jnp.float64)              # :178
    convfluxpft = jnp.zeros((npts, NVM), dtype=jnp.float64)       # :179
    cflux_prod10 = jnp.zeros((npts,), dtype=jnp.float64)          # :180
    cflux_prod100 = jnp.zeros((npts,), dtype=jnp.float64)         # :181
    fDeforestToProduct = jnp.zeros((npts, NVM), dtype=jnp.float64)  # :184
    fLulccResidue = jnp.zeros((npts, NVM), dtype=jnp.float64)       # :185
    # delta_ind(:,:) = zero  (:182) — local; delta_veg local (:183), above local (:177)

    # --- 3.1 per-cell delta_veg + donor sum (:194-195) ---------------------
    # delta_veg(:) = veget_cov_max_new(i,:) - veget_cov_max_old(i,:)
    delta_veg = vco_new - vco_old                                # (npts, nvm)
    # delta_veg_sum = SUM(delta_veg, MASK=delta_veg < 0.)  — F2 masked reduction
    # NOTE the source mask is delta_veg < 0. (strict, against literal 0.,
    # NOT against -min_stomate).
    delta_veg_sum = jnp.sum(
        jnp.where(delta_veg < 0.0, delta_veg, 0.0), axis=1, keepdims=True
    )                                                            # (npts, 1)

    # --- 3.2 dilution from decreasing PFTs (:202-208) ----------------------
    # DO j=2,nvm:  IF (delta_veg(j) < -min_stomate) accumulate dilu_* and
    # biomass_loss, each weighted delta_veg(j)/delta_veg_sum.
    # dec_mask is per-(cell,PFT); j=1 (Python slot 0) excluded by the DO j=2,nvm
    # loop bound. D1 per-cell predicate -> jnp.where.
    pft_idx = jnp.arange(NVM)
    j_ge_2 = (pft_idx >= 1)[None, :]                             # (1, nvm)  Python slot>=1
    dec_mask = (delta_veg < -eps) & j_ge_2                       # (npts, nvm)
    # weight w(i,j) = delta_veg(i,j)/delta_veg_sum(i) where dec_mask, else 0.
    # delta_veg_sum is strictly < 0 whenever any PFT decreases, so for any
    # decreasing PFT delta_veg_sum != 0 (it includes that PFT's own term).
    safe_sum = jnp.where(delta_veg_sum == 0.0, 1.0, delta_veg_sum)
    w = jnp.where(dec_mask, delta_veg / safe_sum, 0.0)           # (npts, nvm)

    # dilu_lit(i,:,:,:) = SUM_j w(i,j) * litter(i,:,j,:,:)
    #   litter axes (npts, nlitt, nvm, nlevs, nelements); contract over nvm.
    # w broadcast to (npts, 1, nvm, 1, 1).
    dilu_lit = jnp.sum(
        w[:, None, :, None, None] * litter, axis=2
    )                                                # (npts, nlitt, nlevs, nelements)
    # dilu_soil_carbon(i,:) = SUM_j w(i,j) * carbon(i,:,j)
    #   carbon axes (npts, ncarb, nvm); contract over nvm.
    dilu_soil_carbon = jnp.sum(
        w[:, None, :] * carbon, axis=2
    )                                                # (npts, ncarb)
    # biomass_loss(i,:,:) = SUM_j w(i,j) * biomass(i,j,:,:)
    #   biomass axes (npts, nvm, nparts, nelements); contract over nvm.
    biomass_loss = jnp.sum(
        w[:, :, None, None] * biomass, axis=1
    )                                                # (npts, nparts, nelements)

    # --- 3.3 per-PFT increase / else branch (:211-329) ---------------------
    # Static unroll over j = 1 .. NVM-1 (Fortran DO j=2,nvm). Each j updates
    # only its own slot; no cross-j dependency.
    one_over_new = lambda j: 1.0 / jnp.where(
        vco_new[:, j] <= 0.0, 1.0, vco_new[:, j]
    )  # safe reciprocal of veget_cov_max_new for cell-vector at PFT j

    for j in range(1, NVM):
        dv = delta_veg[:, j]                         # (npts,) delta_veg(i,j)
        old_j = vco_old[:, j]                        # (npts,)
        new_j = vco_new[:, j]                        # (npts,)
        inc = dv > eps                               # D1 predicate (:214)
        # ---- 3.3.1 increase branch -------------------------------------
        # 3.3.1.1 new establishment when veget_cov_max_old(i,j) < min_stomate
        new_estab = inc & (old_j < eps)              # D1 predicate (:217)
        # cn_ind(i,j): cn_sapl(j) if is_tree(j) else un  (:218-224)
        # is_tree(j) is a per-PFT scalar (Closures table); the branch over it
        # is compile-time-resolvable at this unrolled j.
        cn_estab = C.CN_SAPL[j] if C.IS_TREE[j] else C.UN
        cn_ind_j = jnp.where(new_estab, cn_estab, cn_ind[:, j])
        # ind(i,j) = delta_veg(j)/cn_ind(i,j)  (:225)
        ind_j = jnp.where(new_estab, dv / cn_ind_j, ind[:, j])
        # PFTpresent=.TRUE.; everywhere=1.; senescence=.FALSE.; age=zero;
        # when_growthinit=large_value; leaf_frac(:,1)=1.0;
        # npp_longterm=npp_longterm_init; lm_lastyearmax=bm_sapl*ind  (:226-235)
        PFTpresent_j = jnp.where(new_estab, True, PFTpresent[:, j])
        everywhere_j = jnp.where(new_estab, 1.0, everywhere[:, j])
        senescence_j = jnp.where(new_estab, False, senescence[:, j])
        # age set to zero on new establishment, then later scaled (see :289)
        age_j = jnp.where(new_estab, C.ZERO, age[:, j])
        wgi_j = jnp.where(new_estab, C.LARGE_VALUE, when_growthinit[:, j])
        npp_j = jnp.where(new_estab, C.NPP_LONGTERM_INIT, npp_longterm[:, j])
        # leaf_frac(i,j,1)=1.0 — only leaf-age class 0 (Fortran index 1)
        lf_j0_new = jnp.where(new_estab, 1.0, leaf_frac[:, j, 0])
        # lm_lastyearmax = bm_sapl(j,ileaf,icarbon) * ind(i,j)
        lm_j = jnp.where(
            new_estab,
            bm_sapl[j, C.ILEAF, C.ICARBON] * ind_j,
            lm_lastyearmax[:, j],
        )

        # 3.3.1: IF (cn_ind(i,j) > min_stomate) delta_ind = delta_veg/cn_ind (:237-239)
        # cn_ind_j carries the (possibly updated) cn_ind value.
        di_active = inc & (cn_ind_j > eps)
        delta_ind_j = jnp.where(di_active, dv / cn_ind_j, 0.0)   # (npts,)

        # 3.3.1.2 biomass / co2_to_bm update over (k=1..nparts, l=1..nelements)
        # bm_new(i,l) = delta_ind(i,j) * bm_sapl(j,k,l)            (:247)
        # IF (veget_cov_max_old > min_stomate) AND (bm_new/delta_veg > biomass)
        #    bm_new = biomass * delta_veg                          (:248-253)
        # biomass(i,j,k,l) = (biomass*old + bm_new) / new          (:255)
        # co2_to_bm(i,j) += bm_new(i,icarbon)*dt_days/(one_year*new) (:256)
        old_pos = inc & (old_j > eps)                # (npts,) :248 predicate
        inv_new = one_over_new(j)                    # (npts,)  1/vco_new[:,j]
        # delta_veg used as divisor at :251 — only inside old_pos, where the
        # increase branch guarantees dv = delta_veg(j) > min_stomate > 0.
        safe_dv = jnp.where(jnp.abs(dv) < eps, 1.0, dv)

        biomass_j = biomass[:, j, :, :]              # (npts, nparts, nelements)
        # bm_new over all (k,l): delta_ind broadcast * bm_sapl[j]   (:247)
        bm_new_kl = delta_ind_j[:, None, None] * bm_sapl[j][None, :, :]
        # overestimate cap (:251-253): bm_new = biomass*delta_veg where
        #   old_pos AND (bm_new/delta_veg > biomass).
        cap_pred = old_pos[:, None, None] & (
            (bm_new_kl / safe_dv[:, None, None]) > biomass_j
        )
        bm_new_kl = jnp.where(cap_pred, biomass_j * dv[:, None, None], bm_new_kl)
        # biomass(i,j,k,l) = (biomass*old + bm_new) / new          (:255)
        biomass_j_upd = (
            biomass_j * old_j[:, None, None] + bm_new_kl
        ) * inv_new[:, None, None]
        biomass_j_new = jnp.where(
            inc[:, None, None], biomass_j_upd, biomass_j
        )
        # co2_to_bm(i,j) += SUM_k bm_new(i,k,icarbon)*dt_days/(one_year*new)
        #   the source accumulates inside DO k — one add per k.
        co2_inc = jnp.sum(bm_new_kl[:, :, C.ICARBON], axis=1) * dt_days / (
            C.ONE_YEAR * jnp.where(new_j <= 0.0, 1.0, new_j)
        )
        co2_to_bm_j = jnp.where(inc, co2_to_bm[:, j] + co2_inc, co2_to_bm[:, j])

        # 3.3.1.3 litter / carbon dilution + bm_to_litter input (:265-285)
        # litter(i,:,j,:,:) = (litter*old + dilu_lit*delta_veg)/new   (:265-266)
        litter_j = litter[:, :, j, :, :]             # (npts, nlitt, nlevs, nelements)
        litter_j_upd = (
            litter_j * old_j[:, None, None, None]
            + dilu_lit * dv[:, None, None, None]
        ) * inv_new[:, None, None, None]
        litter_j_new = jnp.where(inc[:, None, None, None], litter_j_upd, litter_j)
        # carbon(i,:,j) = (carbon*old + dilu_soil_carbon*delta_veg)/new (:269)
        carbon_j = carbon[:, :, j]                   # (npts, ncarb)
        carbon_j_upd = (
            carbon_j * old_j[:, None] + dilu_soil_carbon * dv[:, None]
        ) * inv_new[:, None]
        carbon_j_new = jnp.where(inc[:, None], carbon_j_upd, carbon_j)
        # bm_to_litter(i,j,part,l) for part in {isapbelow,iheartbelow,iroot,
        #   ifruit,icarbres,ileaf} (:274-285). NOTE the source formula:
        #   bm_to_litter = bm_to_litter*old + biomass_loss*delta_veg/new
        # — Fortran operator precedence: only the SECOND term is divided by new
        #   (the `/` binds to `biomass_loss(..)*delta_veg`, the first term
        #   `bm_to_litter*old` is NOT divided). Re-expressed faithfully below.
        b2l_j = bm_to_litter[:, j, :, :]             # (npts, nparts, nelements)
        loss_parts = biomass_loss                    # (npts, nparts, nelements)
        b2l_term2 = loss_parts * dv[:, None, None] * inv_new[:, None, None]
        b2l_j_full = b2l_j * old_j[:, None, None] + b2l_term2
        # only the six listed parts are written; isapabove (part 1) is NOT in
        # the list — it keeps its original value.
        written_parts = jnp.array(
            [p in (C.ISAPBELOW, C.IHEARTBELOW, C.IROOT, C.IFRUIT,
                   C.ICARBRES, C.ILEAF)
             for p in range(NPARTS)],
            dtype=bool,
        )                                            # (nparts,)
        b2l_j_sel = jnp.where(
            written_parts[None, :, None], b2l_j_full, b2l_j
        )
        b2l_j_new = jnp.where(inc[:, None, None], b2l_j_sel, b2l_j)
        # age(i,j) = age(i,j)*old/new   (:289) — note age was set to 0 on
        # new establishment at :229, so this scales the (possibly-zeroed) age.
        age_after_estab = age_j                      # carries :229 zeroing
        age_inc = jnp.where(inc, age_after_estab * old_j * inv_new, age_after_estab)

        # ---- 3.3.2 else branch (no change or decrease) (:292-327) -------
        # above = biomass(i,j,isapabove,icarbon)+biomass(i,j,iheartabove,icarbon)
        above = (
            biomass[:, j, C.ISAPABOVE, C.ICARBON]
            + biomass[:, j, C.IHEARTABOVE, C.ICARBON]
        )                                            # (npts,)  :296
        # convflux(i)        -= coeff_lcchange_1(j)*above*delta_veg(j)   :297
        # convfluxpft(i,j)   -= coeff_lcchange_1(j)*above*delta_veg(j)   :298
        # prod10(i,0)        -= coeff_lcchange_10(j)*above*delta_veg(j)  :299
        # prod100(i,0)       -= coeff_lcchange_100(j)*above*delta_veg(j) :300
        c1 = C.COEFF_LCCHANGE_1[j]
        c10 = C.COEFF_LCCHANGE_10[j]
        c100 = C.COEFF_LCCHANGE_100[j]
        else_b = ~inc                                # ELSE of IF(delta_veg>min_stomate)
        convflux_dec = c1 * above * dv               # the term subtracted
        prod10_0_dec = c10 * above * dv
        prod100_0_dec = c100 * above * dv
        # fDeforestToProduct(i,j) = -above*delta_veg(j)                  :302
        fdef_j = jnp.where(else_b, -above * dv, 0.0)
        # fLulccResidue(i,j) = -(sum of 6 below-biomass components)*delta_veg :303-308
        below_sum = (
            biomass[:, j, C.ISAPBELOW, C.ICARBON]
            + biomass[:, j, C.IHEARTBELOW, C.ICARBON]
            + biomass[:, j, C.IROOT, C.ICARBON]
            + biomass[:, j, C.IFRUIT, C.ICARBON]
            + biomass[:, j, C.ICARBRES, C.ICARBON]
            + biomass[:, j, C.ILEAF, C.ICARBON]
        )
        flulcc_j = jnp.where(else_b, -below_sum * dv, 0.0)

        # 3.3.2.2 total reduction when veget_cov_max_new(i,j) < min_stomate :311
        total_red = else_b & (new_j < eps)
        # ind=0; biomass(:,:)=0; PFTpresent=.FALSE.; senescence=.FALSE.;
        # age=0; when_growthinit=undef; everywhere=0; carbon(:,j)=0;
        # litter(:,j,:,:)=0; bm_to_litter(:,:)=0; turnover_daily(:,:)=0  :313-323
        # apply on top of the increase-branch results (which are inert here,
        # since inc and else_b are disjoint).

        # --- merge increase vs else for each port ---
        # ind
        ind_j2 = jnp.where(inc, ind_j, ind[:, j])
        ind_j2 = jnp.where(total_red, C.ZERO, ind_j2)
        # biomass
        biomass_j_m = jnp.where(inc[:, None, None], biomass_j_new, biomass_j)
        biomass_j_m = jnp.where(total_red[:, None, None], C.ZERO, biomass_j_m)
        # age
        age_j2 = jnp.where(inc, age_inc, age[:, j])
        age_j2 = jnp.where(total_red, C.ZERO, age_j2)
        # PFTpresent
        pftp_j2 = jnp.where(inc, PFTpresent_j, PFTpresent[:, j])
        pftp_j2 = jnp.where(total_red, False, pftp_j2)
        # senescence
        sen_j2 = jnp.where(inc, senescence_j, senescence[:, j])
        sen_j2 = jnp.where(total_red, False, sen_j2)
        # when_growthinit
        wgi_j2 = jnp.where(inc, wgi_j, when_growthinit[:, j])
        wgi_j2 = jnp.where(total_red, C.UNDEF, wgi_j2)
        # everywhere
        ew_j2 = jnp.where(inc, everywhere_j, everywhere[:, j])
        ew_j2 = jnp.where(total_red, C.ZERO, ew_j2)
        # carbon(i,:,j)
        carbon_j_m = jnp.where(inc[:, None], carbon_j_new, carbon_j)
        carbon_j_m = jnp.where(total_red[:, None], C.ZERO, carbon_j_m)
        # litter(i,:,j,:,:)
        litter_j_m = jnp.where(inc[:, None, None, None], litter_j_new, litter_j)
        litter_j_m = jnp.where(total_red[:, None, None, None], C.ZERO, litter_j_m)
        # bm_to_litter(i,j,:,:)
        b2l_j_m = jnp.where(inc[:, None, None], b2l_j_new, b2l_j)
        b2l_j_m = jnp.where(total_red[:, None, None], C.ZERO, b2l_j_m)
        # turnover_daily(i,j,:,:) — written only by total_red (else untouched)
        td_j = turnover_daily[:, j, :, :]
        td_j_m = jnp.where(total_red[:, None, None], C.ZERO, td_j)
        # co2_to_bm, cn_ind, leaf_frac, npp_longterm, lm_lastyearmax —
        # the else branch does NOT touch these; they keep increase-branch /
        # original values.
        co2_j2 = jnp.where(inc, co2_to_bm_j, co2_to_bm[:, j])
        cn_j2 = jnp.where(inc, cn_ind_j, cn_ind[:, j])
        lf_j0_2 = jnp.where(inc, lf_j0_new, leaf_frac[:, j, 0])
        npp_j2 = jnp.where(inc, npp_j, npp_longterm[:, j])
        lm_j2 = jnp.where(inc, lm_j, lm_lastyearmax[:, j])

        # --- write the per-j slot updates back ---
        ind = ind.at[:, j].set(ind_j2)
        biomass = biomass.at[:, j, :, :].set(biomass_j_m)
        age = age.at[:, j].set(age_j2)
        PFTpresent = PFTpresent.at[:, j].set(pftp_j2)
        senescence = senescence.at[:, j].set(sen_j2)
        when_growthinit = when_growthinit.at[:, j].set(wgi_j2)
        everywhere = everywhere.at[:, j].set(ew_j2)
        co2_to_bm = co2_to_bm.at[:, j].set(co2_j2)
        cn_ind = cn_ind.at[:, j].set(cn_j2)
        carbon = carbon.at[:, :, j].set(carbon_j_m)
        litter = litter.at[:, :, j, :, :].set(litter_j_m)
        bm_to_litter = bm_to_litter.at[:, j, :, :].set(b2l_j_m)
        turnover_daily = turnover_daily.at[:, j, :, :].set(td_j_m)
        leaf_frac = leaf_frac.at[:, j, 0].set(lf_j0_2)
        npp_longterm = npp_longterm.at[:, j].set(npp_j2)
        lm_lastyearmax = lm_lastyearmax.at[:, j].set(lm_j2)

        # convflux / convfluxpft / prod10(:,0) / prod100(:,0) accumulate
        # over j in the else branch (:297-300).
        convflux = convflux - jnp.where(else_b, convflux_dec, 0.0)
        convfluxpft = convfluxpft.at[:, j].add(
            -jnp.where(else_b, convflux_dec, 0.0)
        )
        prod10 = prod10.at[:, 0].add(-jnp.where(else_b, prod10_0_dec, 0.0))
        prod100 = prod100.at[:, 0].add(-jnp.where(else_b, prod100_0_dec, 0.0))
        fDeforestToProduct = fDeforestToProduct.at[:, j].set(fdef_j)
        fLulccResidue = fLulccResidue.at[:, j].set(flulcc_j)

    # --- 3.4 decade product-pool conveyor (:333-344) -----------------------
    # DO l=0,8: m=10-l (m = 10,9,...,2)
    #   cflux_prod10(i) += flux10(i,m)
    #   prod10(i,m)      = prod10(i,m-1) - flux10(i,m-1)
    #   flux10(i,m)      = flux10(i,m-1)
    #   IF (prod10(i,m) < 1.0) prod10(i,m) = zero
    # The loop reads index m-1 (a slot written only at the NEXT, smaller-m
    # iteration), so every read is of the ORIGINAL flux10/prod10. The body is
    # therefore a fixed-shift conveyor (B5) — vectorizable as array shifts.
    # Index map: flux10 DIMENSION(npts,10) Fortran 1-based -> flux10(i,k) is
    # Python flux10[:,k-1]; prod10 DIMENSION(npts,0:10) Fortran 0-based ->
    # prod10(i,k) is Python prod10[:,k]. m in {2..10}.
    flux10_orig = flux10
    prod10_pre = prod10            # carries the :299 accumulation at slot 0
    # cflux_prod10 += SUM_{m=2..10} flux10_orig(i,m)  -> Python flux10[:,1:10]
    cflux_prod10 = cflux_prod10 + jnp.sum(flux10_orig[:, 1:10], axis=1)  # :335
    # prod10(i,m) = prod10(i,m-1) - flux10(i,m-1), m=2..10
    #   prod10(i,m)   -> Python prod10[:,2:11];  prod10(i,m-1) -> prod10[:,1:10];
    #   flux10(i,m-1) -> Python flux10[:,0:9].
    prod10_shift = prod10_pre[:, 1:10] - flux10_orig[:, 0:9]      # :336
    prod10_shift = jnp.where(prod10_shift < 1.0, C.ZERO, prod10_shift)  # :339
    prod10 = prod10.at[:, 2:11].set(prod10_shift)
    # flux10(i,m) = flux10(i,m-1), m=2..10
    #   flux10(i,m) -> Python flux10[:,1:10]; flux10(i,m-1) -> flux10[:,0:9].
    flux10 = flux10.at[:, 1:10].set(flux10_orig[:, 0:9])          # :337
    # cflux_prod10(i) += flux10(i,1)  — Python flux10[:,0], ORIGINAL value :342
    cflux_prod10 = cflux_prod10 + flux10_orig[:, 0]
    # flux10(i,1) = 0.1*prod10(i,0)   — flux10(i,1)->flux10[:,0]; prod10(i,0)
    #   -> prod10_pre[:,0]  :343
    flux10 = flux10.at[:, 0].set(0.1 * prod10_pre[:, 0])
    # prod10(i,1) = prod10(i,0)       — prod10(i,1)->prod10[:,1]  :344
    prod10 = prod10.at[:, 1].set(prod10_pre[:, 0])

    # --- 3.5 century product-pool conveyor (:347-358) ----------------------
    # DO l=0,98: m=100-l (m = 100,99,...,2). Same fixed-shift structure.
    # flux100 DIMENSION(npts,100) 1-based -> flux100(i,k) = Python [:,k-1];
    # prod100 DIMENSION(npts,0:100) 0-based -> prod100(i,k) = Python [:,k].
    flux100_orig = flux100
    prod100_pre = prod100          # carries the :300 accumulation at slot 0
    # cflux_prod100 += SUM_{m=2..100} flux100_orig(i,m) -> Python flux100[:,1:100]
    cflux_prod100 = cflux_prod100 + jnp.sum(flux100_orig[:, 1:100], axis=1)  # :349
    # prod100(i,m) = prod100(i,m-1) - flux100(i,m-1), m=2..100
    #   prod100(i,m)->prod100[:,2:101]; prod100(i,m-1)->prod100[:,1:100];
    #   flux100(i,m-1)->flux100[:,0:99].
    prod100_shift = prod100_pre[:, 1:100] - flux100_orig[:, 0:99]  # :350
    prod100_shift = jnp.where(prod100_shift < 1.0, C.ZERO, prod100_shift)  # :353
    prod100 = prod100.at[:, 2:101].set(prod100_shift)
    # flux100(i,m) = flux100(i,m-1), m=2..100
    #   flux100(i,m)->flux100[:,1:100]; flux100(i,m-1)->flux100[:,0:99].
    flux100 = flux100.at[:, 1:100].set(flux100_orig[:, 0:99])     # :351
    # cflux_prod100(i) += flux100(i,1)  — Python flux100[:,0], ORIGINAL  :356
    cflux_prod100 = cflux_prod100 + flux100_orig[:, 0]
    # flux100(i,1) = 0.01*prod100(i,0)  :357
    flux100 = flux100.at[:, 0].set(0.01 * prod100_pre[:, 0])
    # prod100(i,1) = prod100(i,0)       :358
    prod100 = prod100.at[:, 1].set(prod100_pre[:, 0])
    # prod10(i,0)=zero; prod100(i,0)=zero  (:359-360)
    prod10 = prod10.at[:, 0].set(C.ZERO)
    prod100 = prod100.at[:, 0].set(C.ZERO)

    # --- 4. history scaling (:366-371) -------------------------------------
    # all six divided by one_year then multiplied by dt_days.
    scale = dt_days / C.ONE_YEAR
    convflux = convflux * scale
    convfluxpft = convfluxpft * scale
    fDeforestToProduct = fDeforestToProduct * scale
    fLulccResidue = fLulccResidue * scale
    cflux_prod10 = cflux_prod10 * scale
    cflux_prod100 = cflux_prod100 * scale

    return Outputs(
        convflux=convflux,
        cflux_prod10=cflux_prod10,
        cflux_prod100=cflux_prod100,
        convfluxpft=convfluxpft,
        fDeforestToProduct=fDeforestToProduct,
        fLulccResidue=fLulccResidue,
        biomass=biomass,
        ind=ind,
        age=age,
        PFTpresent=PFTpresent,
        senescence=senescence,
        when_growthinit=when_growthinit,
        everywhere=everywhere,
        co2_to_bm=co2_to_bm,
        bm_to_litter=bm_to_litter,
        turnover_daily=turnover_daily,
        cn_ind=cn_ind,
        flux10=flux10,
        flux100=flux100,
        prod10=prod10,
        prod100=prod100,
        leaf_frac=leaf_frac,
        npp_longterm=npp_longterm,
        lm_lastyearmax=lm_lastyearmax,
        litter=litter,
        carbon=carbon,
    )


# --- JIT wrapper — `probe_id` is a static trace-only token (no graph effect).
JITTED_OP = jax.jit(stomate_lcchange, static_argnames=("probe_id",))


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (Port ndarrays) into the JAX `Inputs` pytree.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is fixed by the port table: float64 for value ports, bool for the
    two logical ports (PFTpresent, senescence).
    """
    f64 = lambda a: jnp.asarray(a, dtype=jnp.float64)
    b = lambda a: jnp.asarray(a, dtype=bool)
    return Inputs(
        dt_days=jnp.asarray(float(draw.dt_days), dtype=jnp.float64),
        bm_sapl=f64(draw.bm_sapl.data),
        veget_cov_max_old=f64(draw.veget_cov_max_old.data),
        veget_cov_max_new=f64(draw.veget_cov_max_new.data),
        biomass=f64(draw.biomass.data),
        ind=f64(draw.ind.data),
        age=f64(draw.age.data),
        PFTpresent=b(draw.PFTpresent.data),
        senescence=b(draw.senescence.data),
        when_growthinit=f64(draw.when_growthinit.data),
        everywhere=f64(draw.everywhere.data),
        co2_to_bm=f64(draw.co2_to_bm.data),
        bm_to_litter=f64(draw.bm_to_litter.data),
        turnover_daily=f64(draw.turnover_daily.data),
        cn_ind=f64(draw.cn_ind.data),
        flux10=f64(draw.flux10.data),
        flux100=f64(draw.flux100.data),
        prod10=f64(draw.prod10.data),
        prod100=f64(draw.prod100.data),
        leaf_frac=f64(draw.leaf_frac.data),
        npp_longterm=f64(draw.npp_longterm.data),
        lm_lastyearmax=f64(draw.lm_lastyearmax.data),
        litter=f64(draw.litter.data),
        carbon=f64(draw.carbon.data),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs the
# JIT-compiled JAX op and returns one ndarray per declared output port.
#
# `mode_index` has no semantic effect on `lcchange_main` (the operator has no
# discrete mode flag); it is threaded through to the sampler for symmetry with
# the other seven orchidee.* atoms.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}.

    PFTpresent / senescence are emitted as bool arrays (their source declared
    dtype); the remaining 24 ports are float64.
    """
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(op_inputs, probe_id=f"lcchange.d{int(mode_index)}")
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
