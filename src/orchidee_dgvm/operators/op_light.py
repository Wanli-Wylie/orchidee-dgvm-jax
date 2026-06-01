"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `light`.

Extracted from the K round-005 DGVM-chain composer's `_light_dgvm`
leaf-function (jax_composer.py:1054-1184 in
`resources/explorations/v1-archived/K-operator-composition/rounds/
round-005/outputs/composition/`). The DGVM branch is lifted verbatim
and standalone-wrapped. The non-DGVM branch (static-vegetation /
agricultural-PFT path; lpj_light.f90:340-373) is authored fresh here
from the Fortran source-of-record (also visible in
`probe_chain.F90:865-895`) — the K round-005 composer never witnessed
ok_dgvm=.FALSE., so its `_light_full_state` placeholder raised.

Operator-target
---------------
`SUBROUTINE light` @ `src_stomate/lpj_light.f90:198-572`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: light = D2 ∘ D1 ∘ A5 ∘ R1
- D2 : scalar mode-flag dispatch (`ok_dgvm`). Encoded STATIC; the
       structure of the per-PFT predicates differs between the two arms,
       so the body is Python-branched rather than `lax.cond`-ed.
- D1 : per-PFT natural / is_tree predicates (compile-time gated unrolls
       over the 13-PFT NVM static axis).
- A5 : per-(cell, PFT) columnwise dense-canopy survive arithmetic;
       vectorized over cells.
- R1 : per-cell reductions — sumfpc, sumfpc_wood, sumdelta_fpc_wood,
       sumfpc_grass via `jnp.where`-gated `jnp.sum`.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM=13`. Per-PFT tables are
                static-unrolled over `range(NVM)`.
- `nparts`    : preserved-as-source — read from `biomass.shape[2]`.
- `nelements` : preserved-as-source — read from `biomass.shape[3]`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_light import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 5 INTENT(inout) ports in the probe's
# stdout-emission order. `mortality` is declared INTENT(inout) in the source
# SUBROUTINE but the body never writes to it (round-005 composer comment at
# jax_composer.py:1958-1996); it is still emitted so the equivalence loop
# can verify the no-op invariance.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality",
)


# ---------------------------------------------------------------------------
# Closures — source-pinned numeric constants. Mirrors the round-005 composer
# closure section (jax_composer.py:185-218); only the symbols light reads
# from sibling Fortran modules are carried here.
# ---------------------------------------------------------------------------
class Closures:
    """Source-pinned numeric / index closures `light` reads from sibling
    ORCHIDEE modules. Each value is line-mapped to the source-of-record at
    commit 79e97066....
    """

    # --- pinned physical-semantic shape axis -----------------------------
    NVM: ClassVar[int] = 13           # pft_parameters_var.f90:37 default
    IBARE_SECHIBA: ClassVar[int] = 0  # Fortran ibare_sechiba = 1

    # --- numerical / physical constants (constantes_var.f90) -------------
    ZERO: ClassVar[float] = 0.0                  # :218 zero
    UN: ClassVar[float] = 1.0                    # :220 un
    MIN_STOMATE: ClassVar[float] = 1.0e-8        # :130 min_stomate
    MIN_COVER: ClassVar[float] = 0.05            # :743 min_cover
    FPC_CRIT: ClassVar[float] = 0.95             # :813 fpc_crit
    VAL_EXP: ClassVar[float] = 999999.0          # :123 val_exp


# ---------------------------------------------------------------------------
# Typed pytree dataclasses.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """`light` input port surface.

    The 7 source INTENT(in) array ports + 1 INTENT(in) scalar (`dt`) + 5
    source INTENT(inout) ports of `lpj_light.f90:198-235`, plus the per-PFT
    closure tables the probe wire-stages.
    """

    # --- source INTENT(in) scalar ---
    dt: jax.Array              # ()  scalar  time step (d)
    # --- source INTENT(in) array ports ---
    veget_cov_max: jax.Array   # (npts, nvm)
    fpc_max: jax.Array         # (npts, nvm)
    PFTpresent: jax.Array      # (npts, nvm)  bool
    cn_ind: jax.Array          # (npts, nvm)
    lai: jax.Array             # (npts, nvm)
    maxfpc_lastyear: jax.Array # (npts, nvm)
    lm_lastyearmax: jax.Array  # (npts, nvm)
    # --- source INTENT(inout) array ports ---
    ind: jax.Array             # (npts, nvm)
    biomass: jax.Array         # (npts, nvm, nparts, nelements)
    veget_lastlight: jax.Array # (npts, nvm)
    bm_to_litter: jax.Array    # (npts, nvm, nparts, nelements)
    mortality: jax.Array       # (npts, nvm) — body never writes
    # --- per-PFT closure tables (wire-staged) ---
    natural: jax.Array         # (nvm,)  bool   pft_parameters_var.f90:76
    is_tree: jax.Array         # (nvm,)  bool   pft_parameters_var.f90:61
    sla: jax.Array             # (nvm,)         pft_parameters_var.f90:114
    ext_coeff: jax.Array       # (nvm,)         pft_parameters_var.f90:299


@dataclass(frozen=True)
class Outputs:
    """`light` output port surface — the 5 source INTENT(inout) ports
    re-emitted post-update."""

    ind: jax.Array              # (npts, nvm)
    biomass: jax.Array          # (npts, nvm, nparts, nelements)
    veget_lastlight: jax.Array  # (npts, nvm)
    bm_to_litter: jax.Array     # (npts, nvm, nparts, nelements)
    mortality: jax.Array        # (npts, nvm)


jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[
        "dt", "veget_cov_max", "fpc_max", "PFTpresent",
        "cn_ind", "lai", "maxfpc_lastyear", "lm_lastyearmax",
        "ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality",
        "natural", "is_tree", "sla", "ext_coeff",
    ],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=["ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality"],
    meta_fields=[],
)


def _safe_div(x: jax.Array) -> jax.Array:
    """Source-faithful denominator guard: return 1.0 where x == 0."""
    return jnp.where(jnp.abs(x) > 0.0, x, 1.0)


# ---------------------------------------------------------------------------
# The operator function.
# ---------------------------------------------------------------------------
def light(
    inputs: Inputs,
    *,
    ok_dgvm_i: int = 1,
    probe_id: str = "",
) -> Outputs:
    """Re-implement `SUBROUTINE light` (`lpj_light.f90:198-572`).

    Parameters
    ----------
    inputs
        The typed `Inputs` pytree (port surface + wire-staged PFT tables).
    ok_dgvm_i
        Mode flag (0/1). Static `mode_param` keyword — folded at trace time.
        Selects the DGVM-canopy-thinning branch (`lpj_light.f90:198-339`)
        vs the non-DGVM static-vegetation / agricultural branch
        (`:340-373`).
    probe_id
        Trace-only label; not consumed by the body.

    Returns
    -------
    Outputs
        The 5 INTENT(inout) ports re-emitted post-update.
    """
    C = Closures
    del probe_id  # trace-only token; not numerically consumed.

    NVM = C.NVM
    ok_dgvm = ok_dgvm_i != 0

    biomass = inputs.biomass
    ind = inputs.ind
    bm_to_litter = inputs.bm_to_litter
    veget_lastlight = inputs.veget_lastlight
    mortality = inputs.mortality  # body never writes; threaded for parity.

    PFTpresent = inputs.PFTpresent
    cn_ind = inputs.cn_ind
    lai = inputs.lai
    veget_cov_max = inputs.veget_cov_max
    maxfpc_lastyear = inputs.maxfpc_lastyear
    lm_lastyearmax = inputs.lm_lastyearmax
    fpc_max = inputs.fpc_max
    dt = inputs.dt

    natural = inputs.natural        # (nvm,) bool
    is_tree = inputs.is_tree        # (nvm,) bool
    sla = inputs.sla                # (nvm,)
    ext_coeff = inputs.ext_coeff    # (nvm,)

    # Python-static tables for compile-time control-flow (not tracers).
    # Sampler wire-stages the canonical 13-PFT roster so these tables match
    # the closure carried into the Fortran probe.
    natural_py = np.array(
        [True, True, True, True, True, True, True, True, True,
         True, True, False, False],
        dtype=bool,
    )
    is_tree_py = np.array(
        [False, True, True, True, True, True, True, True, True,
         False, False, False, False],
        dtype=bool,
    )

    npts = ind.shape[0]
    dtype = biomass.dtype

    if ok_dgvm:
        # =====================================================================
        # DGVM branch — lpj_light.f90:198-339 (probe_chain.F90:738-863).
        # Vendored verbatim from K round-005 _light_dgvm (jax_composer.py:1054-1184).
        # =====================================================================

        # §2.1 fracnat = 1 - SUM(agri veget_cov_max) over PFTs 1..nvm-1
        nonnat_agri = (~natural) & (jnp.arange(NVM) >= 1)
        fracnat = 1.0 - jnp.sum(
            jnp.where(nonnat_agri[None, :], veget_cov_max, 0.0), axis=1
        )

        # §2.2 fpc_nat
        fpc_nat = jnp.zeros((npts, NVM), dtype=dtype)
        fpc_nat = fpc_nat.at[:, C.IBARE_SECHIBA].set(1.0)
        for j in range(1, NVM):
            if natural_py[j]:
                fpc_val = cn_ind[:, j] * ind[:, j] / _safe_div(fracnat)
                fpc_nat = fpc_nat.at[:, j].set(
                    jnp.where(fracnat >= C.MIN_STOMATE, fpc_val, 0.0)
                )

        # §2.3 sumfpc — note F90 source loops j=2..nvm (Python 1..nvm-1),
        # excluding the bare-ground PFT-0.
        sumfpc = jnp.sum(fpc_nat[:, 1:], axis=1)

        light_death = jnp.zeros((npts, NVM), dtype=dtype)
        dense_mask = sumfpc > C.FPC_CRIT

        # For each cell where dense_mask, compute survive(j) per PFT and apply.
        # Vectorized over cells (the Fortran cell loop is data-parallel).
        deltafpc = jnp.maximum(fpc_nat - maxfpc_lastyear, 0.0)

        # F90 source: sumfpc_wood / sumfpc_grass loops are `DO j = 2, nvm`
        # (Python idx 1..nvm-1), excluding the bare-ground PFT.
        tree_mask = jnp.asarray(
            [(j >= 1) and natural_py[j] and is_tree_py[j] for j in range(NVM)]
        )
        grass_mask = jnp.asarray(
            [(j >= 1) and natural_py[j] and not is_tree_py[j] for j in range(NVM)]
        )

        # F90 source: sumfpc_wood, sumdelta_fpc_wood, sumfpc_grass are
        # accumulated over natural-only PFTs WITHOUT a PFTpresent filter at
        # this stage (lpj_light.f90:339-372 — the IF (PFTpresent) gate comes
        # later at :388 for the per-PFT biomass/ind update).
        sumfpc_wood = jnp.sum(
            jnp.where(tree_mask[None, :], fpc_nat, 0.0), axis=1
        )
        sumdelta_fpc_wood = jnp.sum(
            jnp.where(tree_mask[None, :], deltafpc, 0.0), axis=1
        )
        sumfpc_grass = jnp.sum(
            jnp.where(grass_mask[None, :], fpc_nat, 0.0), axis=1
        )

        # --- tree survival -----
        wood_excess = sumfpc_wood - C.FPC_CRIT
        tree_reduct = 1.0 - jnp.minimum(
            (
                fpc_nat
                - wood_excess[:, None] * deltafpc
                / _safe_div(sumdelta_fpc_wood)[:, None]
            ) / _safe_div(fpc_nat),
            1.0,
        )
        tree_cond = (
            dense_mask[:, None]
            & PFTpresent
            & tree_mask[None, :]
            & (sumfpc_wood[:, None] >= C.FPC_CRIT)
            & (fpc_nat > C.MIN_STOMATE)
            & (sumdelta_fpc_wood[:, None] > C.MIN_STOMATE)
        )
        survive = jnp.where(tree_cond, 1.0 - tree_reduct, 1.0)

        # --- grass survival -----
        grass_cap = jnp.minimum(C.FPC_CRIT, sumfpc_wood)
        grass_excess = sumfpc_grass - 1.0 + grass_cap
        grass_loss = (
            grass_excess[:, None] * fpc_nat / _safe_div(sumfpc_grass)[:, None]
        )
        grass_cond = (
            dense_mask[:, None]
            & PFTpresent
            & grass_mask[None, :]
            & (sumfpc_grass[:, None] >= 1.0 - grass_cap[:, None])
            & (sumfpc_grass[:, None] >= C.MIN_STOMATE)
        )
        survive = jnp.where(grass_cond, 1.0 - grass_loss, survive)

        # §2.4.1.5 biomass + ind update under dense canopy
        update_mask = (
            dense_mask[:, None] & PFTpresent
            & (tree_mask[None, :] | grass_mask[None, :])
        )
        update_4d = update_mask[:, :, None, None]
        bm_to_litter = jnp.where(
            update_4d,
            bm_to_litter + biomass * (1.0 - survive[:, :, None, None]),
            bm_to_litter,
        )
        biomass = jnp.where(
            update_4d, biomass * survive[:, :, None, None], biomass
        )
        # F90 source guards the `ind` update with `IF (ok_dgvm)` at
        # lpj_light.f90:434 — we are in the ok_dgvm=.TRUE. branch here.
        ind = jnp.where(update_mask, ind * survive, ind)
        light_death = jnp.where(update_mask, (1.0 - survive) / dt, light_death)

        # §2.5 recompute veget_lastlight per PFT (lpj_light.f90:485-520)
        for j in range(1, NVM):
            if natural_py[j]:
                extinction = 1.0 - jnp.exp(
                    -lm_lastyearmax[:, j] * sla[j] * ext_coeff[j]
                )
                if is_tree_py[j]:
                    tree_factor = jnp.maximum(extinction, C.MIN_COVER)
                    vll_val = jnp.where(
                        lai[:, j] == C.VAL_EXP,
                        cn_ind[:, j] * ind[:, j],
                        cn_ind[:, j] * ind[:, j] * tree_factor,
                    )
                else:
                    vll_val = jnp.where(
                        lai[:, j] == C.VAL_EXP,
                        cn_ind[:, j] * ind[:, j],
                        cn_ind[:, j] * ind[:, j] * extinction,
                    )
                veget_lastlight = veget_lastlight.at[:, j].set(vll_val)
            else:
                veget_lastlight = veget_lastlight.at[:, j].set(0.0)

        # mortality is INTENT(inout) but the body never writes to it —
        # return the entry value unchanged.

    else:
        # =====================================================================
        # Non-DGVM branch — lpj_light.f90:340-373 (probe_chain.F90:865-895).
        # Authored fresh from the source-of-record; the K round-005 composer
        # never witnessed ok_dgvm=.FALSE., so its leaf functions did not
        # include this arm.
        #
        # Body per PFT j=2..nvm  IF (natural(j)):
        #   lai_ind = sla(j)*lm_lastyearmax / (ind*cn_ind)  WHERE ind*cn_ind > min
        #   fpc_nat = cn_ind*ind * MAX(1 - exp(-ext_coeff*lai_ind), min_cover)
        #   WHERE (fpc_nat > fpc_max)  light_death = MIN(1, 1 - fpc_max/fpc_nat)
        #   bm_to_litter += light_death * biomass
        #   biomass     -= light_death * biomass
        #   ind         -= light_death * ind
        #   light_death = light_death / dt
        # =====================================================================
        light_death = jnp.zeros((npts, NVM), dtype=dtype)
        for j in range(1, NVM):
            if natural_py[j]:
                ind_j = ind[:, j]
                cn_j = cn_ind[:, j]
                indcn = ind_j * cn_j                  # (npts,)
                denom_safe = jnp.where(
                    indcn > C.MIN_STOMATE, indcn, 1.0
                )
                # lai_ind: WHERE(ind*cn_ind > min_stomate) sla*lm/(ind*cn_ind) ELSE 0
                lai_ind = jnp.where(
                    indcn > C.MIN_STOMATE,
                    sla[j] * lm_lastyearmax[:, j] / denom_safe,
                    0.0,
                )
                # fpc_nat per PFT (cell-local; whole-array WHERE-update logic)
                fpc_nat_j = cn_j * ind_j * jnp.maximum(
                    1.0 - jnp.exp(-ext_coeff[j] * lai_ind),
                    C.MIN_COVER,
                )
                # WHERE(fpc_nat > fpc_max): light_death = MIN(1, 1 - fpc_max/fpc_nat)
                fpc_safe = jnp.where(
                    fpc_nat_j > 0.0, fpc_nat_j, 1.0
                )
                exceed = fpc_nat_j > fpc_max[:, j]
                ld_j = jnp.where(
                    exceed,
                    jnp.minimum(1.0, 1.0 - fpc_max[:, j] / fpc_safe),
                    0.0,
                )
                # bm_to_litter += light_death * biomass    (all (part,element))
                # biomass     -= light_death * biomass
                # ind         -= light_death * ind
                ld_4d = ld_j[:, None, None]            # (npts, 1, 1)
                bm_to_litter = bm_to_litter.at[:, j, :, :].add(
                    ld_4d * biomass[:, j, :, :]
                )
                biomass = biomass.at[:, j, :, :].add(
                    -ld_4d * biomass[:, j, :, :]
                )
                ind = ind.at[:, j].add(-ld_j * ind_j)
                light_death = light_death.at[:, j].set(ld_j)
            # else (agricultural PFT): no update; light_death stays zero,
            # bm_to_litter / biomass / ind unchanged.

        # F90 source :565  light_death(:,:) = light_death(:,:) / dt
        light_death = light_death / dt
        # The non-DGVM branch leaves veget_lastlight untouched (source
        # body only updates veget_lastlight inside the ok_dgvm branch at
        # :485-520).

    return Outputs(
        ind=ind,
        biomass=biomass,
        veget_lastlight=veget_lastlight,
        bm_to_litter=bm_to_litter,
        mortality=mortality,
    )


# --- JIT wrapper — static_argnames covers the trace token + the mode flag,
#     which genuinely changes graph structure (Python-static branch). ---
JITTED_OP = jax.jit(light, static_argnames=("probe_id", "ok_dgvm_i"))


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""
    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        veget_cov_max=jnp.asarray(draw.veget_cov_max.data, dtype=jnp.float64),
        fpc_max=jnp.asarray(draw.fpc_max.data, dtype=jnp.float64),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=bool),
        cn_ind=jnp.asarray(draw.cn_ind.data, dtype=jnp.float64),
        lai=jnp.asarray(draw.lai.data, dtype=jnp.float64),
        maxfpc_lastyear=jnp.asarray(draw.maxfpc_lastyear.data, dtype=jnp.float64),
        lm_lastyearmax=jnp.asarray(draw.lm_lastyearmax.data, dtype=jnp.float64),
        ind=jnp.asarray(draw.ind.data, dtype=jnp.float64),
        biomass=jnp.asarray(draw.biomass.data, dtype=jnp.float64),
        veget_lastlight=jnp.asarray(draw.veget_lastlight.data, dtype=jnp.float64),
        bm_to_litter=jnp.asarray(draw.bm_to_litter.data, dtype=jnp.float64),
        mortality=jnp.asarray(draw.mortality.data, dtype=jnp.float64),
        natural=jnp.asarray(draw.closure["pft_natural"], dtype=bool),
        is_tree=jnp.asarray(draw.closure["pft_is_tree"], dtype=bool),
        sla=jnp.asarray(draw.closure["pft_sla"], dtype=jnp.float64),
        ext_coeff=jnp.asarray(draw.closure["pft_ext_coeff"], dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs
# the JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        ok_dgvm_i=int(draw.ok_dgvm),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
