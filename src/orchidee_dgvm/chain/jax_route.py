"""JAX side of the ORCHIDEE DGVM-STOMATE chain.

Routes shared state across leaf JAX atoms in chain order. This is NOT a
monolithic composer; it imports per-operator JAX atoms and orchestrates
them at the chain level. If a leaf atom changes, the chain picks up the
change.

Status: RUNNABLE. All seven unique leaf JAX atoms are absorbed under
``atoms/orchidee/{fire,kill,gap,light,establish,crown,cover}/``. The 9
CALL sites route through these atoms via their typed ``Inputs`` / JIT
entry points (``JITTED_OP``); the chain composes leaves rather than
re-implementing their bodies.

The contract is `shared_state.md` (version 1.0). The shared state is a
dict-of-ndarrays keyed by the 32 ChainState field names declared in
``sampler.py`` (§1 of shared_state.md). At each stage the routing:

  1. Slices the relevant ``Inputs`` fields out of the shared-state dict.
  2. Constructs the leaf's ``Inputs(...)`` dataclass.
  3. Invokes ``JITTED_OP(inputs, **static_args)`` with the mode-flag
     bindings for the chain pilot regime (``ok_dgvm=True``,
     ``lpj_gap_const_mort=False``, ``ok_herbivores=False``,
     ``disable_fire=False``, ``spinup_analytic=False``;
     ``treat_expansion`` from the `run()` arg).
  4. Merges the leaf's outputs back into the shared state.

Booleans (``PFTpresent``, ``senescence``) are carried in the
shared-state dict as float64 0.0/1.0 (matching the per-stage on-disk
emission convention from the atomic ops), but the dataclass ``Inputs``
expect bool arrays — the slice helper casts back to bool as it builds
each leaf's Inputs.

References:
    resources/explorations/v1-archived/K-operator-composition/rounds/
        round-005/outputs/composition/jax_composer.py
            (main branch; the monolithic reference composer — DO NOT
             vendor; used as ground truth for stage-by-stage state
             plumbing and mode-flag bindings, see lines 1887-1996
             of `run_dgvm_chain`).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Absorbed leaf JAX atoms — typed `Inputs` + `JITTED_OP` direct entry.
from orchidee_dgvm.operators.orchidee_cover import (
    JITTED_OP as _cover_jit,
    Inputs as _CoverInputs,
)
from orchidee_dgvm.operators.orchidee_crown import (
    JITTED_OP as _crown_jit,
    Inputs as _CrownInputs,
)
from orchidee_dgvm.operators.orchidee_establish import (
    JITTED_OP as _establish_jit,
    Inputs as _EstablishInputs,
)
from orchidee_dgvm.operators.orchidee_fire import (
    JITTED_OP as _fire_jit,
    Inputs as _FireInputs,
)
from orchidee_dgvm.operators.orchidee_gap import (
    JITTED_OP as _gap_jit,
    Inputs as _GapInputs,
)
from orchidee_dgvm.operators.orchidee_kill import (
    JITTED_OP as _kill_jit,
    Inputs as _KillInputs,
)
from orchidee_dgvm.operators.orchidee_light import (
    JITTED_OP as _light_jit,
    Inputs as _LightInputs,
)

from orchidee_dgvm.chain.sampler import (
    CHAIN_STAGES,
    NBNEIGHB,
    NCARB,
    NELEMENTS,
    NLEAFAGES,
    NLEVS,
    NLITT,
    NPARTS,
    NVM,
    MISSING_LEAVES,
    _CHAINSTATE_FIELDS_DECLARED,
    _entry_state_to_dict,
    draw_chain_inputs,
    draw_entry_state,
)

jax.config.update("jax_enable_x64", True)  # mandatory float64

# ---------------------------------------------------------------------------
# Pilot-regime mode-flag bindings (shared_state.md §1.2 / round-005 defaults)
# ---------------------------------------------------------------------------

_OK_DGVM = 1
_LPJ_GAP_CONST_MORT = 0
_OK_HERBIVORES = 0
_DISABLE_FIRE = 0
_SPINUP_ANALYTIC = 0

# Chain-wide cadence (per-day; the round-005 chain DEFAULTS_SCALAR
# `dt_days=1.0` is used for every leaf, even establish — establish reads
# `dt / one_year` inside the body so a per-day call produces 1/365 of
# the annual rate per invocation).
_DT = 1.0
_ONE_YEAR = 365.0

# Names of the boolean (logical-on-wire) ChainState fields. Per-stage
# emission casts these back to float64 0.0/1.0 (matching the atomic
# leaves' on-disk convention and the F90 oracle wire format).
_BOOL_FIELDS = frozenset({"PFTpresent", "senescence"})

# Per-PFT closure tables required by light and cover (Variant-3 wire
# closures). Sourced from ``orchidee_dgvm.pft.pft_tables`` — the canonical
# source for ORCHIDEE PFT-indexed tables (atomic operators and the chain
# oracle import the same module).
from orchidee_dgvm.pft import pft_tables as _pft_tables  # noqa: E402

_PFT_NATURAL = _pft_tables.NATURAL
_PFT_IS_TREE = _pft_tables.IS_TREE
_PFT_SLA = _pft_tables.SLA
_PFT_EXT_COEFF = _pft_tables.EXT_COEFF


# ---------------------------------------------------------------------------
# Chain inputs (forcings / boundary conditions threaded across stages)
#
# The canonical `draw_chain_inputs(seed, npts)` lives in `sampler.py` and
# is imported above. Both this module and `oracle.py` MUST use that
# single source of truth — redrawing here would cause silent divergence
# between the JAX side and the Fortran probe.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# State <-> dict plumbing
# ---------------------------------------------------------------------------


def _entry_to_routing_dict(entry) -> dict[str, Any]:
    """Convert a ``ChainEntryState`` into the dict shape the routing carries.

    The routing dict is keyed by the 32 ``_CHAINSTATE_FIELDS_DECLARED``
    field names. Bool ports (``PFTpresent``, ``senescence``) are cast
    to float64 0.0/1.0 so the per-stage dict-of-ndarrays diffs cleanly
    against the oracle wire format (which also emits 0/1). The leaf
    Inputs adapters cast back to bool at the JAX boundary.
    """
    out: dict[str, Any] = {}
    for name in _CHAINSTATE_FIELDS_DECLARED:
        arr = getattr(entry, name)
        if name in _BOOL_FIELDS:
            arr = np.asarray(arr, dtype=np.float64)
        else:
            arr = np.asarray(arr, dtype=np.float64)
        out[name] = arr
    return out


def _materialize_outputs(out, ports: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Lift a JAX-side dataclass output into a {name: ndarray} dict."""
    return {name: np.asarray(getattr(out, name)) for name in ports}


def _snapshot_state(state: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return a copy of `state` with each ndarray cast to its on-disk dtype.

    All 32 fields land as float64 (bool ports represented as 0.0/1.0)
    — the convention shared with the atomic oracle wire format. We copy
    so downstream stages that mutate `state` do not retroactively change
    earlier snapshots.
    """
    snap: dict[str, np.ndarray] = {}
    for name, val in state.items():
        snap[name] = np.array(val, dtype=np.float64, copy=True)
    return snap


# ---------------------------------------------------------------------------
# Per-stage `_apply` — slice state, call JITTED_OP, merge back
# ---------------------------------------------------------------------------


def _slice_bool(state: dict[str, Any], name: str) -> jax.Array:
    """Slice a bool-on-wire field out of state, cast back to bool."""
    return jnp.asarray(state[name], dtype=jnp.bool_)


def _slice_f64(state: dict[str, Any], name: str) -> jax.Array:
    return jnp.asarray(state[name], dtype=jnp.float64)


def _merge(state: dict[str, Any], updates: dict[str, np.ndarray]) -> dict[str, Any]:
    """Return a new state dict with `updates` overlaid on `state`.

    Bool ports in `updates` are cast back to float64 0.0/1.0 for
    on-disk parity with the oracle wire format.
    """
    new = dict(state)
    for name, val in updates.items():
        arr = np.asarray(val)
        if name in _BOOL_FIELDS:
            arr = arr.astype(np.float64)
        else:
            arr = arr.astype(np.float64, copy=False)
        new[name] = arr
    return new


def _apply(
    state: dict[str, Any],
    leaf_callable,
    *,
    stage: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Apply one leaf JAX op to `state`; return the post-stage state dict.

    Each branch below replicates the leaf's ``run(seed, npts, mode_index)``
    shim from atoms/orchidee/<op>/jax_op.py — except instead of drawing
    fresh Inputs from the leaf's sampler, we slice them from the chain
    state and from the chain-wide inputs (`extra` carries the per-stage
    bindings: chain inputs, mode flags, snapshot fields, and the
    non-ChainState diagnostics threaded across stages — fire's `co2_fire`
    consumed by cover, gap's `mortality` consumed by establish).

    The `extra` dict is mutated in place to record diagnostics produced
    at one stage and consumed at a later stage.

    Returns a new dict-of-ndarrays with the leaf's WRITTEN fields
    overlaid; the other 32 - |WRITTEN| fields pass through unchanged.
    """
    if stage == "fire":
        chain_inputs = extra["chain_inputs"]
        inputs = _FireInputs(
            dt=jnp.asarray(_DT, dtype=jnp.float64),
            litterpart=jnp.asarray(chain_inputs["litterpart"], dtype=jnp.float64),
            litterhum_daily=jnp.asarray(
                chain_inputs["litterhum_daily"], dtype=jnp.float64
            ),
            t2m_daily=jnp.asarray(chain_inputs["t2m_daily"], dtype=jnp.float64),
            lignin_struc=jnp.asarray(
                chain_inputs["lignin_struc"], dtype=jnp.float64
            ),
            fireindex_in=_slice_f64(state, "fireindex"),
            firelitter_in=_slice_f64(state, "firelitter"),
            biomass_in=_slice_f64(state, "biomass"),
            ind_in=_slice_f64(state, "ind"),
            litter_in=_slice_f64(state, "litter"),
            dead_leaves_in=_slice_f64(state, "dead_leaves"),
            bm_to_litter_in=_slice_f64(state, "bm_to_litter"),
            MatrixA_in=_slice_f64(state, "MatrixA"),
        )
        out = _fire_jit(
            inputs,
            probe_id="chain.fire",
            disable_fire_i=_DISABLE_FIRE,
            spinup_analytic_i=_SPINUP_ANALYTIC,
            ok_dgvm_i=_OK_DGVM,
            lpj_gap_const_mort_i=_LPJ_GAP_CONST_MORT,
        )
        # fire's `co2_fire` is a diagnostic (not in ChainState); thread it
        # via the per-call `extra` carrier so cover can read it later.
        extra["co2_fire_diag"] = np.asarray(out.co2_fire)
        updates = _materialize_outputs(
            out, ("fireindex", "firelitter", "biomass", "ind",
                  "litter", "dead_leaves", "bm_to_litter", "MatrixA"),
        )
        return _merge(state, updates)

    if stage in ("kill_fire", "kill_gap", "kill_light"):
        chain_inputs = extra["chain_inputs"]
        inputs = _KillInputs(
            lm_lastyearmax=jnp.asarray(
                chain_inputs["lm_lastyearmax"], dtype=jnp.float64
            ),
            senescence=_slice_bool(state, "senescence"),
            PFTpresent=_slice_bool(state, "PFTpresent"),
            cn_ind=_slice_f64(state, "cn_ind"),
            ind=_slice_f64(state, "ind"),
            RIP_time=_slice_f64(state, "RIP_time"),
            age=_slice_f64(state, "age"),
            when_growthinit=_slice_f64(state, "when_growthinit"),
            everywhere=_slice_f64(state, "everywhere"),
            veget_cov_max=_slice_f64(state, "veget_cov_max"),
            npp_longterm=_slice_f64(state, "npp_longterm"),
            leaf_age=_slice_f64(state, "leaf_age"),
            leaf_frac=_slice_f64(state, "leaf_frac"),
            biomass=_slice_f64(state, "biomass"),
            bm_to_litter=_slice_f64(state, "bm_to_litter"),
        )
        out = _kill_jit(
            inputs,
            probe_id=f"chain.{stage}",
            ok_dgvm_i=_OK_DGVM,
            lpj_gap_const_mort_i=_LPJ_GAP_CONST_MORT,
        )
        updates = _materialize_outputs(
            out, ("senescence", "PFTpresent", "cn_ind", "ind", "RIP_time",
                  "age", "when_growthinit", "everywhere", "veget_cov_max",
                  "npp_longterm", "leaf_age", "leaf_frac", "biomass",
                  "bm_to_litter"),
        )
        return _merge(state, updates)

    if stage == "gap":
        chain_inputs = extra["chain_inputs"]
        inputs = _GapInputs(
            dt=jnp.asarray(_DT, dtype=jnp.float64),
            npp_longterm=_slice_f64(state, "npp_longterm"),
            turnover_longterm=jnp.asarray(
                chain_inputs["turnover_longterm"], dtype=jnp.float64
            ),
            lm_lastyearmax=jnp.asarray(
                chain_inputs["lm_lastyearmax"], dtype=jnp.float64
            ),
            PFTpresent=_slice_bool(state, "PFTpresent"),
            t2m_min_daily=jnp.asarray(
                chain_inputs["t2m_min_daily"], dtype=jnp.float64
            ),
            Tmin_spring_time=jnp.asarray(
                chain_inputs["Tmin_spring_time"], dtype=jnp.float64
            ),
            biomass=_slice_f64(state, "biomass"),
            ind=_slice_f64(state, "ind"),
            bm_to_litter=_slice_f64(state, "bm_to_litter"),
        )
        out = _gap_jit(
            inputs,
            probe_id="chain.gap",
            ok_dgvm_i=_OK_DGVM,
            lpj_gap_const_mort_i=_LPJ_GAP_CONST_MORT,
        )
        # gap's `mortality` (INTENT(out)) is a non-ChainState diagnostic
        # threaded into establish (the round-005 chain composer wires it
        # via a kwarg, not via state — see jax_composer.py:1976).
        extra["mortality_gap"] = np.asarray(out.mortality)
        updates = _materialize_outputs(out, ("biomass", "ind", "bm_to_litter"))
        return _merge(state, updates)

    if stage == "light":
        chain_inputs = extra["chain_inputs"]
        inputs = _LightInputs(
            dt=jnp.asarray(_DT, dtype=jnp.float64),
            veget_cov_max=_slice_f64(state, "veget_cov_max"),
            fpc_max=jnp.asarray(chain_inputs["fpc_max"], dtype=jnp.float64),
            PFTpresent=_slice_bool(state, "PFTpresent"),
            cn_ind=_slice_f64(state, "cn_ind"),
            lai=_slice_f64(state, "lai"),
            maxfpc_lastyear=jnp.asarray(
                chain_inputs["maxfpc_lastyear"], dtype=jnp.float64
            ),
            lm_lastyearmax=jnp.asarray(
                chain_inputs["lm_lastyearmax"], dtype=jnp.float64
            ),
            ind=_slice_f64(state, "ind"),
            biomass=_slice_f64(state, "biomass"),
            veget_lastlight=_slice_f64(state, "veget_lastlight"),
            bm_to_litter=_slice_f64(state, "bm_to_litter"),
            # `mortality` is INTENT(inout) on F90 light but the body never
            # writes to it (shared_state.md §5.4). Thread a zero array so
            # the leaf signature is satisfied; the output `mortality` is
            # discarded.
            mortality=jnp.zeros_like(_slice_f64(state, "ind")),
            natural=jnp.asarray(_PFT_NATURAL, dtype=jnp.bool_),
            is_tree=jnp.asarray(_PFT_IS_TREE, dtype=jnp.bool_),
            sla=jnp.asarray(_PFT_SLA, dtype=jnp.float64),
            ext_coeff=jnp.asarray(_PFT_EXT_COEFF, dtype=jnp.float64),
        )
        out = _light_jit(
            inputs,
            probe_id="chain.light",
            ok_dgvm_i=_OK_DGVM,
        )
        updates = _materialize_outputs(
            out, ("biomass", "ind", "bm_to_litter", "veget_lastlight"),
        )
        return _merge(state, updates)

    if stage == "establish":
        chain_inputs = extra["chain_inputs"]
        mortality_gap = extra["mortality_gap"]
        inputs = _EstablishInputs(
            dt=jnp.asarray(_DT, dtype=jnp.float64),
            PFTpresent=_slice_bool(state, "PFTpresent"),
            regenerate=jnp.asarray(chain_inputs["regenerate"], dtype=jnp.float64),
            neighbours=jnp.asarray(chain_inputs["neighbours"], dtype=jnp.int32),
            resolution=jnp.asarray(chain_inputs["resolution"], dtype=jnp.float64),
            need_adjacent=jnp.asarray(chain_inputs["need_adjacent"], dtype=jnp.bool_),
            herbivores=jnp.asarray(chain_inputs["herbivores"], dtype=jnp.float64),
            precip_annual=jnp.asarray(
                chain_inputs["precip_annual"], dtype=jnp.float64
            ),
            gdd0=jnp.asarray(chain_inputs["gdd0"], dtype=jnp.float64),
            lm_lastyearmax=jnp.asarray(
                chain_inputs["lm_lastyearmax"], dtype=jnp.float64
            ),
            cn_ind=_slice_f64(state, "cn_ind"),
            lai=_slice_f64(state, "lai"),
            avail_tree=jnp.asarray(chain_inputs["avail_tree"], dtype=jnp.float64),
            npp_longterm=_slice_f64(state, "npp_longterm"),
            veget_cov_max=_slice_f64(state, "veget_cov_max"),
            mortality=jnp.asarray(mortality_gap, dtype=jnp.float64),
            leaf_age=_slice_f64(state, "leaf_age"),
            leaf_frac=_slice_f64(state, "leaf_frac"),
            ind=_slice_f64(state, "ind"),
            biomass=_slice_f64(state, "biomass"),
            age=_slice_f64(state, "age"),
            everywhere=_slice_f64(state, "everywhere"),
            co2_to_bm=_slice_f64(state, "co2_to_bm"),
            woodmass_ind=_slice_f64(state, "woodmass_ind"),
            bm_to_litter=_slice_f64(state, "bm_to_litter"),
        )
        treat_expansion_i = int(bool(extra["treat_expansion"]))
        out = _establish_jit(
            inputs,
            probe_id="chain.establish",
            ok_dgvm_i=_OK_DGVM,
            treat_expansion_i=treat_expansion_i,
            ok_herbivores_i=_OK_HERBIVORES,
        )
        updates = _materialize_outputs(
            out, ("ind", "everywhere", "co2_to_bm", "woodmass_ind", "age",
                  "leaf_age", "leaf_frac", "biomass", "bm_to_litter"),
        )
        return _merge(state, updates)

    if stage == "crown":
        inputs = _CrownInputs(
            PFTpresent=_slice_bool(state, "PFTpresent"),
            ind=_slice_f64(state, "ind"),
            biomass=_slice_f64(state, "biomass"),
            woodmass_ind=_slice_f64(state, "woodmass_ind"),
            veget_cov_max=_slice_f64(state, "veget_cov_max"),
            height=_slice_f64(state, "height"),
        )
        out = _crown_jit(inputs, probe_id="chain.crown")
        updates = _materialize_outputs(out, ("cn_ind", "height"))
        return _merge(state, updates)

    if stage == "cover":
        veget_cov_max_old = extra["veget_cov_max_old"]
        co2_fire_diag = extra["co2_fire_diag"]
        inputs = _CoverInputs(
            cn_ind=_slice_f64(state, "cn_ind"),
            ind=_slice_f64(state, "ind"),
            veget_cov_max_old=jnp.asarray(veget_cov_max_old, dtype=jnp.float64),
            lai=_slice_f64(state, "lai"),
            litter=_slice_f64(state, "litter"),
            carbon=_slice_f64(state, "carbon"),
            biomass=_slice_f64(state, "biomass"),
            veget_cov_max=_slice_f64(state, "veget_cov_max"),
            turnover_daily=_slice_f64(state, "turnover_daily"),
            bm_to_litter=_slice_f64(state, "bm_to_litter"),
            co2_to_bm=_slice_f64(state, "co2_to_bm"),
            co2_fire=jnp.asarray(co2_fire_diag, dtype=jnp.float64),
            resp_hetero=_slice_f64(state, "resp_hetero"),
            resp_hetero_litter=_slice_f64(state, "resp_hetero_litter"),
            resp_hetero_soil=_slice_f64(state, "resp_hetero_soil"),
            resp_maint=_slice_f64(state, "resp_maint"),
            resp_growth=_slice_f64(state, "resp_growth"),
            gpp_daily=_slice_f64(state, "gpp_daily"),
            natural=jnp.asarray(_PFT_NATURAL, dtype=jnp.bool_),
        )
        out = _cover_jit(
            inputs,
            probe_id="chain.cover",
            ok_dgvm_i=_OK_DGVM,
        )
        # cover does NOT write `lai` in the DGVM pilot (shared_state.md §5.2);
        # `co2_fire` is a non-ChainState diagnostic; both are dropped from
        # the merge set.
        updates = _materialize_outputs(
            out, ("biomass", "litter", "carbon", "veget_cov_max",
                  "turnover_daily", "bm_to_litter", "co2_to_bm",
                  "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
                  "resp_maint", "resp_growth", "gpp_daily"),
        )
        return _merge(state, updates)

    raise ValueError(f"unknown chain stage: {stage!r}")


# ---------------------------------------------------------------------------
# Chain routing
# ---------------------------------------------------------------------------


def run(seed: int, npts: int, treat_expansion: bool = True) -> dict[str, Any]:
    """Route shared state across the 9 CALL sites.

    Returns a dict with one entry per chain-stage boundary plus the
    entry-state snapshot::

        {
            "entry":               dict_of_ndarrays,
            "stage_00_fire":       dict_of_ndarrays,
            "stage_01_kill_fire":  dict_of_ndarrays,
            ...
            "stage_08_cover":      dict_of_ndarrays,
        }

    Each value is keyed by the 32 ``_CHAINSTATE_FIELDS_DECLARED``
    names (full ChainState emission at every boundary, per
    shared_state.md §3). Bool ports (``PFTpresent``, ``senescence``)
    are float64 0.0/1.0 on the wire.
    """
    # MISSING_LEAVES MUST be empty now (all 7 leaf atoms absorbed); guard
    # against drift if a future leaf is added to LEAF_OPERATORS without
    # an absorption.
    if MISSING_LEAVES != ():
        raise NotImplementedError(
            f"jax_route is not runnable; missing leaf JAX atoms: "
            f"{MISSING_LEAVES}. Absorb them under "
            f"atoms/orchidee/{{op}}/ before invoking the chain."
        )

    entry = draw_entry_state(
        seed=seed, npts=npts, treat_expansion=treat_expansion,
    )
    state = _entry_to_routing_dict(entry)
    chain_inputs = draw_chain_inputs(seed=seed, npts=npts)
    return route_chain(state, chain_inputs, treat_expansion=treat_expansion)


def route_chain(
    state: dict[str, Any],
    chain_inputs: dict[str, Any],
    *,
    treat_expansion: bool,
) -> dict[str, Any]:
    """Route shared state across the 9 CALL sites — pure composition.

    Given an entry routing-dict (post ``_entry_to_routing_dict``, keyed by the
    32 ``_CHAINSTATE_FIELDS_DECLARED`` names) and a boundary-forcing dict
    (same keys/shapes as ``draw_chain_inputs`` returns), thread the shared
    state through fire → kill → gap → kill → light → kill → establish →
    crown → cover and return ``{"entry", "stage_00_fire", …,
    "stage_08_cover"}``.

    No sampling happens here. ``run()`` builds the two inputs from the
    synthetic seeded samplers and calls this; the real-forcing forward atom
    (``jax_route_real``) builds the entry dict synthetically but overwrites the
    observable forcings in ``chain_inputs`` with data-derived arrays and calls
    the same function. Extracting the routing keeps both paths — and the
    Fortran-oracle equivalence, which is unaffected — on one composition.
    """
    # Cover needs a snapshot of `veget_cov_max` at chain entry (donor-
    # weight basis for the dilution rescale; see jax_composer.py:1904).
    veget_cov_max_old = np.array(state["veget_cov_max"], copy=True)

    # Cross-stage carrier — diagnostics threaded between stages that are
    # not part of ChainState (fire's co2_fire to cover; gap's mortality
    # to establish).
    bag: dict[str, Any] = {
        "chain_inputs": chain_inputs,
        "treat_expansion": treat_expansion,
        "veget_cov_max_old": veget_cov_max_old,
    }

    out: dict[str, Any] = {"entry": _snapshot_state(state)}

    state = _apply(state, _fire_jit, stage="fire", extra=bag)
    out["stage_00_fire"] = _snapshot_state(state)

    state = _apply(state, _kill_jit, stage="kill_fire", extra=bag)
    out["stage_01_kill_fire"] = _snapshot_state(state)

    state = _apply(state, _gap_jit, stage="gap", extra=bag)
    out["stage_02_gap"] = _snapshot_state(state)

    state = _apply(state, _kill_jit, stage="kill_gap", extra=bag)
    out["stage_03_kill_gap"] = _snapshot_state(state)

    state = _apply(state, _light_jit, stage="light", extra=bag)
    out["stage_04_light"] = _snapshot_state(state)

    state = _apply(state, _kill_jit, stage="kill_light", extra=bag)
    out["stage_05_kill_light"] = _snapshot_state(state)

    state = _apply(state, _establish_jit, stage="establish", extra=bag)
    out["stage_06_establish"] = _snapshot_state(state)

    state = _apply(state, _crown_jit, stage="crown", extra=bag)
    out["stage_07_crown"] = _snapshot_state(state)

    state = _apply(state, _cover_jit, stage="cover", extra=bag)
    out["stage_08_cover"] = _snapshot_state(state)

    return out
