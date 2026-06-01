# Execution

> **Schema:** `framework.schemas.Execution`. See also: [step.md](step.md), [run.md](run.md).

## Intent

An **Execution** is a **runtime recipe**: a named collection of Steps to be
scheduled over a Cartesian product of parameters. It tells the runner which
atoms to invoke, with which bound inputs, in which order, for each point in
the grid.

Execution is deliberately a *runtime* concept. It does not stand for a
scientific question; it does not encode an experiment's hypothesis; it does
not name a phenomenon under study. Those concerns belong to a separate
ontology layer (the project's notion of **Case**, which is intentionally
distinct from this layer and not represented in `framework/schemas.py`).
Conflating "what we want to know" with "how we schedule the calls that
produce evidence for it" was the specific mistake that motivated the rename
from Case → Execution.

## What it isn't

An Execution does not interpret its own outputs. It does not know whether
the artifacts produced by its Steps are meant to be compared, aggregated,
plotted, or ignored. It carries no tolerance, no pass/fail rule, no "kind".
An Execution is a scheduling document; the meaning of what it produces is
applied by analysis functions over the landed artifacts.

## Anatomy

```json
{
  "name": "orchidee-atomic-establish",
  "description": "Schedule the JAX and oracle atoms for ORCHIDEE establish over a seed x npts x mode grid.",
  "parameters": {
    "seed": [0, 1, 2, 3],
    "npts": [1, 4, 16],
    "mode": ["p01", "p02", "p03", "p04"]
  },
  "steps": [
    {
      "name": "jax",
      "atom": "orchidee.establish.jax",
      "bind": {"seed": "$param.seed", "npts": "$param.npts", "mode": "$param.mode"},
      "outputs": {
        "biomass":     {"format": "npz"},
        "carbon_flux": {"format": "npz"}
      }
    },
    {
      "name": "oracle",
      "atom": "orchidee.establish.oracle",
      "bind": {"seed": "$param.seed", "npts": "$param.npts", "mode": "$param.mode"},
      "outputs": {
        "biomass":     {"format": "npz"},
        "carbon_flux": {"format": "npz"}
      }
    }
  ]
}
```

The runner expands the 4 × 3 × 4 = 48-point grid; for each point it invokes
the `jax` and `oracle` Steps in declared order; lands each Step's `biomass`
and `carbon_flux` outputs. A later analysis function pairs the artifacts and
computes whatever it wants. This Execution is *not* a differential test; it
becomes one only when an analysis function reads its artifacts as such.

## Authoring guidance

* **One Execution per scheduling story.** If the Steps you want to schedule
  don't share a meaningful parameter grid, write two Executions.
* **Parameters are exact lists.** No ranges, no generators. If you want
  `npts ∈ {1, 4, 16, 64, 256}`, write that list. The runner does not
  interpret expressions.
* **Cartesian product is the only join.** All parameters are independent
  axes; the runner enumerates all points. If you need paired sweeps (e.g.
  `(npts=1, n_iter=10000)` together with `(npts=1000, n_iter=10)`), write
  two Executions with single-point parameter blocks.
* **The same atom can appear in multiple Executions.** Atoms are
  scheduling-agnostic; Executions decide when to call them.

## Splitting vs merging

* **Split** an Execution when the Steps would naturally run with different
  parameter grids. Merging them via one shared grid forces dead invocations.
* **Merge** into a single Execution when the Steps share a grid and you want
  them to land artifacts under the same parameter point — this is how
  analysis functions find paired artifacts.

## Non-mandatory conventions

* Name Executions in `kebab-case` and prefix with codebase + group:
  `orchidee-atomic-establish`, `orchidee-dgvm-chain-historical`.
* Keep parameter names short and stable across an Execution's lifetime —
  renaming an axis invalidates analysis functions that read by axis name.
* `description` describes what is being scheduled, not what is being
  studied. Reserve the scientific framing for ontology-layer documents.
