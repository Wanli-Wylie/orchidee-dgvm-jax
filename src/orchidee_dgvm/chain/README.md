# ORCHIDEE DGVM-STOMATE chain

Integration test for the round-005 K-operator-composition DGVM chain:

```
fire -> kill('fire') -> gap -> kill('gap') -> light -> kill('light') -> establish -> crown -> cover
```

9 CALL sites against 7 unique leaf operators. Sweeps over
`(seed, npts, treat_expansion)`.

## Status: SCAFFOLD ONLY

The skeleton is in place but **the chain is not yet runnable**. Three
prerequisites need to land before equivalence can be exercised:

1. **Missing leaf JAX atoms** — `gap`, `light`, `crown`, `cover`. Three
   leaf atoms (`fire`, `kill`, `establish`) are already absorbed under
   `atoms/orchidee/{fire,kill,establish}/`. The remaining four are
   referenced by `jax_route.py` via `NotImplementedError` stubs; the
   chain's JAX side raises if invoked before they exist.

2. **Workbench bundle** — `workbench.bundle` is not yet created. See
   [`WORKBENCH.md`](WORKBENCH.md) for the construction recipe: extract
   from round-005 K-operator-composition materials, add per-stage
   instrumentation, commit the workbench history, bundle.

3. **Concrete shared-state schema** — `sampler.py` declares the chain
   structure (stage list, leaf-operator list) but the per-stage field
   sets and the `ChainEntryState` body are TODOs. They derive from
   inspection of the workbench's instrumented probe plus the port of
   round-005 `sampler/generator.py:make_chain_entry_state`.

## What this chain absorbs

Upstream reference (on `main`):
`resources/explorations/v1-archived/K-operator-composition/rounds/round-005/outputs/`

Files of interest:

| File | Role | Disposition |
|---|---|---|
| `composition/probe_chain.F90` | Composed Fortran chain probe (~1600 LoC) | Starting point for the workbench. Edit + instrument inside the workbench's git history. |
| `composition/shared_stubs.F90` | xios_orchidee + ioipsl_para stubs | Carry forward into the workbench. |
| `composition/jax_composer.py` | Monolithic JAX composer (2017 LoC) | **Reference only — do NOT vendor.** Use as ground truth for what each leaf consumes/emits; the new JAX side routes across leaf atoms instead. |
| `composition/output_capture.py` | stdout parser (232 LoC) | Reference for the per-stage marker parsing pattern in `oracle.py`. |
| `sampler/generator.py` | `make_chain_entry_state(npts, seed)` (706 LoC) | Source for the port into `sampler.py:draw_entry_state`. |
| `iteration/diff_harness.py` | Original diff harness (353 LoC) | Reference for per-field tolerance / aggregation. The new equivalence is via `framework.analysis`, not a custom harness. |

## Run (once prerequisites land)

```sh
.venv/bin/python -c "
from pathlib import Path
from orchidee_dgvm.framework.schemas import Atom, Execution, Run
from orchidee_dgvm.framework.runner import execute_run

atoms = {}

# chain atoms
for p in Path('chains/orchidee/dgvm_stomate').glob('*.json'):
    a = Atom.model_validate_json(p.read_text())
    atoms[a.name] = a

# leaf JAX atoms used by jax_route
for op in ('fire', 'kill', 'gap', 'light', 'establish', 'crown', 'cover'):
    for p in Path(f'atoms/orchidee/{op}').glob('*.json'):
        a = Atom.model_validate_json(p.read_text())
        atoms[a.name] = a

ex = Execution.model_validate_json(
    Path('executions/orchidee-dgvm-stomate-chain-equivalence.json').read_text()
)
executions = {ex.name: ex}

run = Run(
    name='dgvm-stomate-chain-smoke',
    run_dir=Path('/tmp/dgvm-stomate-smoke'),
    executions=[ex.name],
    parameter_overrides={ex.name: {
        'seed': [0], 'npts': [2], 'treat_expansion': [True]
    }},
)
execute_run(run, atoms=atoms, executions=executions)
"
```

The run lands per-stage artifacts at
`runs/<run-name>/artifacts/orchidee-dgvm-stomate-chain-equivalence/p={kv}/{jax,oracle}/stage_NN_<op>.npz`.

## Equivalence

Per-stage per-field diff via `framework.analysis.pair_artifacts` +
`per_field_diff`. The round-005 tolerance criterion is `atol=1e-10,
rtol=1e-7` evaluated as `max_abs <= atol OR max_rel <= rtol` per field.
Same shape as the atomic equivalence pattern; pairing happens per
parameter point and per stage.
