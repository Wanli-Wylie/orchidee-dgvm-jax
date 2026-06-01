# doc/

This directory holds architecture and framework-layer reference material
for the `orchidee_dgvm` package.

## doc/framework/

Six layer-reference documents describing the Atom / Execution / Run
scheduling model used to drive experiments:

- `atom.md` — the named, importable callable; the framework's unit of computation
- `execution.md` — a recipe: parameter grid + list of Steps
- `step.md` — one scheduled invocation inside an Execution
- `output_spec.md` — the landing contract for a Step's output
- `run.md` — one invocation of the runner over a list of Executions
- `analysis.md` — stateless functions that read landed artifacts

## doc/architecture.md

A top-level architecture overview is authored separately by the
maintainer. It is not generated or maintained here.

## doc/operators/

A one-page description per leaf operator (`<name>.md`): what it computes and its
shared-state inputs and outputs.

## Chain-specific design docs

The chain's shared-state contract (`shared_state.md`) lives alongside the chain
code under `src/orchidee_dgvm/chain/`, next to that package's `README.md`.
