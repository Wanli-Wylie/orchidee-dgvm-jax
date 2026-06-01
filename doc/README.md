# doc/

Reference material for the `orchidee_dgvm` package.

## doc/architecture.md

A reader's orientation to the codebase: the package map, the DGVM chain
composition, the operator pattern, and the simulation drivers.

## doc/operators/

A one-page description per leaf operator (`<name>.md`): what it computes and its
shared-state inputs and outputs.

## Chain-specific design docs

The chain's shared-state contract (`shared_state.md`) lives alongside the chain
code under `src/orchidee_dgvm/chain/`, next to that package's `README.md`.
