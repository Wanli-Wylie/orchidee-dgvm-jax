> **English** · [中文](README-zh.md)

# doc/

Reference material for the `orchidee_dgvm` package.

## doc/architecture.md

A reader's orientation to the codebase: the package map, the DGVM composition,
the operator pattern, and the simulation drivers.

## doc/operators/

A one-page description per leaf operator (`<name>.md`): what it computes and its
shared-state inputs and outputs.

## Composition-specific design docs

The state contract (`state_contract.md`) lives alongside the dynamics code under
`src/orchidee_dgvm/dynamics/`, next to that package's `README.md`.
