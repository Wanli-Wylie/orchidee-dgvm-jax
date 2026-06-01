# Step

> **Schema:** `framework.schemas.Step`. See also: [atom.md](atom.md), [output_spec.md](output_spec.md).

## Intent

A **Step** is one scheduled invocation of an Atom inside an Execution. It has
three concerns:

1. **Which atom to call** — `atom`
2. **How to bind its arguments** — `bind`
3. **Which outputs to land** — `outputs`

That is the whole job. A Step does not own a strategy, does not own a
comparison rule, does not know what its outputs are "for".

## Bind resolution

`bind` is a mapping from the atom callable's kwargs to either:

* a **literal value** — int, float, str, bool, list, dict
* a **parameter reference** — a string of the form `"$param.{name}"` where
  `{name}` is a key from the surrounding Execution's `parameters`

At each grid point, the runner walks the bind map, replaces every
`$param.X` with the current point's value, and invokes the atom's callable
with the resolved kwargs.

```json
"bind": {
  "seed":          "$param.seed",
  "npts":          "$param.npts",
  "platform":      "cpu",
  "extra_options": {"verbose": false}
}
```

Mixing references and literals is intended. Kwargs the atom doesn't use are
silently allowed; missing kwargs raise. Missing parameter references raise.

## Why no step-to-step references

An earlier iteration of this schema allowed a `"$step.{name}.{field}"`
reference form so one step could consume another step's output. We deleted
it. The reasons:

1. **Composition belongs inside atoms.** If two Steps both depend on a
   shared intermediate state, that is a single piece of work and should be
   one atom. Folding the intermediate into the callable also keeps
   serialization out of the dependency.

2. **Determinism via seeds.** When two Steps need the same sampled input,
   each can rederive it from `$param.seed`. The sampler is a function;
   calling it twice with the same seed produces the same value. No
   state-passing required.

3. **The runner stays a stupid loop.** No topological sort, no artifact
   lookup mid-execution, no risk of one Step's failure leaving another with
   undefined inputs.

If you find yourself wanting `$step.X.Y`, the right move is almost always
to write an atom that does both pieces of work and returns a richer dict.

## Outputs

A Step's `outputs` mapping declares which keys from the atom's return dict
must be present and how they land on disk. See [output_spec.md](output_spec.md)
for the OutputSpec details.

The mapping is the contract between atom and runner. If the atom does not
return a declared key, the Step errors. If the atom returns extra keys, they
are silently dropped — but if you intended to land them, declare them.

## Authoring guidance

* **One responsibility per Step.** A Step that schedules an atom and also
  parses its output is two responsibilities; split them into two atoms.
* **Step names are local.** They identify the Step within its Execution
  only. `name="jax"` and `name="oracle"` are fine.
* **Order matters when atoms share resources.** Steps within an Execution
  run in declared order at each grid point. If one atom holds a GPU lock
  that another needs, the order is yours to declare; the runner does no
  parallelism.

## Non-mandatory conventions

* Use lowercase, short names: `jax`, `oracle`, `bench_cpu`, `alignment`.
* If a Step's `bind` is large and noisy, factor it into a small Python
  helper that emits the JSON — the runner doesn't care, but humans do.
