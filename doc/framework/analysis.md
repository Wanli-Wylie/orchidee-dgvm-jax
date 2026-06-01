# Analysis

> **Module:** `framework.analysis`. See also: [run.md](run.md).

## Intent

**Analysis** is the family of stateless, pure functions that interpret the
artifacts a Run produced. Comparison, tolerance, pass/fail, summary
statistics, aggregation by axis, plotting — all of these live here.

The framework's schemas describe *what was done* and *what landed*.
Analysis decides *what it means*. Keeping the two strictly separated is the
load-bearing design choice of this layer: the runtime never grows opinions
about "is this a correctness check or a benchmark"; analysis never modifies
the Run or persists its conclusions back into the schema.

## What it isn't

Analysis is not a class hierarchy. There is no `Comparator`, no
`Tolerance` object, no `Aggregator`. There is no schema for an analysis
result. An analysis function takes data, returns data; what the caller does
with the return value is up to the caller (write a CSV, print to stdout,
build a plot, feed a notebook).

Analysis also does not write status fields back into `Run`. If you want to
record "this run passed", produce a separate document (e.g.
`runs/{name}/passed.json`) — do not mutate the Run schema to carry it.

## Provided helpers

`framework.analysis` ships a small kit of building blocks. Compose them.

### `pair_artifacts(run, execution, step_a, step_b)`

Returns the list of `(param_point, paths_a, paths_b)` triples for every
grid point at which both Steps executed successfully. The basic primitive
for any differential analysis.

### `load_artifact(run_dir, rel_path, fmt)`

Reads one landed artifact off disk in the declared format. Returns Python
data (ndarray, dict, str, bytes) according to `fmt`.

### `per_field_diff(a, b)`

Given two dict-of-arrays sharing keys, return
`{field: {max_abs, max_rel}}`. Mismatched shapes and non-numeric values
are skipped silently; the caller decides what counts as a missing
comparison.

### `apply_tolerance(diffs, atol, rtol, aggregation)`

Reduce per-field diffs to a single bool under `(atol, rtol)`, using
`"all_pass"` or `"any_pass"` aggregation. Tolerance is an argument, not a
schema field.

### `group_by_axis(run, execution, step, axis)`

Iterate `(axis_value, [StepRecord, ...])` groups along one named parameter
axis. The basic primitive for any per-axis summary.

## Pattern 1 — Differential check

```python
from framework.schemas import Run
from framework.analysis import (
    pair_artifacts, load_artifact, per_field_diff, apply_tolerance,
)

run = Run.model_validate_json(open(".../run.json").read())

rows = []
for point, jax_paths, oracle_paths in pair_artifacts(
    run, "orchidee-atomic-establish", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    rows.append({
        "point": point,
        "diffs": diffs,
        "pass":  apply_tolerance(diffs, atol=1e-10, rtol=1e-8),
    })
```

Note where tolerance enters: as an argument to a function, supplied by the
caller. Not on the Execution, not on the Step, not on the Run.

## Pattern 2 — Benchmark summary

```python
from statistics import median
from framework.analysis import group_by_axis, load_artifact

run = Run.model_validate_json(open(".../run.json").read())

for npts, records in group_by_axis(
    run, "orchidee-atomic-establish-bench", "bench_cpu", "npts"
):
    samples = []
    for rec in records:
        landed = load_artifact(
            run.run_dir, rec.artifact_paths["latency_samples"], "json",
        )
        samples.extend(landed)
    print(f"npts={npts}: median latency = {median(samples):.4f}s")
```

A benchmark's "summary" is a function. The function picks how to
aggregate. Aggregation policy lives in code, not in the schema.

## Pattern 3 — Alignment-marker check

```python
from framework.analysis import group_by_axis, load_artifact

run = Run.model_validate_json(open(".../run.json").read())

for _, records in group_by_axis(
    run, "orchidee-atomic-alignment", "alignment", "_"
):
    for rec in records:
        stdout = load_artifact(
            run.run_dir, rec.artifact_paths["stdout"], "text",
        )
        passed = "FINAL: PASS" in stdout
        print(f"{rec.step}: {'PASS' if passed else 'FAIL'}")
```

The atom captured stdout; the analysis function decides what counts as
passing. The schema does not know about pass markers.

## Anti-patterns

* **Adding tolerance to a schema.** If you ever feel the urge to attach
  `tolerance` to a Step, an Execution, or a Run — resist. Tolerance is an
  argument to a comparison function, not a property of the recipe.
* **Adding pass/fail to StepRecord.** Status is an interpretation, not a
  fact about the execution. The Step either errored (`error: str | None`)
  or did not; everything else is downstream.
* **Stateful analysis classes.** A class that holds `(atol, rtol)` and has
  a `compare(run)` method is just a closure dressed up as an object. Keep
  it as a function and let the caller compose.
* **Writing summaries back into `run.json`.** Persist them as new
  documents next to `run.json`. The Run record stays a record of what
  landed; analysis outputs are derivative and disposable.

## Non-mandatory conventions

* Place project-specific analysis modules under `analysis/` at the repo
  root, one file per analysis style (e.g. `analysis/differential.py`,
  `analysis/benchmark.py`).
* Keep each function pure. If it needs I/O, pass paths in, return data
  out.
