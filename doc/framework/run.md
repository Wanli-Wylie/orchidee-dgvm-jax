# Run

> **Schema:** `framework.schemas.Run`, `framework.schemas.StepRecord`. See also: [analysis.md](analysis.md).

## Intent

A **Run** is one invocation of the runner over one or more Executions,
persisted as a single self-describing JSON document at `{run_dir}/run.json`
alongside the artifacts those Executions produced.

The Run object carries both:

* **Intent** — which Executions to run, what parameter overrides to apply.
* **Record** — when execution started and finished, what each Step did,
  where each artifact landed, what errors occurred.

These were two layers in an earlier draft of the schema (RunSpec,
RunRecord). We merged them because the separation paid for itself only
under a strong auditability requirement — content-addressed run IDs,
immutable specs, replayable manifests. We do not need that strength here.
A single Run object is plenty.

## What it isn't

* A Run does not summarize itself. Pass/fail counts, statistics, and any
  notion of "this run succeeded" come from analysis functions over the
  artifacts, not from fields on the Run.
* A Run does not own a hash, fingerprint, or content-addressed identifier.
  Two Runs with the same Executions and parameters at the same git SHA on
  the same host are *not* automatically detectable as duplicates. If that
  property matters, it belongs in a higher layer.
* A Run does not describe its host environment. There is no
  `HostFingerprint`. Capturing OS, GPU, library versions is left to outside
  tooling (`uv pip freeze`, `nvidia-smi`) and is the user's responsibility.

## Anatomy

```python
class Run(BaseModel):
    name: str                                       # human label
    run_dir: Path                                   # where artifacts land
    executions: list[str]                           # Execution.name references
    parameter_overrides: dict[str, dict[str, list[Any]]] = {}
    started_at: datetime | None = None
    finished_at: datetime | None = None
    step_records: list[StepRecord] = []


class StepRecord(BaseModel):
    execution: str
    param_point: dict[str, Any]
    step: str
    artifact_paths: dict[str, str] = {}             # output_name -> rel path
    started_at: datetime
    finished_at: datetime
    error: str | None = None
```

A `StepRecord` exists for every (Execution × parameter point × Step) triple,
whether or not the invocation succeeded. A failed Step has an `error`
traceback string and empty `artifact_paths`.

## Disk layout

```
runs/{run-name}/
  run.json                                      # the Run record
  artifacts/
    {execution}/
      p={k1=v1,k2=v2}/
        {step}/
          {output}.{ext}                        # e.g. biomass.npz
```

`run.json` is sufficient to read every artifact: each
`StepRecord.artifact_paths` gives the relative path, and the Step's
OutputSpec gives the format.

## Parameter overrides

The `parameter_overrides` field lets one Run exercise the same Execution at
a different extent — useful for `demo` vs `full` variants without forking
the Execution declaration.

```python
run = Run(
    name="orchidee-atomic-2026-05-22-demo",
    run_dir=Path("runs/orchidee-atomic-demo"),
    executions=["orchidee-atomic-establish"],
    parameter_overrides={
        "orchidee-atomic-establish": {
            "seed": [0, 1],         # overrides the Execution's [0, 1, 2, 3]
            "npts": [1, 4],         # overrides the Execution's [1, 4, 16]
        }
    },
)
```

The override is per-Execution and per-key. Keys not overridden fall through
to the Execution's declared `parameters`.

## Running

```python
from framework.runner import execute_run

run = execute_run(run, atoms=ATOMS, executions=EXECUTIONS)
# run.step_records is now populated; run.json has been written.
```

`ATOMS` and `EXECUTIONS` are dicts of `name -> Atom` / `name -> Execution`,
typically loaded from the JSON files under `atoms/` and `executions/` by a
small registry helper.

## Reading a Run for analysis

```python
from framework.schemas import Run

run = Run.model_validate_json(open("runs/orchidee-atomic-demo/run.json").read())
```

Pass `run` directly to functions in `framework.analysis` (or your own
analysis module). The artifacts are addressable through
`run.step_records[i].artifact_paths`.

## Authoring guidance

* **Name Runs descriptively.** Include the date and a label:
  `orchidee-atomic-2026-05-22-demo`. The framework neither parses nor
  validates the name; readability is for you.
* **Pick `run_dir` to be unique.** The runner does not check for
  collisions. Two Runs writing to the same `run_dir` will interleave
  artifacts and overwrite `run.json`.
* **Don't add fields to track success.** If you need a summary, write one
  with an analysis function and store it next to `run.json` as a separate
  document.

## Non-mandatory conventions

* Place runs under a top-level `runs/` directory at the repo root. Not
  enforced by the schema, but it is where tooling will look.
* Tag long-lived archived runs by appending date/label rather than
  renaming — this preserves any external references.
