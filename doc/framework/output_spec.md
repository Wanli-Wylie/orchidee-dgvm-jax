# OutputSpec

> **Schema:** `framework.schemas.OutputSpec`. See also: [step.md](step.md).

## Intent

An **OutputSpec** declares what one named output of a Step's atom call looks
like on disk: in what format, optionally at what path. It exists because the
landing contract between an Atom and the runner must be explicit. A
serializer convention that quietly chooses formats based on Python type
would push meaning out of the schema and into hidden behavior; OutputSpec
pulls it back.

## What it isn't

* **Not a type schema.** It does not validate the ndarray's dtype, shape, or
  value range.
* **Not a comparison primitive.** Whether the artifact compares "well" or
  "badly" against another artifact is decided downstream by analysis.
* **Not an interface.** Atoms do not import OutputSpec; they return plain
  Python data. The Step's declaration is what binds the atom's return value
  to the filesystem.

## Anatomy

```python
class OutputSpec(BaseModel):
    format: Literal["json", "npz", "text", "bytes"]
    path: str | None = None
```

`format` picks the serializer:

| Format | Suitable for                                       | Default extension |
|--------|----------------------------------------------------|-------------------|
| json   | scalars, lists, strings, nested dicts of those     | `.json`           |
| npz    | one ndarray, or a dict-of-ndarrays                 | `.npz`            |
| text   | one string (stdout dump, log)                      | `.txt`            |
| bytes  | one bytes object (binary blob)                     | `.bin`            |

`path`, when set, is a path relative to the Run's `run_dir`. When unset, the
runner uses the default landing path:

```
{run_dir}/artifacts/{execution}/p={k1=v1,k2=v2}/{step_name}/{output_name}.{ext}
```

The default is sufficient for almost every case. Override only when you
need a structural location — a top-level log, a cross-execution manifest, a
shared file.

## Examples

```json
"outputs": {
  "biomass":      {"format": "npz"},
  "carbon_flux":  {"format": "npz"},
  "diagnostics":  {"format": "json"},
  "stdout":       {"format": "text", "path": "logs/establish.stdout.txt"}
}
```

For an atom whose return dict is:

```python
{
  "biomass":     np.array(...),
  "carbon_flux": np.array(...),
  "diagnostics": {"n_called": 1, "wall_seconds": 0.42},
  "stdout":      "FINAL: PASS\n..."
}
```

The runner lands four files. Three at the default location;
`stdout` at the overridden `logs/establish.stdout.txt`.

## Conditionally-present outputs

The schema does not support optional outputs. If an output is sometimes
present and sometimes absent (e.g. a GPU memory reading that's only
available on GPU runs), the right move is:

* **Two atoms with overlapping return dicts**, one declared from each
  scheduling context — OR
* **Have the atom return a sentinel** (`None`, NaN) and declare the output
  unconditionally — OR
* **Two Executions**, one for each presence condition.

The first option keeps the schema honest; the second keeps the on-disk
layout uniform; the third keeps the Execution honest. Choose based on which
downstream property matters more.

## Authoring guidance

* **Declare everything you intend to land.** Extras in the return dict are
  silently dropped; this is intentional but easy to miss.
* **Default path is almost always right.** Override `path` only when there
  is a structural reason (cross-execution artifact, top-level log, shared
  manifest).
* **One file per output.** If you need to land a directory tree, do it
  from inside the atom and declare a single `bytes` output that references
  the root, or use multiple OutputSpecs.

## Non-mandatory conventions

* Use lowercase output names: `biomass`, `carbon_flux`, `stdout`.
* Output names should match the dict keys returned by the atom, not what
  the downstream analysis decides to call them.
