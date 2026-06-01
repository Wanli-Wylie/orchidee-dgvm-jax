# Atom

> **Schema:** `framework.schemas.Atom`. See also: [step.md](step.md), [output_spec.md](output_spec.md).

## Intent

An **Atom** is a named, importable Python callable that performs one piece of
work. Atoms are the only unit of computation the framework knows how to
invoke.

The framework treats every kind of computation uniformly. A JAX operator, a
Fortran oracle binary wrapped in subprocess, a Python harness that runs an
upstream alignment script, a benchmark loop that returns latency samples — all
of these appear at this layer as identical objects: a name + a callable
string.

## What it isn't

Atoms do not carry semantic categories. There is no Target / Oracle / Sampler
distinction, no "kind" field, no "this atom is for correctness, this one is
for benchmarking". Two atoms invoked over the same parameter grid become a
differential test because of how the user analyses the artifacts, not because
the schema says so.

Atoms also do not carry type schemas for inputs or outputs. The framework
will not validate kwargs, will not enforce return-dict keys at registration
time, and will not type-check arrays. Validation happens in three places, all
outside this layer: inside the Python callable (raise early), in the
OutputSpec declaration on the scheduling Step (does the return dict contain
this key in this format?), and in the analysis function (do these two
artifacts have matching shape?).

## Authoring an atom

The minimum on-disk declaration:

```json
{
  "name": "orchidee.establish.jax",
  "callable": "atoms.orchidee.establish.jax:run",
  "description": "JAX rewrite of the ORCHIDEE establish operator."
}
```

The Python implementation lives at the path the callable string points to:

```python
# atoms/orchidee/atomic/establish/jax.py

def run(seed: int, npts: int, mode: str) -> dict:
    inputs = _sample(seed, npts, mode)
    state = _establish(inputs)
    return {
        "biomass": state.biomass,            # ndarray; lands as npz
        "carbon_flux": state.carbon_flux,    # ndarray; lands as npz
        "diagnostics": {"n_called": 1},      # dict;    lands as json
    }
```

Conventions enforced by the runner:

* The callable string is `module.path:attribute`.
* The callable accepts keyword arguments. It does not take a single context
  object.
* The callable returns `dict[str, Any]`. The keys correspond to declared
  outputs on the scheduling Step. Extra keys are silently dropped.
* Missing declared keys raise.

## Wrapping non-Python callables

Subprocess binaries, external scripts, anything that isn't already a Python
function — wrap it. The Atom layer stays uniform; the awkwardness stays
inside the implementation file.

```python
# atoms/orchidee/atomic/establish/oracle.py
import subprocess
from pathlib import Path

BINARY = Path(__file__).parent / "oracle_establish"

def run(seed: int, npts: int, mode: str) -> dict:
    stdin = _serialize_inputs(seed=seed, npts=npts, mode=mode)
    proc = subprocess.run([str(BINARY)], input=stdin, capture_output=True, check=True)
    return _parse_stdout(proc.stdout)
```

The Step that schedules this atom is structurally identical to the Step that
schedules its JAX counterpart — same `bind`, same `outputs` (modulo format).
That symmetry is the property that lets the analysis layer treat them as
comparable without the schema knowing they're comparable.

## Naming

* **Hierarchical, dotted**:
  `{codebase}.{operator}.{role}` —
  e.g. `orchidee.establish.jax`, `orchidee.establish.oracle`.
* **Role is descriptive, not categorical**:
  `.jax`, `.oracle`, `.bench`, `.alignment` describe how the atom was
  implemented, not what it's "for".
* **One atom per file** is the default. Implementation files live under
  `atoms/{codebase}/{operator}/{role}.py`; the JSON declaration sits
  next to the implementation. A codebase with many operators may
  introduce a sub-namespace layer (e.g. `atoms/nemo/{family}/{operator}/`)
  if a single flat directory becomes unwieldy — this is per-codebase
  ergonomics, not a framework requirement.

## Non-mandatory conventions

* Atoms should be **pure modulo external side-effects** (subprocess calls,
  binary I/O). The framework will retry nothing; if your atom has internal
  state, that's your problem.
* Atoms should be **fast to import**. Defer heavy compilation (JIT,
  ahead-of-time JAX tracing) to the first call inside `run`, not to module
  import.
* `description` is intended for humans browsing the JSON catalog. It is not
  used by any runtime logic.
