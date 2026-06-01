> **English** · [中文](jax-parallelism-zh.md)

# JAX Parallelism in the ORCHIDEE DGVM

This page explains, concretely and without marketing, how the JAX
re-implementation achieves parallel computation — what is actually
vectorized, what device-portability means in practice, and where the
current limits are.

---

## 1. JIT compilation and XLA fusion

Every leaf operator is published as `JITTED_OP`, a `jax.jit`-wrapped
callable. The pattern is identical across all operators. From
`orchidee_fire.py`:

```python
# --- JIT wrapper — static_argnames covers the trace token + the 4 mode flags;
#     the flags genuinely change graph structure → static. ---
JITTED_OP = jax.jit(
    fire,
    static_argnames=(
        "probe_id",
        "disable_fire_i",
        "spinup_analytic_i",
        "ok_dgvm_i",
        "lpj_gap_const_mort_i",
    ),
)
```

And from `orchidee_cover.py`:

```python
# --- JIT wrapper — static_argnames covers the trace token and the body-gate
#     mode flag (which controls a Python-level branch). ---
JITTED_OP = jax.jit(cover, static_argnames=("probe_id", "ok_dgvm_i"))
```

When `JITTED_OP` is first called with a given combination of array shapes
and static argument values, JAX *traces* the Python function — executing it
symbolically to build a computation graph — and then hands that graph to the
XLA compiler. XLA performs operator fusion, constant folding, and layout
optimization, emitting a single compiled kernel for the entire operator body.
Subsequent calls with the same shapes and static values skip the Python
interpreter entirely and execute the compiled kernel directly.

The mode flags (`ok_dgvm_i`, `disable_fire_i`, etc.) are declared
`static_argnames` because they genuinely alter the graph structure (Python
`if` branches and `lax.cond` calls). Different flag combinations produce
different compiled programs; each is cached separately.

Float64 precision is mandatory and enabled at module load time in every
operator file and in `step.py`:

```python
jax.config.update("jax_enable_x64", True)  # mandatory float64
```

This must be set before any JAX array is created. It is redundantly set in
each operator module so the setting is in force regardless of import order.

---

## 2. Data-parallel vectorization: SPMD over grid cells and PFTs

The spatial parallelism comes from the array shapes, not from any explicit
parallel-map call. All input and output arrays carry a leading `npts`
dimension (number of land grid cells) and an `nvm` dimension (number of plant
functional types). From the shape-axis comment in `orchidee_fire.py`:

```python
# Shape-axis encoding:
# - `npts`      : runtime-generic — read from `.shape[0]` at trace time.
# - `nvm`       : pinned — `Closures.NVM = 13`.
```

And from `orchidee_cover.py`:

```python
# Shape-axis encoding
# -------------------
# - `npts`      : runtime-generic — read from `Inputs` `.shape[0]`.
# - `nvm`       : runtime-generic — read from `veget_cov_max.shape[1]`.
```

The operator bodies are written as array expressions over those full shapes.
For example, the fire probability computation in `orchidee_fire.py` computes
`fireindex` for all `npts` cells and all `nvm` PFTs in a single fused
expression:

```python
    fireindex = (
        (C.TAU_FIRE - dt) * fireindex + dt * fireindex_daily
    ) / C.TAU_FIRE
    firelitter = (
        (C.TAU_FIRE - dt) * firelitter + dt * litter_above
    ) / C.TAU_FIRE
```

Both `fireindex` and `firelitter` have shape `(npts, nvm)`. There is no
explicit Python loop over grid cells; XLA sees the full batch and can
schedule all `npts × nvm` element operations in parallel across available
hardware lanes.

The `Inputs` dataclass for `cover` annotates every field with its shape,
making the batch structure explicit at the type level:

```python
    cn_ind: jax.Array              # (npts, nvm)
    ind: jax.Array                 # (npts, nvm)
    veget_cov_max_old: jax.Array   # (npts, nvm)
    ...
    litter: jax.Array              # (npts, nlitt, nvm, nlevs, nelements)
    carbon: jax.Array              # (npts, ncarb, nvm)
    biomass: jax.Array             # (npts, nvm, nparts, nelements)
```

Because `npts` is read from `.shape[0]` at trace time rather than pinned as
a compile-time constant, the same compiled kernel works for any grid
resolution: a 4°×5° coarse run (~1000 land cells) and a 2°×2° standard run
(~5391 land cells) both execute the same XLA program, with XLA choosing
tile sizes and parallelism degree based on the actual `npts` value.

This is single-program-multiple-data (SPMD): one program describes what
happens to a single PFT-column; XLA replicates it across all `npts × nvm`
columns simultaneously.

---

## 3. Device portability: CPU and GPU via the same code

The `pyproject.toml` separates the GPU dependency from the core package:

```toml
[project.optional-dependencies]
gpu = ["jax[cuda13]>=0.9.2"]                              # CUDA execution
```

Installing `orchidee-dgvm[gpu]` activates the CUDA-backed JAX runtime;
installing the base package uses the CPU-backed runtime. No operator source
code changes. XLA selects the appropriate backend (CPU XLA HLO or CUDA
PTX/SASS) when it compiles the kernel, based on which JAX backend is
present.

The same `JITTED_OP` call in `step.py` dispatches to a CUDA kernel on a
machine with `jax[cuda13]` installed, and to a multi-threaded CPU kernel
on a machine without a GPU. The user-facing API — `run()` in `driver.py` —
is identical in both cases.

---

## 4. The composition: 9 jitted kernels in sequence

`step.py` threads the 32-field `ModelState` through 9 operator calls. The
sequence is:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

Each stage calls its `JITTED_OP` with the relevant slice of the state dict.
The calls are sequential within a single step (operator `k+1` consumes the
output of operator `k`), but *within each call*, the full `npts`-batch is
processed in parallel by XLA. The composition in `step.py` is:

```python
    state = _apply(state, _fire_jit, stage="fire", extra=bag)
    state = _apply(state, _kill_jit, stage="kill_fire", extra=bag)
    state = _apply(state, _gap_jit, stage="gap", extra=bag)
    state = _apply(state, _kill_jit, stage="kill_gap", extra=bag)
    state = _apply(state, _light_jit, stage="light", extra=bag)
    state = _apply(state, _kill_jit, stage="kill_light", extra=bag)
    state = _apply(state, _establish_jit, stage="establish", extra=bag)
    state = _apply(state, _crown_jit, stage="crown", extra=bag)
    state = _apply(state, _cover_jit, stage="cover", extra=bag)
```

Two diagnostics that are not part of `ModelState` — fire's `co2_fire` (used
by cover) and gap's `mortality` (used by establish) — are threaded through
a `bag` dict rather than the state dict, keeping the state contract clean.

---

## 5. Throughput vs latency: why a large spatial batch helps

JIT compilation incurs a one-time cost on first call. Once compiled, each
`JITTED_OP` call involves a host-to-device transfer (if on GPU), kernel
launch overhead, and device-to-host transfer. For a small `npts` these
overheads dominate. For a large `npts` (e.g., a global 2° grid with ~5391
land cells), the arithmetic work dominates and the overheads are amortized
over the full batch.

The practical consequence: running a global grid is more efficient (in
wall-clock time per grid cell per step) than running a single-cell test,
because the same launch overhead is shared across all cells. This is the
standard GPU occupancy argument applied to Earth-system operator batches.

---

## 6. Current limits: the time loop is a plain Python loop

The temporal parallelism is **not** yet exploited. The day/year loop in
`driver.py` is an ordinary Python `for` loop:

```python
    # ---- forward: a fixed number of model days -------------------------
    if not until_converged:
        for _ in range(int(days)):
            state = step(state, forcings, treat_expansion=te)
        out = dict(state)
        out["grid"] = grid
        return out

    # ---- spin-up: loop model years until equilibrium -------------------
    ...
    for year in range(max_years):
        for _ in range(days_per_year):
            state = step(state, forcings, treat_expansion=te)
```

Each `step` call returns NumPy arrays (`_snapshot_state` materializes JAX
device buffers back to host), so every model day involves a device-to-host
round trip. This means:

- Parallelism is spatial (across `npts` cells) within each step.
- There is **no** cross-time-step parallelism.
- The Python loop overhead is paid once per model day; at 365 days/year and
  multi-year spin-ups this is measurable.

A natural next optimization is replacing the Python time loop with
`jax.lax.scan`, which would keep the state on-device across time steps and
let XLA fuse or pipeline consecutive steps. That would require the state to
remain as a JAX pytree throughout (rather than materializing to NumPy at
each step) and would extend the compilation scope from one step to a full
year or multi-year segment.

Multi-GPU or multi-host data parallelism (e.g., `jax.pmap` or `jax.sharding`)
is not implemented. The current code runs on a single device — one CPU or
one GPU.

---

## Summary table

| Feature | Status | Where in code |
|---|---|---|
| JIT / XLA fusion per operator | Implemented | `JITTED_OP = jax.jit(...)` in every `operators/orchidee_*.py` |
| float64 throughout | Mandatory | `jax.config.update("jax_enable_x64", True)` in `step.py` and each operator |
| Spatial batch (npts × nvm) | Implemented | Array shapes `(npts, nvm, ...)` in all `Inputs` dataclasses |
| Runtime-generic npts | Implemented | `npts` read from `.shape[0]` at trace time |
| CPU / GPU portability | Implemented | `gpu = ["jax[cuda13]"]` optional extra in `pyproject.toml` |
| Sequential time loop | Python `for` loop | `driver.py` |
| On-device time loop (`lax.scan`) | Not yet implemented | Natural next step |
| Multi-GPU / multi-host sharding | Not implemented | — |
