> [English](jax-parallelism.md) · **中文**

# ORCHIDEE DGVM 中的 JAX 并行计算

本文具体、无夸大地说明 JAX 重实现如何实现并行计算——哪些内容被真正向量化、设备可移植性在实践中意味着什么，以及当前存在哪些限制。

---

## 1. 即时（JIT）编译与 XLA 融合

每个叶算子都以 `JITTED_OP` 的形式发布，这是一个经过 `jax.jit` 包装的可调用对象。该模式在所有算子中完全一致。来自 `orchidee_fire.py`：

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

来自 `orchidee_cover.py`：

```python
# --- JIT wrapper — static_argnames covers the trace token and the body-gate
#     mode flag (which controls a Python-level branch). ---
JITTED_OP = jax.jit(cover, static_argnames=("probe_id", "ok_dgvm_i"))
```

当 `JITTED_OP` 首次以特定的数组形状和静态参数值被调用时，JAX 会对该 Python 函数进行*追踪*（tracing）——以符号化方式执行，构建计算图——然后将计算图交给 XLA 编译器。XLA 执行算子融合、常量折叠和内存布局优化，为整个算子体生成一个融合的编译内核。后续调用若形状和静态值相同，则完全跳过 Python 解释器，直接执行编译后的内核。

模式标志（`ok_dgvm_i`、`disable_fire_i` 等）被声明为 `static_argnames`，原因是它们会真正改变计算图结构（Python `if` 分支和 `lax.cond` 调用）。不同标志组合会产生不同的编译程序，分别独立缓存。

每个算子文件和 `step.py` 中均在模块加载时强制启用 float64 精度：

```python
jax.config.update("jax_enable_x64", True)  # mandatory float64
```

必须在创建任何 JAX 数组之前设置此项。每个算子模块中均重复设置，确保无论导入顺序如何，该设置都已生效。

---

## 2. 数据并行向量化：跨格点与植物功能型的单程序多数据（SPMD）

空间并行性来自数组形状本身，而非任何显式的并行映射调用。所有输入和输出数组都有一个前导 `npts` 维度（陆地格点数量）和一个 `nvm` 维度（植物功能型数量）。来自 `orchidee_fire.py` 的形状轴注释：

```python
# Shape-axis encoding:
# - `npts`      : runtime-generic — read from `.shape[0]` at trace time.
# - `nvm`       : pinned — `Closures.NVM = 13`.
```

来自 `orchidee_cover.py`：

```python
# Shape-axis encoding
# -------------------
# - `npts`      : runtime-generic — read from `Inputs` `.shape[0]`.
# - `nvm`       : runtime-generic — read from `veget_cov_max.shape[1]`.
```

算子体以面向完整形状的数组表达式编写。例如，`orchidee_fire.py` 中的火险概率计算通过单个融合表达式对所有 `npts` 格点和所有 `nvm` 植物功能型同时计算 `fireindex`：

```python
    fireindex = (
        (C.TAU_FIRE - dt) * fireindex + dt * fireindex_daily
    ) / C.TAU_FIRE
    firelitter = (
        (C.TAU_FIRE - dt) * firelitter + dt * litter_above
    ) / C.TAU_FIRE
```

`fireindex` 和 `firelitter` 的形状均为 `(npts, nvm)`。代码中没有对格点的显式 Python 循环；XLA 看到的是完整批量，可以在可用硬件计算单元上并行调度全部 `npts × nvm` 个元素操作。

`cover` 的 `Inputs` 数据类通过注释明确标注了每个字段的形状，使批量结构在类型层面清晰可见：

```python
    cn_ind: jax.Array              # (npts, nvm)
    ind: jax.Array                 # (npts, nvm)
    veget_cov_max_old: jax.Array   # (npts, nvm)
    ...
    litter: jax.Array              # (npts, nlitt, nvm, nlevs, nelements)
    carbon: jax.Array              # (npts, ncarb, nvm)
    biomass: jax.Array             # (npts, nvm, nparts, nelements)
```

由于 `npts` 在追踪时从 `.shape[0]` 读取，而非作为编译时常量固定，同一编译内核适用于任何网格分辨率：4°×5° 粗网格（约 1000 个陆地格点）和 2°×2° 标准网格（约 5391 个陆地格点）都执行同一个 XLA 程序，XLA 根据实际 `npts` 值选择分块大小和并行度。

这正是单程序多数据（SPMD）的体现：一个程序描述对单个植物功能型列的操作；XLA 将其在所有 `npts × nvm` 列上同时复制执行。

---

## 3. 设备可移植性：相同代码运行于 CPU 和 GPU

`pyproject.toml` 将 GPU 依赖与核心包分离：

```toml
[project.optional-dependencies]
gpu = ["jax[cuda13]>=0.9.2"]                              # CUDA execution
```

安装 `orchidee-dgvm[gpu]` 启用 CUDA 后端的 JAX 运行时；安装基础包则使用 CPU 后端运行时。算子源码无需任何修改。XLA 在编译内核时根据当前可用的 JAX 后端（CPU XLA HLO 或 CUDA PTX/SASS）自动选择目标设备。

在安装了 `jax[cuda13]` 的机器上，`step.py` 中同一个 `JITTED_OP` 调用会分发到 CUDA 内核；在没有 GPU 的机器上，则分发到多线程 CPU 内核。用户接口——`driver.py` 中的 `run()`——在两种情况下完全一致。

---

## 4. 组合：9 个 JIT 编译内核的顺序执行

`step.py` 将 32 字段的模式状态（`ModelState`）串联地传递经过 9 次算子调用。执行顺序为：

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

每个阶段以状态字典的相关切片调用其 `JITTED_OP`。各调用在单步内是顺序执行的（算子 `k+1` 使用算子 `k` 的输出），但在*每次调用内部*，完整的 `npts` 批量由 XLA 并行处理。`step.py` 中的组合代码如下：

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

两个不属于 `ModelState` 的诊断量——火灾的 `co2_fire`（供植被覆盖度算子使用）和间隙死亡率的 `mortality`（供定殖算子使用）——通过 `bag` 字典而非状态字典传递，保持状态契约的清晰性。

---

## 5. 吞吐量与延迟：大空间批量为何有利

JIT 编译在首次调用时会产生一次性开销。编译完成后，每次 `JITTED_OP` 调用涉及主机到设备的数据传输（若在 GPU 上）、内核启动开销，以及设备到主机的数据传输。当 `npts` 较小时，这些开销占主导地位。当 `npts` 较大（例如，约有 5391 个陆地格点的全球 2° 网格）时，数值计算工作量占主导，开销被摊薄到整个批量中。

实际结论：运行全球网格比运行单格点测试更高效（每格点每时间步长的实际耗时更低），因为相同的启动开销被所有格点共同分担。这正是 GPU 占用率论证在地球系统算子批量处理中的直接应用。

---

## 6. 当前限制：时间循环是普通的 Python 循环

**时间维度的并行尚未实现。** `driver.py` 中的逐日/逐年循环是普通的 Python `for` 循环：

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

每次 `step` 调用均返回 NumPy 数组（`_snapshot_state` 将 JAX 设备缓冲区物化回主机），因此每个模拟日都涉及一次设备到主机的往返传输。这意味着：

- 并行性是空间维度的（在每步内跨 `npts` 格点）。
- **不存在**跨时间步长的并行。
- Python 循环开销每个模拟日支付一次；在 365 天/年和多年积分的情况下，该开销是可测量的。

一个自然的后续优化是用 `jax.lax.scan` 替换 Python 时间循环，使状态在时间步长之间保持在设备上，并让 XLA 对连续步骤进行融合或流水线处理。这要求状态在整个过程中保持为 JAX pytree（而非每步物化为 NumPy），并将编译范围从单步扩展到完整的年或多年片段。

多 GPU 或多主机数据并行（例如 `jax.pmap` 或 `jax.sharding`）尚未实现。当前代码在单一设备上运行——一个 CPU 或一个 GPU。

---

## 汇总表

| 特性 | 状态 | 代码位置 |
|---|---|---|
| 每算子的 JIT/XLA 融合 | 已实现 | 每个 `operators/orchidee_*.py` 中的 `JITTED_OP = jax.jit(...)` |
| 全程 float64 | 强制要求 | `step.py` 及各算子中的 `jax.config.update("jax_enable_x64", True)` |
| 空间批量（npts × nvm） | 已实现 | 所有 `Inputs` 数据类中的数组形状 `(npts, nvm, ...)` |
| 运行时泛型的 npts | 已实现 | 追踪时从 `.shape[0]` 读取 `npts` |
| CPU/GPU 可移植性 | 已实现 | `pyproject.toml` 中的可选依赖 `gpu = ["jax[cuda13]"]` |
| 顺序时间循环 | Python `for` 循环 | `driver.py` |
| 设备内时间循环（`lax.scan`） | 尚未实现 | 自然的后续优化方向 |
| 多 GPU/多主机分片 | 未实现 | — |
