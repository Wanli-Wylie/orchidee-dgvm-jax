> [English](../operators/crown.md) · **中文**

# crown — 管道模型冠层几何更新

`crown` 将管道模型应用于 ORCHIDEE STOMATE 内树木冠层几何的更新。对每个自然树木植物功能型槽位，若个体存在且木质量满足条件（`woodmass_ind > MIN_STOMATE`），则通过管道模型异速生长关系推导茎直径（`dia`）、树高（`height`）以及单个个体冠幅面积（`cn_ind`）。对草本植物功能型槽位，凡有植物功能型存在之处，`cn_ind` 均设为 1。该算子在植被动态序列中位于第 6 位：fire → kill → gap → light → establish → **crown** → cover。

该算子为纯几何运算：读取木质量与存在状态，写入树高与冠幅面积，不含随机或气候相关的分支。管道模型常数（PIPE_DENSITY、PIPE_TUNE1–3、PIPE_TUNE_EXP_COEFF、MAXDIA）以及植物功能型类型标志（NATURAL、IS_TREE）为固定配置，而非运行时端口。

实现代码位于 `src/orchidee_dgvm/operators/orchidee_crown.py`。

Fortran 参考源码：`lpj_crown.f90`，`SUBROUTINE crown`。

## 算法

主体从 `woodmass_ind` 计算三个中间量，然后通过两个布尔掩码选择输出。

**茎直径**（由管道模型生物量–直径关系得出）：

```
safe_wood  = max(woodmass_ind, MIN_STOMATE)          # guard against near-zero
pipe_base  = PIPE_DENSITY * PI / 4 * PIPE_TUNE2
dia        = (safe_wood / pipe_base) ** (1 / (2 + PIPE_TUNE3))
```

**树高**（直径的幂律函数）：

```
height_tree = PIPE_TUNE2 * dia ** PIPE_TUNE3
```

**单个个体冠幅面积**（受 MAXDIA 上限约束）：

```
cn_tree = PIPE_TUNE1 * min(dia, MAXDIA[pft]) ** PIPE_TUNE_EXP_COEFF
```

**输出选择** — 在 `(npts, nvm)` 格点上应用两个互斥掩码：

| 掩码 | 条件 | 写入 `cn_ind` | 写入 `height` |
|------|------|--------------|--------------|
| `tree_active` | `pft_loop & IS_TREE & NATURAL & PFTpresent & live_wood` | `cn_tree` | `height_tree` |
| `grass_active` | `pft_loop & ~IS_TREE & PFTpresent` | `1.0` | 不变 |
| 两者均不满足 | 其余所有格点 | `0.0`（初始化值） | 不变 |

其中 `live_wood = woodmass_ind > MIN_STOMATE`，`pft_loop = (pft_index >= 1)`（植物功能型 0 为裸土，被排除在外）。

## 即时（JIT）编译入口点

```python
JITTED_OP = jax.jit(crown, static_argnames=("probe_id",))
```

`probe_id` 为仅用于追踪的字符串，用于诊断标注；在主体顶部即被删除，不参与任何数值计算。该算子**无模式标志** — `crown` 只有单一执行路径。`ok_dgvm` 和 `lpj_gap_const_mort` 等值均作为常数嵌入闭包（标准 DGVM 开启配置），不存在对这些值的运行时调度。

## 输入

| 字段 | 形状 | 数据类型 | 意图 | 说明 |
|------|------|---------|------|------|
| `PFTpresent` | `(npts, nvm)` | bool | in | 植物功能型存在掩码；同时参与 `tree_active` 和 `grass_active` 的构建 |
| `ind` | `(npts, nvm)` | float64 | in | 每个植物功能型的个体数；存在于端口面，但**不被**几何计算主体使用 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | in | 碳生物量库；出现在子程序参数列表中，但**不被**几何计算主体使用 |
| `woodmass_ind` | `(npts, nvm)` | float64 | in | 单个个体木质量（g C m⁻²）；管道模型计算的唯一数值驱动量 |
| `veget_cov_max` | `(npts, nvm)` | float64 | inout | 在 Fortran 虚拟参数列表中声明为 INTENT(inout)，但主体**从不写入**（主体不活跃的 INOUT）；仅为接口兼容性保留在端口面中 |
| `height` | `(npts, nvm)` | float64 | inout | 树高（m）；对 `tree_active` 格点覆盖写入，其余格点不变 |

`cn_ind` **不是**输入字段 — 它在主体内部通过 `jnp.zeros_like(woodmass_ind)` 初始化，并作为输出返回。

## 输出端口

`OUTPUT_PORTS = ("cn_ind", "height")`

| 端口 | 形状 | 数据类型 | 写入条件 |
|------|------|---------|---------|
| `cn_ind` | `(npts, nvm)` | float64 | `tree_active` 格点 → `cn_tree`；`grass_active` 格点 → `1.0`；其余格点 → `0.0` |
| `height` | `(npts, nvm)` | float64 | `tree_active` 格点 → `height_tree`；其余格点 → 与输入相同 |

`veget_cov_max` 在 Fortran 参数列表中声明为 INTENT(inout)，但主体从不写入，因此从 `OUTPUT_PORTS` 中排除，以使 JAX 算子与 Fortran 探针在最小变异集上保持一致。

## 闭包常数

| 名称 | 值 | 含义 |
|------|-----|------|
| `MIN_STOMATE` | `1.0e-8` | 木质量被视为零的阈值（避免除以近零值） |
| `PIPE_DENSITY` | `2.0e5` | 管道模型木密度系数 |
| `PIPE_TUNE1` | `100.0` | 冠幅面积缩放系数（`cn_tree` 前置因子） |
| `PIPE_TUNE2` | `40.0` | 高度缩放系数；同时出现在 `pipe_base` 和高度前置因子中 |
| `PIPE_TUNE3` | `0.5` | 高度–直径幂律指数 |
| `PIPE_TUNE_EXP_COEFF` | `1.6` | 冠幅面积直径指数 |
| `PI` | `3.141592653589793` | π，用于 `pipe_base` |
| `UNDEF` | `-9999.0` | 哨兵值；用作非树木植物功能型的 `MAXDIA` |
| `NVM` | `13` | 固定的植物功能型轴长度 |
| `NPARTS` | `8` | 固定的生物量组分轴长度 |
| `NELEMENTS` | `1` | 固定的元素轴长度 |

`MAXDIA` 是长度为 13 的植物功能型表：植物功能型 1–8（树木）取 `1.0`，植物功能型 0、9–12（裸土和非树木）取 `-9999.0`（UNDEF 哨兵值）。`cn_tree` 中的 `min(dia, MAXDIA)` 上限因此仅对树木生效，且仅当 `dia` 超过 1.0 m 时才激活。

## 形状轴编码

| 轴 | 状态 | 值 |
|----|------|-----|
| `npts` | 运行时泛型 | 在追踪时从 `.shape[0]` 读取 |
| `nvm` | 固定 | `Closures.NVM = 13` |
| `nparts` | 固定 | `Closures.NPARTS = 8` |
| `nelements` | 固定 | `Closures.NELEMENTS = 1` |

## 说明

**模式组合：** `crown = D1 ∘ A5` — D1 应用格点级树木掩码（`PFTpresent & live_wood`）和逐植物功能型表格掩码（`IS_TREE`、`NATURAL`）；A5 将 Fortran 的 `DO j = 2, nvm` 循环融合为向量化的 `pft_loop` 掩码，广播至 `npts` 轴。

**精确几何** — crown 不涉及链式规约或分支歧义，因此跨实现比较应可达到 atol=1e-12，rtol=1e-12。
