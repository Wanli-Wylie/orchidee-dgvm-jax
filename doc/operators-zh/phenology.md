> [English](../operators/phenology.md) · **中文**

# phenology — 叶片萌发与衰老调度

`phenology` 决定每个植物功能型 (PFT) 何时启动叶片生长（`begin_leaves`），
并驱动 `leaf_frac`、`leaf_age`、`biomass` 及 `co2_to_bm` 的季节性转变。
它根据编译期表 `Closures.PHENO_MODEL` 分派至六个 PFT 专属物候启动模型之一，
并将布尔萌发信号 `begin_leaves` 作为唯一的 INTENT(out) 端口输出。
该算子是 DGVM 序列中的 STOMATE 算子。

实现位于 `src/orchidee_dgvm/operators/orchidee_phenology.py`。

Fortran 源码参考：`SUBROUTINE phenology` @
`src_stomate/stomate_phenology.f90:169-558`，加上六个分支萌发辅助子程序
（`pheno_hum`、`pheno_moi`、`pheno_humgdd`、`pheno_moigdd`、`pheno_ncdgdd`、
`pheno_ngd`）@ ORCHIDEE monorepo `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

## 算法概要

该算子依次执行四个阶段。

**§2.1 — allow\_initpheno 门控。** 布尔掩码 `allow_initpheno(npts, nvm)` 由
`when_growthinit > MIN_GROWTHINIT_TIME`（300 天）推导。第 0 列（PFT-0）无条件
强制为 `False`。

**§2.2 — when\_growthinit 推进。** 所有格点无论是否萌发，均执行
`when_growthinit[:, :] += dt`。

**§3 — 逐 PFT 叶片萌发。** 驱动器对 PFT 1–12 循环。对每个 PFT，从
`Closures.PHENO_MODEL`（编译期 13 元素元组）查找萌发模型，Python `if/elif`
在追踪期选择六个萌发辅助函数之一，生成布尔列 `begin_j(npts,)`。六种模型如下：

| 模型 | 辅助函数 | 关键条件 |
|------|----------|----------|
| `"moi"` | `_pheno_moi` | `moiavail_week > moiavail_month` 且 `time_hum_min > HUM_MIN_TIME`，或 `moiavail_month >= moiavail_always` |
| `"hum"` | `_pheno_hum` | `moiavail_week >= availability_crit` 且 `moiavail_month < moiavail_week`，或 `moiavail_month >= moiavail_always` |
| `"humgdd"` | `_pheno_humgdd` | GDD ≥ 以长期气温为参数的二次阈值，气温升温，湿度上升 |
| `"moigdd"` | `_pheno_moigdd` | GDD ≥ 二次阈值，气温升温，湿度上升，可选 `PHENO_MOIGDD_T_CRIT` 下限 |
| `"ncdgdd"` | `_pheno_ncdgdd` | `gdd_midwinter >= gdd_min(ncd)`，其中 `gdd_min = GDDNCD_REF / exp(GDDNCD_CURVE * ncd) − GDDNCD_OFFSET`；萌发时将 `gdd_midwinter` 重置为 UNDEF |
| `"ngd"` | `_pheno_ngd` | `ngd_minus5 >= NGD_CRIT` 且周均气温 > 月均气温 |
| `"none"` | — | `begin_j = False`（常绿型；无萌发检测） |

所有辅助函数均以 `PFTpresent[:, j] & allow_initpheno[:, j]` 对结果进行门控。
`_pheno_ncdgdd` 辅助函数还返回更新后的 `gdd_midwinter` 列（萌发时重置为 UNDEF），
该列通过工作数组线程化传递。最终 `begin_leaves(npts, nvm)` 由 `jnp.stack` 组装。

**§4 序言 — LastTsYear 常绿恢复块**（由 `last_ts_year_int` 门控）。仅当
`last_ts_year_int != 0` 时执行。对每个满足 `ALWAYS_INIT[j] == True` 且
`PHENO_MODEL[j] == "none"` 的 PFT，在 `veget_cov_max > MIN_SECHIBA` 且
`leaf_bm < MIN_SECHIBA` 的格点注入生物量：`lm_min = LAI_INITMIN[j] / SLA[j]`
分别加至叶片碳库和根碳库，`co2_to_bm` 增加 `2 * lm_min / dt`。

**§4 — 萌发时叶片生长与生物量分配。** 对每个 `begin_j` 为 True 且
`leaf_bm < lm_min` 的 PFT：从储备碳（`ICARBRES`）提取碳量（上限为 `2 * lm_min`）；
若 `ALWAYS_INIT[j]` 且储备不足，差额计入 `co2_to_bm`；叶片和根生物量各获得
提取碳量的一半。萌发时 `when_growthinit` 重置为 0。`leaf_frac[:, j, 0]` 设为
1.0，其余龄级设为 0.0；`leaf_age` 所有龄级清零。

## 组合模式

```
phenology = D3 ∘ D1 ∘ A5
```

- **D3** — 逐 PFT 的 `SELECT CASE (pheno_model(j))` 是 7 路枚举分派。
  `PHENO_MODEL` 为 Closures 固化的编译期表；逐 PFT 循环在追踪期静态展开，
  每次迭代的萌发辅助函数在追踪期由 Python `if` 选择。
- **D1** — 逐格点的字段值谓词（`PFTpresent`、`allow_initpheno`、`begin_leaves`、
  生物量阈值），通过 `jnp.where` 掩码更新在 `npts` 轴上实现。
- **A5** — 逐格点逐 PFT 的逐点算术，在格点轴上广播 `jnp` 运算。
- §4 序言 LastTsYear 块在相同的 D1/A5 结构上添加了一个 **D2** 标量全块门控。

## 形状轴编码

| 轴 | 类型 | 值 |
|----|------|-----|
| `npts` | 运行期泛型 | 追踪期从 `.shape[0]` 读取 |
| `nvm` | 固化 | `Closures.NVM = 13` |
| `nleafages` | 固化 | `Closures.NLEAFAGES = 4` |
| `nparts` | 固化 | `Closures.NPARTS = 8` |
| `nelements` | 固化 | `Closures.NELEMENTS = 1` |

## JIT 入口点

```python
JITTED_OP = jax.jit(
    phenology,
    static_argnames=("probe_id", "last_ts_year_int"),
)
```

`static_argnames` 涵盖两个追踪级关键字：

| 关键字 | 类型 | 门控内容 |
|--------|------|----------|
| `last_ts_year_int` | `int`（0 或非零） | §4 序言 LastTsYear 常绿恢复块（`stomate_phenology.f90:435-447`）。Python `if` 使其成为计算图结构变化 → 必须为静态；每个值对应一次 JIT 追踪。 |
| `probe_id` | 任意（追踪标签） | 无计算；仅由 `params.get("probe_id")` 消费，用于追踪标识。 |

## 输入端口

| 字段 | 形状 | dtype | 意图 | 描述 |
|------|------|-------|------|------|
| `dt` | `()` | float64 | in | 时间步长（天） |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT 存在掩码 |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | 最大植被覆盖度分数 |
| `t2m_longterm` | `(npts,)` | float64 | in | 长期 2 m 气温（K） |
| `t2m_month` | `(npts,)` | float64 | in | 月均 2 m 气温（K） |
| `t2m_week` | `(npts,)` | float64 | in | 周均 2 m 气温（K） |
| `maxmoiavail_lastyear` | `(npts, nvm)` | float64 | in | 上年度最大土壤湿度有效性 |
| `minmoiavail_lastyear` | `(npts, nvm)` | float64 | in | 上年度最小土壤湿度有效性 |
| `moiavail_month` | `(npts, nvm)` | float64 | in | 月均土壤湿度有效性 |
| `moiavail_week` | `(npts, nvm)` | float64 | in | 周均土壤湿度有效性 |
| `gdd_m5_dormance` | `(npts, nvm)` | float64 | in | 自 −5 °C 休眠阈值起的积温 |
| `gdd_midwinter` | `(npts, nvm)` | float64 | **inout** | 仲冬积温累积器（`ncdgdd` 萌发时重置为 UNDEF） |
| `ncd_dormance` | `(npts, nvm)` | float64 | in | 休眠期冷却日数 |
| `ngd_minus5` | `(npts, nvm)` | float64 | in | −5 °C 以上生长日数 |
| `time_hum_min` | `(npts, nvm)` | float64 | in | 自最小湿度有效性以来的时间 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | **inout** | 按部位和元素划分的 PFT 生物量 |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | **inout** | 各龄级叶片占比 |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | **inout** | 各龄级叶片年龄 |
| `when_growthinit` | `(npts, nvm)` | float64 | **inout** | 自上次生长启动以来的时间（天；每步递增，萌发时重置为 0） |
| `co2_to_bm` | `(npts, nvm)` | float64 | **inout** | 碳同化至生物量的 CO2 通量（gC m−2 day−1） |

> `gpp` 和 `senescence` 在源代码中声明为 INTENT(in) 端口，但函数体不读取，
> 已从 `Inputs` 中**剔除**。

## 输出端口

`OUTPUT_PORTS` 列出算子写回共享状态的所有字段：

| 端口 | 形状 | dtype | 意图 | 描述 |
|------|------|-------|------|------|
| `gdd_midwinter` | `(npts, nvm)` | float64 | inout | `ncdgdd` 萌发时重置为 UNDEF |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 萌发时更新叶/根/储备碳 |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 萌发时龄级分数重置为 `[1,0,0,0]` |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | inout | 萌发时龄级值清零 |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | 每步递增；萌发时重置为 0 |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | 储备不足时计入 CO2 亏缺 |
| `begin_leaves` | `(npts, nvm)` | bool | **out** | 当前时间步长的叶片萌发信号 |

## 关键 Closures 常数

| 名称 | 值 | 含义 |
|------|----|------|
| `MIN_GROWTHINIT_TIME` | 300.0 | 允许再次萌发所需的最小生长启动后天数 |
| `MOIAVAIL_ALWAYS_TREE` | 1.0 | 乔木类 PFT 无条件萌发的湿度有效性阈值 |
| `MOIAVAIL_ALWAYS_GRASS` | 0.6 | 草本类 PFT 的同类阈值 |
| `T_ALWAYS_ADD` | 10.0 | 加至 ZERO_CELSIUS（273.15）以得到 `t_always` 气温门控的偏移量 |
| `GDDNCD_REF` | 603.0 | `ncdgdd` 萌发曲线的参考积温 |
| `GDDNCD_CURVE` | 0.0091 | `ncdgdd` 萌发曲线的指数衰减系数 |
| `GDDNCD_OFFSET` | 64.0 | `ncdgdd` 萌发曲线的减法偏移量 |
| `UNDEF` | −9999.0 | 未初始化/无效字段的哨兵值 |
| `MIN_SECHIBA` | 1.0e-8 | 植被覆盖度和生物量检测的近零保护值 |
| `ZERO_CELSIUS` | 273.15 | 气温换算的开尔文偏移量 |

PFT 索引闭包（`PHENO_MODEL`、`IS_TREE`、`SLA`、`LAI_INITMIN`、`ALWAYS_INIT`、
`HUM_FRAC`、`HUM_MIN_TIME`、`PHENO_GDD_CRIT_C/B/A`、`PHENO_MOIGDD_T_CRIT`、
`NGD_CRIT`、`NCDGDD_TEMP`）是在导入时从 `constantes_mtc.f90` / `stomate_data.f90`
固化的 13 元素元组。

## 注记

**`last_ts_year_int` 模式标志。** 唯一的行为模式标志。当值非零（日历年最后一个
时间步长）时，§4 序言常绿恢复块为满足 `PHENO_MODEL == "none"` 且
`ALWAYS_INIT == True` 的常绿型 PFT 注入 `lm_min = LAI_INITMIN[j] / SLA[j]`
至叶片和根碳库（仅限植被覆盖存在但叶片生物量已崩塌的格点）。Python 语句
`if last_ts_year:` 使其成为计算图结构变化，需要单独的 JIT 追踪。

**`begin_leaves` 类型。** Fortran 源码中 `begin_leaves` 为 LOGICAL 类型；JAX
核以布尔类型（布尔列的 `jnp.stack`）输出。共享状态接口可将其以 `float64`
（0.0/1.0）表示，以保持链中数值一致性。

**`ncdgdd` inout 耦合。** `gdd_midwinter` 在萌发循环内既被读取又被写入：
`_pheno_ncdgdd` 在萌发时将该列重置为 UNDEF，更新后的数组通过工作副本线程化
传递，然后再组装最终的 `Outputs`。

**链路状态。** `phenology` 已存在于算子库中，但尚未接入当前活动链。
