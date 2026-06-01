> [English](../operators/prescribe.md) · **中文**

# prescribe — 初始化时指定 PFT 定殖状态与生物量

`prescribe`（STOMATE `stomate_prescribe.f90:90-346`）负责植物功能型 (PFT) 的强制
初始化：利用异速生长管道模型关系计算冠层面积和个体密度，随后在模拟开始（不存在
重启文件时）为各 PFT 设定初始生物量库、叶龄分数和建群状态。

该算子已存在于算子库中（实现于
`src/orchidee_dgvm/operators/orchidee_prescribe.py`），但尚未接入当前模拟链。

## 算法概述

主体对 PFT 静态展开循环（`j = 1 … nvm-1`；j = 0 裸土槽始终跳过），顺序执行两个
计算块。

**块 1 — 冠层面积与密度更新**（来源 `:126-248`，始终执行）

在 L1 门控条件下（见模式标志），每个 PFT 的 `cn_ind` 首先被清零。对于覆盖度为正
（`veget_cov_max > 0`）的乔木 PFT，木质量由地上心材、地下心材、地上边材和地下边
材碳库之和乘以 `veget_cov_max` 计算得到。当木质量超过 `MIN_STOMATE` 时，管道模型
方程推导茎干直径和冠层面积（`cn_ind`）及个体密度（`ind`）；一致性检验
（`cn_ind * ind > 1.002 * veget_cov_max`）触发不动点分支重新计算 `ind`。当木质量
接近零时，`cn_ind` 退回到最大值（`pipe_tune1 * maxdia^pipe_tune_exp_coeff`）。对于
草本 PFT，覆盖度为正的格点 `cn_ind` 设为 1。最终，个体密度统一重算为
`ind = veget_cov_max / cn_ind`（其余格点为零）。

**块 2 — 首次调用初始化**（来源 `:255-342`，仅当 `firstcall_prescribe = TRUE` 且
不存在重启文件时进入）

在静态植被门控条件下（见模式标志），覆盖度超过 `MIN_STOMATE` 且所有碳库为零的格
点将接受指定：

- *乔木 PFT*：所有生物量分量由 `bm_sapl * bm_sapl_rescale * ind / veget_cov_max`
  播种。对于具有季节性物候的乔木（`pheno_code != 0`），叶片生物量和第一叶龄分数
  清零（季节初无叶）。`when_growthinit` 设为 `LARGE_VALUE`；`co2_to_bm` 按单位
  时间指定碳量递增（`sum(biomass[...,icarbon]) / dt`）。
- *草本 PFT*：仅碳储备分量（`icarbres`）由
  `bm_sapl[icarbres] * ind / veget_cov_max` 播种。叶龄分数和 `when_growthinit`
  的处理方式与乔木相同。
- 两种情况下，`PFTpresent` 在覆盖度超过 `MIN_STOMATE` 的格点设为 `True`，
  `everywhere` 设为 1。

模式组合（来自模块文档字符串）：`prescribe = D2 (mode-flag gates) ∘ D1 (per-cell /
per-PFT predicates) ∘ A5 (per-PFT static-unrolled per-cell columnwise
arithmetic)`。格点间无读写依赖。

## 即时（JIT）编译入口

```python
JITTED_OP = jax.jit(
    prescribe,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i",
                     "restart_none_i"),
)
```

函数签名为：

```python
def prescribe(
    inputs: Inputs,
    *,
    ok_dgvm_i: int = 0,
    lpj_gap_const_mort_i: int = 1,
    restart_none_i: int = 1,
    probe_id: str = "",
) -> Outputs:
```

### 模式标志（静态关键字参数）

三个标志均为 `int`（0/1），在追踪时折叠；不同整数值生成不同的编译图。

| 标志 | 默认值 | 门控范围 |
|------|--------|----------|
| `ok_dgvm_i` | `0` | **块 1 L1 门控**（`:130`）：当 `(not ok_dgvm AND lpj_gap_const_mort) OR (not natural[j])` 时冠层/密度更新对该 PFT 生效。若 `ok_dgvm=True`、`lpj_gap_const_mort=False` 且 `natural[j]=True`，整个冠层块被跳过。**块 2 静态植被门控**（`:270`）：`ok_dgvm=False` 时所有 PFT 均接受指定；`ok_dgvm=True` 时仅覆盖度为正的非自然 PFT 被指定。 |
| `lpj_gap_const_mort_i` | `1` | 参与块 1 L1 门控的合取：`(not ok_dgvm AND lpj_gap_const_mort)`。选择 LPJ-GAP 常数死亡率分支。 |
| `restart_none_i` | `1` | 完全门控块 2：`restart_none=True`（无重启文件）且 `firstcall=True` 时执行首次调用初始化；`restart_none=False` 时跳过块 2。 |
| `probe_id` | `""` | 仅用于追踪标记；不参与数值计算。 |

## 输入端口

| 字段 | 形状 | 数据类型 | 意向 | 描述 |
|------|------|----------|------|------|
| `veget_cov_max` | `(npts, nvm)` | float64 | in | 各 PFT 最大植被覆盖度分数，0–1 |
| `dt` | `()` | float64 | in | 时间步长，单位：天 |
| `PFTpresent` | `(npts, nvm)` | bool | inout | 格点上该 PFT 是否存在 |
| `everywhere` | `(npts, nvm)` | float64 | inout | PFT 无处不在指示量（1 = 全域存在） |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | 自生长季开始以来的天数 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 生物量库，gC m⁻² |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 叶龄级分数（存在叶片时加和为 1） |
| `ind` | `(npts, nvm)` | float64 | inout | 个体密度，individuals m⁻² |
| `cn_ind` | `(npts, nvm)` | float64 | inout | 单个个体的冠层面积，m² |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | 归因于生物量指定的 CO₂ 通量，gC m⁻² day⁻¹ |
| `natural` | `(nvm,)` | bool | 闭包 | 该 PFT 是否为自然（非农业）类型 |
| `is_tree` | `(nvm,)` | bool | 闭包 | 该 PFT 是否为乔木（相对于草本） |
| `pheno_code` | `(nvm,)` | int | 闭包 | 物候模型代码；`0` = 无季节性，非零 = 季节性 |
| `maxdia` | `(nvm,)` | float64 | 闭包 | 各 PFT 最大茎干直径 |
| `bm_sapl` | `(nvm, nparts, nelements)` | float64 | 闭包 | 各 PFT 和分量的幼苗生物量值 |

形状轴编码：
- `npts`、`nvm` — 运行时泛型（从 `veget_cov_max.shape` 读取）。
- `nparts`、`nelements` — 保留与源码一致（从 `biomass.shape[2:4]` 读取）。
- `nleafages` — 保留与源码一致（从 `leaf_frac.shape[2]` 读取）。

## 输出端口

8 个 `INTENT(inout)` 状态字段在更新后重新发出（在模块级 `OUTPUT_PORTS` 中声明）：

| 端口 | 形状 | 更新来源 |
|------|------|----------|
| `PFTpresent` | `(npts, nvm)` | 块 2：`veget_cov_max > MIN_STOMATE` 处设为 `True` |
| `everywhere` | `(npts, nvm)` | 块 2：`veget_cov_max > MIN_STOMATE` 处设为 `1.0` |
| `when_growthinit` | `(npts, nvm)` | 块 2：指定格点设为 `LARGE_VALUE` |
| `biomass` | `(npts, nvm, nparts, nelements)` | 块 2：由 `bm_sapl`（乔木）或 `bm_sapl[icarbres]`（草本）播种 |
| `leaf_frac` | `(npts, nvm, nleafages)` | 块 2：清零后令叶龄级 0 = 1.0（季节性乔木则一并清零） |
| `ind` | `(npts, nvm)` | 块 1：由管道模型重算或设为 `veget/cn_ind` |
| `cn_ind` | `(npts, nvm)` | 块 1：由管道模型异速生长关系重算或设为 1.0（草本） |
| `co2_to_bm` | `(npts, nvm)` | 块 2：累加指定碳通量 |

## 关键闭包常数

`Closures` 类中的源码锁定常数（以源码默认值烘焙；差分证据仅对源码默认部署有效）：

| 名称 | 数值 | 含义 |
|------|------|------|
| `PI` | `3.141592653589793` | π（constantes_var.f90 `:216`） |
| `MIN_STOMATE` | `1.0e-8` | 生物量/覆盖度保护用近零阈值（`:130`） |
| `LARGE_VALUE` | `1.0e33` | 首次调用时 `when_growthinit` 的哨兵值（`:131`） |
| `PIPE_TUNE1` | `100.0` | 管道模型系数：冠层面积前置因子（`:819`） |
| `PIPE_TUNE2` | `40.0` | 管道模型系数：茎干直径比例因子（`:821`） |
| `PIPE_TUNE3` | `0.5` | 管道模型指数修正项（`:823`） |
| `PIPE_DENSITY` | `2.0e5` | 管道模型中使用的木材密度（`:827`） |
| `PIPE_TUNE_EXP_COEFF` | `1.6` | 冠层面积指数（`:831`） |
| `BM_SAPL_RESCALE` | `40.0` | 指定时幼苗生物量缩放因子（`:1028`） |
| `ILEAF` | `0` | 0-based 索引：叶片分量（Fortran `ileaf=1`） |
| `ISAPABOVE` | `1` | 0-based 索引：地上边材（Fortran `isapabove=2`） |
| `ISAPBELOW` | `2` | 0-based 索引：地下边材（Fortran `isapbelow=3`） |
| `IHEARTABOVE` | `3` | 0-based 索引：地上心材（Fortran `iheartabove=4`） |
| `IHEARTBELOW` | `4` | 0-based 索引：地下心材（Fortran `iheartbelow=5`） |
| `ICARBRES` | `7` | 0-based 索引：碳储备分量（Fortran `icarbres=8`） |
| `ICARBON` | `0` | 0-based 索引：碳元素（Fortran `icarbon=1`） |

可通过名单调整的参数（`pipe_*`、`bm_sapl_rescale`）以源码默认字面量烘焙；本候选
实现的差分证据仅对源码默认部署有效。

## 来源与适用范围

源码记录：`SUBROUTINE prescribe` 位于
`source/orchidee/ORCHIDEE/src_stomate/stomate_prescribe.f90:90-346`，提交
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`（anyearth monorepo HEAD）。生命周期
辅助子程序 `SUBROUTINE prescribe_clear`（`:52-54`）重置模块级 `SAVE` 标志
`firstcall_prescribe`；JAX 候选实现不保持持久状态，因此该操作为空操作。

JAX 候选实现始终取 `firstcall_prescribe = True`。`printlev` 门控的诊断
`WRITE` 块（`:257-263`）已省略。原始共享状态头部所列字段（`age`、
`lm_lastyearmax`、`npp_longterm`、`senescence`）不存在于 JAX `Inputs`
数据类中，也不由本内核写入 — 当前端口面只覆盖锁定提交中 Fortran 主体明确处理的
8 个 `INTENT(inout)` 字段。
