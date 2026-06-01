> [English](../operators/cover.md) · **中文**

# cover — 覆盖度变化时的碳守恒稀释-重标定

`cover` 在两个连续 DGVM 时间步长之间，每当植被分数覆盖度发生变化时，对生物量、凋落物、土壤碳及呼吸碳库进行重新平衡。它位于 DGVM 植被动态序列的末端（fire → kill → gap → light → establish → crown → **cover**），在下一时间步长开始前将所有碳循环碳库与新计算的 `veget_cov_max` 进行协调。

实现代码位于 `src/orchidee_dgvm/operators/orchidee_cover.py`。

源代码参考：`SUBROUTINE cover` @ `src_stomate/lpj_cover.f90`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

## 算法

主体按两个顺序阶段执行。

**第一阶段 — 新 `veget_cov_max`（源码 L427–L453）。** 对于每个格点，算子将植物功能型分为三组：裸土格点（`IBARE_SECHIBA = 0`）、自然非裸土植物功能型和农业非裸土植物功能型。农业覆盖度分数直接使用（通过 `veget_cov_max` 传入）。每个自然植物功能型的冠层覆盖度计算为 `crown_cover = ind × cn_ind`。若汇总的自然冠层覆盖度超过未被农业占用的土地分数（`frac_nat`），则所有自然植物功能型按比例缩减（`nat_scale = frac_nat / sum_natveg`）；保护条件 `frac_nat > MIN_STOMATE` 防止除以接近零的值。裸土覆盖度随后设为残差：`max(1 − Σ veget_cov_max[1:], 0)`。

**第二阶段 — 碳守恒稀释-重标定（源码 L1455–1534）。** 覆盖度变化量 `Δ = veget_cov_max − veget_cov_max_old` 驱动施主/受主重新分配。满足 `Δ < −MIN_STOMATE` 的植物功能型为施主；其在总收缩量中的分数权重为 `donor_weight[j] = Δ[j] / Σ_donor Δ`。对于每个扩张植物功能型（`Δ > MIN_STOMATE`），新的单位面积碳库浓度为：

```
pool_new[j] = (pool_old[j] × cov_old[j] + dilu[j] × Δ[j]) / cov_new[j]
```

其中 `dilu[j] = Σ_k donor_weight[k] × pool_old[k]` 是施主加权均值。该模式分别应用于 `litter`（5-D，对 nlitt/nvm/nlevs/nelements 的 einsum）、`carbon`（3-D）、`turnover_daily` 和 `bm_to_litter`（4-D），以及所有 2-D 通量场（`gpp_daily`、`resp_growth`、`resp_maint`、`resp_hetero`、`resp_hetero_litter`、`resp_hetero_soil`、`co2_to_bm`、`co2_fire`）。生物量单独以质量守恒方式重标定：凡 `veget_cov_max > MIN_STOMATE` 处，`biomass_new = biomass_old × cov_old / cov_new`（无施主捐献，源码 L1530–1532）。

`lai` 在完整参数列表中保持传递以保证接口对称性，但主体既不读取也不写入它。

## 即时（JIT）编译入口

```python
JITTED_OP = jax.jit(cover, static_argnames=("probe_id", "ok_dgvm_i"))
```

| 静态关键字参数 | 类型 | 默认值 | 控制内容 |
|---|---|---|---|
| `ok_dgvm_i` | `int`（0 或 1） | `1` | 为 `0` 时，镜像 F90 中 L1426 的 `IF (ok_dgvm) THEN … END IF`：整个主体被跳过，所有 15 个输出端口等于其输入。在 JAX 追踪时折叠。 |
| `probe_id` | `str` | `""` | 仅用于追踪标记；在任何计算之前被消耗并删除（`del probe_id`）。不影响数值结果。 |

## 输入

除特别说明外，所有字段均为 `float64`。形状符号使用模块文档字符串中的轴名称；`npts` 和 `nvm` 为运行时泛型（从张量形状读取）；其余轴为源码保留型。

| 字段 | 形状 | 意图 | 描述 |
|---|---|---|---|
| `cn_ind` | `(npts, nvm)` | in | 每个植物功能型每个个体的冠层面积 |
| `ind` | `(npts, nvm)` | in | 每个植物功能型的个体数量 |
| `veget_cov_max_old` | `(npts, nvm)` | in | 前一 DGVM 时间步长的分数覆盖度 |
| `lai` | `(npts, nvm)` | inout（直通） | 叶面积指数 — 保持不变地传递 |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | 凋落物碳库 |
| `carbon` | `(npts, ncarb, nvm)` | inout | 土壤碳库 |
| `biomass` | `(npts, nvm, nparts, nelements)` | inout | 生物量分量 |
| `veget_cov_max` | `(npts, nvm)` | inout | 分数覆盖度（在第一阶段更新） |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | inout | 日周转通量 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | inout | 生物量转凋落物通量 |
| `co2_to_bm` | `(npts, nvm)` | inout | CO₂转生物量通量 |
| `co2_fire` | `(npts, nvm)` | inout | CO₂火灾排放通量 |
| `resp_hetero` | `(npts, nvm)` | inout | 总异养呼吸 |
| `resp_hetero_litter` | `(npts, nvm)` | inout | 凋落物异养呼吸 |
| `resp_hetero_soil` | `(npts, nvm)` | inout | 土壤异养呼吸 |
| `resp_maint` | `(npts, nvm)` | inout | 维持呼吸 |
| `resp_growth` | `(npts, nvm)` | inout | 生长呼吸 |
| `gpp_daily` | `(npts, nvm)` | inout | 日总初级生产力 |
| `natural` | `(nvm,)` | in（bool，线路暂存） | 逐植物功能型标志：`True` = 自然植物功能型 |

## 输出端口

`OUTPUT_PORTS` 中列出的 15 个端口按源码参数列表顺序重新发出。

| 端口 | 形状 | 描述 |
|---|---|---|
| `lai` | `(npts, nvm)` | 直通（主体不修改） |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | 稀释-重标定后的凋落物碳库 |
| `carbon` | `(npts, ncarb, nvm)` | 稀释-重标定后的土壤碳 |
| `biomass` | `(npts, nvm, nparts, nelements)` | 质量守恒后的生物量 |
| `veget_cov_max` | `(npts, nvm)` | 更新后的分数覆盖度 |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | 稀释-重标定后的周转通量 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | 稀释-重标定后的生物量转凋落物通量 |
| `co2_to_bm` | `(npts, nvm)` | 稀释-重标定后的 CO₂转生物量通量 |
| `co2_fire` | `(npts, nvm)` | 稀释-重标定后的火灾排放 |
| `resp_hetero` | `(npts, nvm)` | 稀释-重标定后的异养呼吸 |
| `resp_hetero_litter` | `(npts, nvm)` | 稀释-重标定后的凋落物呼吸 |
| `resp_hetero_soil` | `(npts, nvm)` | 稀释-重标定后的土壤呼吸 |
| `resp_maint` | `(npts, nvm)` | 稀释-重标定后的维持呼吸 |
| `resp_growth` | `(npts, nvm)` | 稀释-重标定后的生长呼吸 |
| `gpp_daily` | `(npts, nvm)` | 稀释-重标定后的日总初级生产力 |

## 闭包常量

来自 `class Closures` 的常量，每项均映射至 commit `79e97066` 的源码行：

| 名称 | 值 | 源模块 | 含义 |
|---|---|---|---|
| `ZERO` | `0.0` | `constantes_var.f90:218` | 浮点零 |
| `UN` | `1.0` | `constantes_var.f90:220` | 浮点一 |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | 用于保护除法并启用/禁用更新的下限 |
| `IBARE_SECHIBA` | `0` | F90 `ibare_sechiba = 1`（0-based） | 植物功能型数组中裸土格点的列索引 |
| `ICARBON` | `0` | F90 `icarbon = 1`（0-based） | 元素轴中的碳元素索引 |

## 形状轴编码

| 轴 | 类型 | 解析方式 |
|---|---|---|
| `npts` | 运行时泛型 | `ind.shape[0]` |
| `nvm` | 运行时泛型 | `veget_cov_max.shape[1]` |
| `nparts` | 源码保留型 | `biomass.shape[2]` |
| `nelements` | 源码保留型 | `biomass.shape[3]` |
| `nlitt` | 源码保留型 | `litter.shape[1]` |
| `nlevs` | 源码保留型 | `litter.shape[3]` |
| `ncarb` | 源码保留型 | `carbon.shape[1]` |

## 说明

**`co2_fire` 穿线。** `co2_fire` 是原位端口（而非纯输出）。该链必须显式地穿线传递它，因为它可能在同一时间步长内同时被 fire 算子和 cover 更新。

**生物量重标定与稀释的区别。** 生物量采用与其他碳库不同的守恒策略：无施主捐献步骤，仅进行直接覆盖度比例重标定（`biomass × cov_old / cov_new`），条件为 `veget_cov_max > MIN_STOMATE`。这与源码 L1530–1532 精确对应。

**容差。** 施主/受主稀释涉及对完整链状态张量的链式 einsum、where 和 divide 运算；与参考实现的数值一致性预期为 `atol=1e-10, rtol=1e-7`（比较简单的算子更宽松）。
