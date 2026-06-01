> [English](state_contract.md) · **中文**

# DGVM-STOMATE 共享状态契约

> **契约，版本 1.0**
>
> 本文档是 `ModelState` pytree 的权威规范——该 pytree 由 JAX 组合在各阶段间传递。
> 文档定义了 32 个字段名称、各字段的形状与数据类型，以及每个阶段可以修改的字段集合。
> 在形状、数据类型以及每阶段写入面上，本文档具有规范性；
> 在数值内容上，本文档**不具有**规范性（数值正确性由集成测试的通过/失败标准决定，而非契约的范畴）。

组合在 **nvm=13** 下运行，维度常量为：
`NVM=13, NPARTS=8, NELEMENTS=1, NLITT=2, NLEVS=2, NLEAFAGES=4, NCARB=3, NBPOOLS=7, NBNEIGHB=8`。

## §1. 入口状态 (stage_in)

入口状态由以下两部分合并而成：

1. 完整的 ModelState pytree（`orchidee_dgvm.dynamics.state` 中的 `ModelState` 数据类）。
   在阶段间传递的 32 个字段在此定义。
2. 边界强迫场（一个普通 dict），为只读，从不进入各阶段可修改的状态。

ModelState 数据类定义了在阶段间传递的字段集合。边界强迫场在组合入口处（第 0 阶段）提供一次，并以关键字参数的形式贯穿各阶段传递。

### §1.1 ModelState 字段（共 32 项）

形状使用 §1 序言中固定的维度常量。

| # | 字段 | 形状 | 数据类型 | 物理含义 |
|---|------|------|----------|----------|
| 1 | `PFTpresent` | (npts, nvm) | bool | 每格点每 PFT 的存在标志 |
| 2 | `senescence` | (npts, nvm) | bool | 每 PFT 的衰老标志 |
| 3 | `RIP_time` | (npts, nvm) | float64 | 自定殖 / 再引入以来的时间 |
| 4 | `age` | (npts, nvm) | float64 | 每 PFT 的平均年龄 |
| 5 | `when_growthinit` | (npts, nvm) | float64 | 自生长初始化以来的天数（未初始化时取大值） |
| 6 | `everywhere` | (npts, nvm) | float64 | 空间存在分数（DGVM 扩张记账） |
| 7 | `cn_ind` | (npts, nvm) | float64 | 每株个体的冠层面积 |
| 8 | `ind` | (npts, nvm) | float64 | 个体密度 |
| 9 | `fireindex` | (npts, nvm) | float64 | 长期火灾指数滑动均值 |
| 10 | `firelitter` | (npts, nvm) | float64 | 用于火灾的长期地上凋落物 |
| 11 | `veget_cov_max` | (npts, nvm) | float64 | 每 PFT 的最大植被覆盖度 |
| 12 | `veget_lastlight` | (npts, nvm) | float64 | 最近一次重新计算的光竞争侧覆盖度 |
| 13 | `woodmass_ind` | (npts, nvm) | float64 | 每株个体的木质生物量 |
| 14 | `co2_to_bm` | (npts, nvm) | float64 | 进入生物量的 CO2 通量（定殖） |
| 15 | `resp_hetero` | (npts, nvm) | float64 | 异养呼吸 |
| 16 | `resp_hetero_litter` | (npts, nvm) | float64 | 异养呼吸中的凋落物分量 |
| 17 | `resp_hetero_soil` | (npts, nvm) | float64 | 异养呼吸中的土壤分量 |
| 18 | `resp_maint` | (npts, nvm) | float64 | 维持呼吸 |
| 19 | `resp_growth` | (npts, nvm) | float64 | 生长呼吸 |
| 20 | `gpp_daily` | (npts, nvm) | float64 | 日总初级生产力 |
| 21 | `height` | (npts, nvm) | float64 | 每 PFT 的平均高度 |
| 22 | `lai` | (npts, nvm) | float64 | 每 PFT 的叶面积指数 |
| 23 | `biomass` | (npts, nvm, nparts, nelements) | float64 | 每（PFT，器官，元素）的生物量 |
| 24 | `bm_to_litter` | (npts, nvm, nparts, nelements) | float64 | 生物量向凋落物的转移量 |
| 25 | `leaf_age` | (npts, nvm, nleafages) | float64 | 每 PFT 的叶龄队列 |
| 26 | `leaf_frac` | (npts, nvm, nleafages) | float64 | 每 PFT 的叶龄分数 |
| 27 | `litter` | (npts, nlitt, nvm, nlevs, nelements) | float64 | 每（凋落物库，PFT，层次）的凋落物 |
| 28 | `dead_leaves` | (npts, nvm, nlitt) | float64 | 每 PFT 的枯叶库 |
| 29 | `MatrixA` | (npts, nvm, nbpools, nbpools) | float64 | 启动积分 (spin-up) 过渡矩阵 |
| 30 | `carbon` | (npts, ncarb, nvm) | float64 | 每（土壤碳库，PFT）的碳 |
| 31 | `turnover_daily` | (npts, nvm, nparts, nelements) | float64 | 日生物量周转量 |
| 32 | `npp_longterm` | (npts, nvm) | float64 | 长期净初级生产力 (NPP) — 见 §5 注意事项 |

**字段总数：32**（29 个实数 + 2 个二阶 bool；另有三阶、四阶、五阶实数字段）。

### §1.2 边界强迫场（只读）

以下字段在组合第 0 阶段作为边界强迫场 / 配置项传入。在组合持续期间，它们为**只读**，
不属于各阶段共享状态的一部分。

| 字段 | 形状 | 数据类型 |
|------|------|----------|
| `dt` | 标量 | float64 |
| `one_year` | 标量 | float64 |
| `litterpart` | (npts, nvm, nlitt) | float64 |
| `litterhum_daily` | (npts,) | float64 |
| `t2m_daily` | (npts,) | float64 |
| `t2m_min_daily` | (npts,) | float64 |
| `Tmin_spring_time` | (npts, nvm) | float64 |
| `lignin_struc` | (npts, nvm, nlevs) | float64 |
| `turnover_longterm` | (npts, nvm, nparts, nelements) | float64 |
| `lm_lastyearmax` | (npts, nvm) | float64 |
| `neighbours` | (npts, nbneighb) | int32 |
| `resolution` | (npts, 2) | float64 |
| `need_adjacent` | (npts, nvm) | bool |
| `herbivores` | (npts, nvm) | float64 |
| `precip_annual` | (npts,) | float64 |
| `gdd0` | (npts,) | float64 |
| `avail_tree` | (npts,) | float64 |
| `avail_grass` | (npts,) | float64 |
| `regenerate` | (npts, nvm) | float64 |
| `maxfpc_lastyear` | (npts, nvm) | float64 |
| `fpc_max` | (npts, nvm) | float64 |

另有模式标志标量（`ok_dgvm`、`lpj_gap_const_mort`、`ok_herbivores`、`disable_fire`、
`spinup_analytic`、`treat_expansion`、`expansion_mode`）。这些是配置项，不是状态。

## §2. 各阶段字段族

对于 9 个阶段中的每一个，下表列出：

- **WRITTEN**（写入）：该阶段的叶算子可能修改的 ModelState 字段（即出现在叶算子
  `dataclasses.replace(state, …)` 返回值中的字段）。
- **READ**（读取）：该阶段读取但不修改的 ModelState 字段。
- **INVARIANT**（不变量）：其余字段（原样传递）。

WRITTEN 元组是可能与上一阶段*不同*的字段子集；它有助于对每个字段进行差分定位。
每个阶段均传递全部 32 个 ModelState 字段——在每个阶段边界，状态在形状上等价（§3）。

### §2.0 stage_00_fire

- 源码：`orchidee_dgvm.dynamics.fire` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE fire`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`fireindex`、`firelitter`、`biomass`、
  `ind`、`litter`、`dead_leaves`、`bm_to_litter`、`MatrixA`。
  注意：`co2_fire` 是独立的诊断返回值，**不是** ModelState 字段。
- **WRITTEN（写入，8 个）**：`("fireindex", "firelitter", "biomass", "ind", "litter", "dead_leaves", "bm_to_litter", "MatrixA")`
  仅当 `spinup_analytic=True` 时才写入 `MatrixA`；否则原样传递。契约将其列为 WRITTEN，因为叶算子具有写入权限。
- **READ（读取）**：`veget_cov_max`。
- **INVARIANT（不变量）**：其余 23 个 ModelState 字段。

### §2.1 stage_01_kill_fire

- 源码：`orchidee_dgvm.dynamics.kill` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE kill`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`senescence`、`PFTpresent`、`cn_ind`、
  `ind`、`RIP_time`、`age`、`when_growthinit`、`everywhere`、`veget_cov_max`、
  `npp_longterm`、`leaf_age`、`leaf_frac`、`biomass`、`bm_to_litter`。
- **WRITTEN（写入，14 个）**：`("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`
- **READ（读取）**：`lai`。`lm_lastyearmax` 虽被读取，但位于 ChainInputs 而非状态中。
- **INVARIANT（不变量）**：其余 17 个 ModelState 字段。

### §2.2 stage_02_gap

- 源码：`orchidee_dgvm.dynamics.gap` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE gap`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`biomass`、`ind`、`bm_to_litter`。
  `mortality` 是步骤内部诊断量，不是 ModelState 字段。
- **WRITTEN（写入，3 个）**：`("biomass", "ind", "bm_to_litter")`
- **READ（读取）**：`PFTpresent`、`npp_longterm`。
- **INVARIANT（不变量）**：其余 28 个 ModelState 字段。

### §2.3 stage_03_kill_gap

形状与 §2.1 相同（kill 是以 `whichroutine='gap'` 调用的同一 SUBROUTINE）。WRITTEN 元组相同。

- **WRITTEN（写入，14 个）**：`("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`。

### §2.4 stage_04_light

- 源码：`orchidee_dgvm.dynamics.light` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE light`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`ind`、`biomass`、`veget_lastlight`、
  `bm_to_litter`。`mortality` 在 Fortran 源码中声明为 INTENT(inout)，但子程序体从未写入——
  见 §5 注意事项 4。步骤将 stage_02 的 `mortality_gap` 传入 establish；light 的
  `mortality_light` 返回值被丢弃。
- **WRITTEN（写入，4 个）**：`("biomass", "ind", "bm_to_litter", "veget_lastlight")`
- **READ（读取）**：`PFTpresent`、`cn_ind`、`lai`、`veget_cov_max`。
- **INVARIANT（不变量）**：其余 27 个 ModelState 字段。

### §2.5 stage_05_kill_light

与 §2.1、§2.3 相同。

- **WRITTEN（写入，14 个）**：`("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`。

### §2.6 stage_06_establish

- 源码：`orchidee_dgvm.dynamics.establish` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE establish`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`leaf_age`、`leaf_frac`、`ind`、
  `biomass`、`age`、`everywhere`、`co2_to_bm`、`woodmass_ind`、`bm_to_litter`。
- **WRITTEN（写入，9 个）**：`("biomass", "ind", "age", "everywhere", "co2_to_bm", "woodmass_ind", "bm_to_litter", "leaf_age", "leaf_frac")`
- **READ（读取）**：`PFTpresent`（以 `PFTpresent_in` 传入）、`cn_ind`、`lai`、
  `npp_longterm`、`veget_cov_max`。来自 stage_02 的 `mortality` 虽被读取，但不是 ModelState 字段。
- **INVARIANT（不变量）**：其余 22 个 ModelState 字段。

### §2.7 stage_07_crown

- 源码：`orchidee_dgvm.dynamics.crown` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE crown`。
- Fortran INTENT(out)：`cn_ind`；INTENT(inout)：`veget_cov_max` 和 `height`。
  注意：`veget_cov_max` 在 Fortran 源码中声明为 INTENT(inout)，但子程序体从未写入——
  见 §5 注意事项 3。
- **WRITTEN（写入，2 个）**：`("cn_ind", "height")` 尽管 Fortran 的 INTENT(inout) 声明如此，
  契约将 `veget_cov_max` 视为 INVARIANT；这与实际的修改面一致。
- **READ（读取）**：`PFTpresent`、`ind`、`biomass`、`woodmass_ind`。
- **INVARIANT（不变量）**：其余 26 个 ModelState 字段。

### §2.8 stage_08_cover

- 源码：`orchidee_dgvm.dynamics.cover` 封装器；
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE cover`。
- 修改字段（来自 ORCHIDEE INTENT(inout) 接口）：`lai`、`litter`、`carbon`、`biomass`、
  `veget_cov_max`、`turnover_daily`、`bm_to_litter`、`co2_to_bm`、`co2_fire`、
  `resp_hetero`、`resp_hetero_litter`、`resp_hetero_soil`、`resp_maint`、
  `resp_growth`、`gpp_daily`。`co2_fire` 是每格点的火灾诊断量，以独立 kwarg 传递，
  而非 ModelState 字段。
- **WRITTEN（写入，13 个）**：`("biomass", "litter", "carbon", "veget_cov_max", "turnover_daily", "bm_to_litter", "co2_to_bm", "resp_hetero", "resp_hetero_litter", "resp_hetero_soil", "resp_maint", "resp_growth", "gpp_daily")`
- JAX 封装器**不**写入 `lai`，尽管 Fortran 的 INTENT(inout) 声明如此；`lpj_cover.f90`
  中对 `lai` 的修改仅出现在 DGVM 试运行未经历的分支中——见 §5 注意事项 2。
- **READ（读取）**：`cn_ind`、`ind`。`veget_cov_max_old` 是步骤入口时的内部快照，
  不是 ModelState 字段。
- **INVARIANT（不变量）**：其余 18 个 ModelState 字段。

### §2.9 累积修改面

所有 9 个 WRITTEN 元组的并集（任意阶段曾修改的字段）为：

```
biomass, ind, bm_to_litter, PFTpresent, cn_ind, senescence, RIP_time,
age, when_growthinit, everywhere, veget_cov_max, npp_longterm,
leaf_age, leaf_frac, fireindex, firelitter, litter, dead_leaves,
MatrixA, veget_lastlight, co2_to_bm, woodmass_ind, height, carbon,
turnover_daily, resp_hetero, resp_hetero_litter, resp_hetero_soil,
resp_maint, resp_growth, gpp_daily
```

以上共 31 个 ModelState 字段（共 32 个中的 31 个）。在 ok_dgvm 试运行中，
唯一一个从未被任何阶段修改的字段是 **`lai`**——见 §5 注意事项 2
（cover 对 `lai` 的 INTENT(inout) 仅适用于非 DGVM 模式）。

## §3. 各阶段中间状态

每个阶段结束后，共享状态在形状上与入口状态等价：相同的 32 个字段、相同的形状和数据类型，
值可能已发生变化。组合在**形状上是状态保持的**：每个叶算子接收一个 ModelState，
并返回一个 ModelState。这源于每个 `_<op>_full_state` / `_<op>_wrapper` 以
`return dataclasses.replace(state, …mutated_fields…)` 结尾——
`dataclasses.replace` 保留输入数据类的形状。

完整的 32 字段 ModelState 元组以稳定的规范顺序出现在每个阶段边界处。
§2 中的 WRITTEN 元组是每阶段的*子集*，用于通过逐字段等价性来缩小分歧归因范围。

规范字段顺序：

```
PFTpresent, senescence, RIP_time, age, when_growthinit, everywhere,
cn_ind, ind, fireindex, firelitter, biomass, bm_to_litter, leaf_age,
leaf_frac, litter, dead_leaves, MatrixA, veget_cov_max,
veget_lastlight, woodmass_ind, co2_to_bm, carbon, turnover_daily,
resp_hetero, resp_hetero_litter, resp_hetero_soil, resp_maint,
resp_growth, gpp_daily, height, npp_longterm, lai
```

## §4. 最终状态（stage_08_cover，别名 `stage_out`）

`step` 返回的最终状态在形状上与入口状态相同：相同的 32 个 ModelState 字段、相同的形状、
相同的数据类型。等价性在最终边界处**逐字段**评估，使用以下容差标准：

- `ABS_TOL = 1e-10`
- `REL_TOL = 1e-7`
- 通过标准：每个字段满足 `max_abs <= ABS_TOL OR max_rel <= REL_TOL`

对于组合级等价性，相同的逐字段标准应用于*每个*阶段边界（从 `stage_00_fire` 到
`stage_08_cover`），而不仅仅是最终边界，从而在分歧出现时可以进行阶段级归因。

### §4.1 非状态诊断量（不属于契约范围）

`step` 还在 ModelState 之外返回两个诊断量：

- `co2_fire` — 火灾侧 CO2 诊断量。Fortran fire 将其声明为 INTENT(out)；
  Fortran cover 将其声明为 INTENT(inout)。JAX 封装器通过独立 kwarg 传递，而非通过 ModelState。
- `mortality` — 来自 gap 的每 PFT 死亡率。（light 的 Fortran INTENT(inout) 声明
  是误声明；子程序体从未写入——见 §5 注意事项 4。）

这些不是 ModelState 字段。

## §5. 字段数据来源与已知注意事项

每条记录了 JAX 实现与上游 Fortran SUBROUTINE INTENT 声明之间的已知分歧
（来自 ORCHIDEE 源文件 `stomate_lpj.f90`、`lpj_cover.f90` 等）。
§2 中各阶段的 WRITTEN 注释遵循实际的修改面，而非在有分歧时遵循 Fortran INTENT 声明。

### §5.1 `npp_longterm` — kill 上的 INTENT(inout)，修改受门控

- **Fortran kill SUBROUTINE**（`stomate_lpj.f90`）：声明为 INTENT(inout)；
  修改受 `IF (.NOT. is_tree(j) .AND. .NOT. lpj_gap_const_mort)` 门控。
- **试运行制度**：`ok_dgvm=.TRUE.`，`lpj_gap_const_mort=.FALSE.`——
  仅当两个门均开启时修改路径才可达，而在试运行中二者均未开启。
  为保持组合对称性而作为状态传递。

### §5.2 `lai` — cover 上的 INTENT(inout)（DGVM 不活跃）

- **Fortran stomate_lpj 驱动器**：将 `lai_in` 声明为 INTENT(in)；仅将局部变量
  `lai_local` 以 INTENT(inout) 传入 cover 调用。
- **JAX `cover` 封装器**：不写入 `lai`。`lpj_cover.f90` 中对 `lai` 的修改
  仅出现在 DGVM 试运行未经历的分支中。
- **契约处理**：`lai` 存在于入口状态中，在试运行中作为 INVARIANT 贯穿每个阶段传递。

### §5.3 `veget_cov_max` — Fortran crown 上的 INTENT(inout)，从未写入

- **Fortran `crown` SUBROUTINE**（`stomate_lpj.f90`）：声明 `veget_cov_max` 为
  INTENT(inout)，但子程序体仅读取 `PFTpresent`、`ind`、`biomass`、`woodmass_ind`，
  并写入 `cn_ind` 和 `height`。
- **JAX `crown` 封装器**：一致地仅写入 `cn_ind` 和 `height`。
- **契约处理**：WRITTEN = `("cn_ind", "height")`。Fortran 的 INTENT(inout) 声明范围过宽。

### §5.4 `mortality` — Fortran light 上的 INTENT(inout)，从未写入

- **Fortran `light` SUBROUTINE**（`stomate_lpj.f90`）：声明 `mortality` 为
  INTENT(inout)，但子程序体从未写入；仅计算了局部数组 `light_death`。
- **组合语义**：establish（第 6 阶段）消费的 `mortality` 来自 gap（第 2 阶段）的输出，
  由 `step` 负责传递。
- **契约处理**：`mortality` 不在 ModelState 中。

### §5.5 `co2_fire` — fire 上的 INTENT(out)，cover 上的 INTENT(inout)

- **Fortran**：fire 声明为 INTENT(out)；cover 声明为 INTENT(inout)。
- **JAX**：不是 ModelState 字段；通过 `co2_fire` kwarg 贯穿 cover 传递。
- **已知不完整**：JAX cover 省略了 `co2_fire` 的稀释重缩放项。这是一个已知的数值注意事项，
  而非契约分歧。若某个样本触发了 cover 的 delta 为正的格点，逐字段等价性将在组合层面暴露此问题。
- **契约处理**：不在 ModelState 中；见 §4.1。

### §5.6 布尔值 — 在传输格式中表示为 int 0/1

- `PFTpresent` 和 `senescence` 在 ModelState 中为 Python `bool`，但在序列化形式中可能被
  输出为 int32（0/1）。
- **契约处理**：共享状态字典中的数据类型为 bool。解析器在构建共享状态字典时，
  **必须**将 0/1 转换为 bool，以保证逐字段相等性成立。

## §6. 契约版本管理

每次非外观性契约修订均递增版本号（1.0 → 1.1 → …）。当前版本为 **1.0**。

## §7. 参考资料

ORCHIDEE Fortran 源码（上游，本仓库不包含）：

- `stomate_lpj.f90` — SUBROUTINE fire、kill、gap、light、crown、cover、establish。
- `lpj_cover.f90` — cover 子程序详情（lai 非 DGVM 分支，co2_fire 重缩放）。

仓库内源码：

- `dynamics/state.py` — `STAGES`、`OPERATORS` 及 `ModelState` 数据类（32 个字段）、
  `default_initial_state`、`default_forcings`。
- `dynamics/step.py` — `step(state, forcings) -> state`：纯 DGVM 组合。
- `orchidee_dgvm.dynamics` — 各阶段封装器（fire、kill、gap、light、crown、cover、
  establish）、前向驱动器（`forward.py`）及启动积分驱动器（`spinup.py`）。
