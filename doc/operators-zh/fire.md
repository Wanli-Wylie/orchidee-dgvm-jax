> [English](../operators/fire.md) · **中文**

# fire — 计算火烧驱动的生物量损失和 CO2 排放

`fire` 是 ORCHIDEE STOMATE 动态全球植被模型 (DGVM)（`lpj_fire.f90`）中的逐格点倾向算子。它位于植被动态序列的开头（fire → kill → gap → light → establish → crown → cover），量化每个时间步长内被火烧消耗的地上生物量和凋落物，将消耗的碳质量路由至 CO2 通量，并原位调整 INTENT(inout) 碳库。

实现位于 `src/orchidee_dgvm/operators/orchidee_fire.py`。

Fortran 权威源代码：`SUBROUTINE fire` @ `src_stomate/lpj_fire.f90:120–519`，
提交 `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

---

## 计算内容

该算子按照与 Fortran 源代码对应的五个编号章节逐步执行。

**§1 — 初始化输出。**
`co2_fire` 初始化为形状 `(npts, nvm)` 的 float64 零数组；所有其他输出在更新前从 inout 输入中继承。

**§2 — 火烧概率（`lpj_fire.f90:257–299`）。**
将每个植物功能型 (PFT) 的地上代谢性凋落物和结构性凋落物求和得到 `litter_above`。在温度高于 0 °C 且凋落物非零时，利用 PFT 易燃性加权（`flam`）的凋落物比例构建湿度限制因子（`moistlimit`）。当日无量纲火险指数为：

```
fireindex_daily = exp(−π · (litterhum_daily / moistlimit)²)
```

当 `moistlimit > MIN_STOMATE` 时成立，否则为零。`fireindex` 和 `firelitter` 随后以 30 天时间常数（`TAU_FIRE = 30.0`）进行指数移动平均更新：

```
fireindex = ((TAU_FIRE − dt)·fireindex + dt·fireindex_daily) / TAU_FIRE
firelitter = ((TAU_FIRE − dt)·firelitter + dt·litter_above) / TAU_FIRE
```

PFT 0（裸土哨兵）通过 `pft_active = arange(nvm) >= 1` 从所有更新中排除。

**§3 — 火烧分数（`lpj_fire.f90:301–335`）。**
年火烧分数 `aff` 由辅助函数 `_firefrac_func` 根据 `fireindex` 计算（Thonicke et al. 2001，公式 9；系数来自 `constantes_var.f90:721`）。每时间步长分数 `firefrac` 为：

- 精确幂律形式：当 `aff > 0.1` 时为 `1 − (1−aff)^(dt/ONE_YEAR)`
- 线性近似形式：否则为 `aff·dt/ONE_YEAR`

对非自然 PFT 以及长期火烧凋落物（`firelitter`）低于 `LITTER_CRIT = 200.0 g C m⁻²` 的 PFT，`firefrac` 置零。在应用 `disable_fire` 门控（§4 调度）之前，对自然 PFT 设定下限 `0.001·dt/ONE_YEAR`；若 `disable_fire_i ≠ 0` 则将 `firefrac` 强制为零。

**§4 — 火烧对生物量和植株密度的影响（`lpj_fire.f90:337–423`）。**
每个 PFT 的火烧扰动为 `(1 − resist) · firefrac`。对草本植物功能型，根系（`IROOT`）和碳储备（`ICARBRES`）不参与燃烧。消耗的生物量以速率 `co2frac[part]/dt` 贡献至 `co2_fire`；未排放的残留物（仅碳元素）加入 `bm_to_litter`。剩余生物量乘以 `(1 − fire_disturb)`。

当 `ok_dgvm_i ≠ 0` 或 `lpj_gap_const_mort_i == 0` 时（密度门控），乔木个体密度 `ind` 也按相同因子缩减。

**§5 — 燃烧凋落物（`lpj_fire.f90:425–502`）。**
地上代谢性凋落物乘以 `(1 − firefrac)`，其碳直接贡献至 `co2_fire`。结构性凋落物燃烧考虑木质素依赖的残留分数 `FIRE_RESIST_STRUCT · lignin_struc[:,:,IABOVE]`；未燃尽的结构残留物保留在结构性凋落物库中。`dead_leaves` 乘以 `(1 − firefrac)` 缩减。

当 `spinup_analytic_i ≠ 0` 时，通过 `lax.cond(_spinup_update, ...)` 对 `MatrixA` 积分矩阵的地上结构性和代谢性库的对角与次对角元素按 `firefrac`（扣除结构残留）减量更新。

---

## 即时 (JIT) 编译入口

```python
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

`probe_id` 仅为追踪标签；四个整数标志会真正改变计算图结构（Python `if` / `lax.cond`），因此必须声明为静态参数。

| 标志 | 类型 | 门控内容 |
|:--|:--|:--|
| `disable_fire_i` | `int` | `lax.cond`：非零时将所有 `firefrac` 置零（§3 门控） |
| `spinup_analytic_i` | `int` | `lax.cond`：非零时对 `MatrixA` 应用 `_spinup_update`（§5） |
| `ok_dgvm_i` | `int` | Python `|`：非零时启用乔木密度（`ind`）缩减，与 `lpj_gap_const_mort_i` 联合（§4） |
| `lpj_gap_const_mort_i` | `int` | Python `|`：该值为零时乔木密度缩减同样激活（§4） |

模式组合：

| `ok_dgvm` | `disable_fire` | `spinup_analytic` | `lpj_gap_const_mort` | 行为 |
|:-:|:-:|:-:|:-:|:--|
| 1 | 0 | 0 | 0 | DGVM 动态模式 — 真实火烧分数和火烧死亡分支激活 |
| 1 | 1 | 0 | 0 | `disable_fire` 开启 — 火烧分数强制为零（源代码默认值） |
| 1 | 0 | 1 | 0 | `spinup_analytic` 开启 — MatrixA 解析积分 (spin-up) 分支激活 |
| 0 | 0 | 0 | 1 | `ok_dgvm` 关闭 + `lpj_gap_const_mort` 开启 — 无动态树密度门控 |

---

## 输入

所有数组叶节点均为 `jnp.float64`。`_in` 后缀标记 INTENT(inout) 字段（输出端去除后缀后同名端口出现在 Outputs 中）。

| 字段 | 形状 | 意图 | 描述 |
|:--|:--|:--|:--|
| `dt` | 标量 | in | 时间步长长度（天） |
| `litterpart` | `(npts, nvm, nlitt)` | in | 每个植物功能型的代谢性/结构性凋落物分数 |
| `litterhum_daily` | `(npts,)` | in | 日凋落物湿度指数 |
| `t2m_daily` | `(npts,)` | in | 日 2 m 气温（K） |
| `lignin_struc` | `(npts, nvm, nlevs)` | in | 每层结构性凋落物木质素分数 |
| `fireindex_in` | `(npts, nvm)` | inout | 长期火险指数（指数移动平均） |
| `firelitter_in` | `(npts, nvm)` | inout | 长期火烧凋落物（g C m⁻²，指数移动平均） |
| `biomass_in` | `(npts, nvm, nparts, nelements)` | inout | 每植物功能型、组分、元素的生物量 |
| `ind_in` | `(npts, nvm)` | inout | 个体植株密度（ind m⁻²） |
| `litter_in` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | 凋落物碳库 |
| `dead_leaves_in` | `(npts, nvm, nlevs)` | inout | 每层枯叶库 |
| `bm_to_litter_in` | `(npts, nvm, nparts, nelements)` | inout | 生物量向凋落物转移累加器 |
| `MatrixA_in` | `(npts, nvm, nbpools, nbpools)` | inout | 解析积分转移矩阵 |

注意：`veget_cov_max`（`lpj_fire.f90:146`）在函数体内未被使用，已从输入接口中移除。

---

## 输出

`OUTPUT_PORTS = ("co2_fire", "fireindex", "firelitter", "biomass", "ind", "litter", "dead_leaves", "bm_to_litter", "MatrixA")`

| 端口 | 形状 | 意图 | 描述 |
|:--|:--|:--|:--|
| `co2_fire` | `(npts, nvm)` | out | 火烧 CO2 通量（g C m⁻² d⁻¹） |
| `fireindex` | `(npts, nvm)` | inout | 更新后的长期火险指数 |
| `firelitter` | `(npts, nvm)` | inout | 更新后的长期火烧凋落物（g C m⁻²） |
| `biomass` | `(npts, nvm, nparts, nelements)` | inout | 经火烧扰动缩减后的生物量 |
| `ind` | `(npts, nvm)` | inout | 乔木个体密度缩减（受模式门控） |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | 燃烧后的凋落物碳库 |
| `dead_leaves` | `(npts, nvm, nlevs)` | inout | 经火烧缩减后的枯叶库 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | inout | 更新后的生物量向凋落物转移量 |
| `MatrixA` | `(npts, nvm, nbpools, nbpools)` | inout | 积分矩阵更新（受 spinup_analytic 门控） |

---

## 关键闭包常数

所有值均来自固定提交处的 ORCHIDEE 权威源代码。

| 名称 | 值 | 来源 | 含义 |
|:--|:--|:--|:--|
| `NVM` | `13` | `pft_parameters_var.f90:37` | 植物功能型数量（固定形状轴） |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | 安全除法近零哨兵值 |
| `PI` | `3.14159265…` | `constantes_var.f90:216` | 高斯火险指数公式中的 π |
| `ZERO_CELSIUS` | `273.15` | `constantes_var.f90:236` | 0 °C 对应的 K 值；火烧温度门控 |
| `TAU_FIRE` | `30.0` | `constantes_var.f90:703` | fireindex/firelitter 指数移动平均时间常数（天） |
| `LITTER_CRIT` | `200.0` | `constantes_var.f90:705` | 允许火烧的最小火烧凋落物量（g C m⁻²） |
| `FIRE_RESIST_STRUCT` | `0.5` | `constantes_var.f90:709` | 木质素对结构性凋落物燃烧的抵抗分数 |
| `ONE_YEAR` | `365.0` | `time.f90:77` | 每年天数 |
| `FLAM` | `(−9999, 0.15, 0.25, …, 0.35)` | `constantes_mtc.f90:474–476` | 植物功能型特定的易燃性因子 |
| `RESIST` | `(−9999, 0.95, 0.90, …, 0.0)` | `constantes_mtc.f90:478–480` | 植物功能型火烧抵抗力（权威源代码表） |
| `CO2FRAC` | `(0.95, 0.95, 0.0, 0.3, 0.0, 0.0, 0.95, 0.95)` | `constantes_var.f90:713–714` | 各生物量组分排放为 CO2 的分数 |
| `FIREFRAC_COEFF` | `(0.45, 0.8, 0.6, 0.13)` | `constantes_var.f90:721` | Thonicke（2001）公式 9 多项式系数 |

`RESIST` 使用**权威源代码**表；部分 ORCHIDEE 部署版本中出现的非权威旧表 `(0, .95, .90, .12, …)` 在此未被采用。

---

## 形状轴编码

| 轴 | 大小 | 处理方式 |
|:--|:--|:--|
| `npts` | 运行时 | 追踪时从 `.shape[0]` 读取 — 运行时泛型 |
| `nvm` | 13 | 固定在 `Closures.NVM = 13`；PFT 0 为裸土哨兵，活跃植物功能型为 `j ∈ [1, 12]` |
| `nlitt` | 2 | 保持与源代码一致（`IMETABOLIC=0`，`ISTRUCTURAL=1`） |
| `nlevs` | 2 | 保持与源代码一致（`IABOVE=0`，`IBELOW=1`） |
| `nparts` | 8 | 保持与源代码一致；组分索引基于 0 |
| `nelements` | 1 | 保持与源代码一致（`ICARBON=0`） |
| `nbpools` | 7 | 保持与源代码一致（`ISTRUCTURAL_ABOVE=0`，`IMETABOLIC_ABOVE=2`） |

---

## 模式组合

`D2 ∘ D1 ∘ A5 ∘ F1`（来自模块文档字符串）：

- **D2** — 标量模式标志调度（`disable_fire`、`spinup_analytic`、`ok_dgvm`、`lpj_gap_const_mort`），通过静态关键字参数、Python `if` 和 `lax.cond` 实现。
- **D1** — 逐植物功能型/逐格点谓词（`natural`、`is_tree`、掩码分支）。
- **A5** — 逐植物功能型列式算术，在 `nvm` 轴上广播（源 `DO j=2,nvm` 无跨植物功能型依赖）。
- **F1** — 逐组分规约（`co2_fire` 在 `nparts` 轴上求和）。
