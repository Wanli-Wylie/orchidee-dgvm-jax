> [English](../operators/stomate_lcchange.md) · **中文**

# stomate_lcchange — 土地覆盖变化碳通量重分配

`stomate_lcchange`（STOMATE `stomate_lcchange.f90`，子程序 `lcchange_main`，
第 76–376 行 @ commit `79e97066`）计算相邻时间步长之间植物功能型覆盖分数变化所引起的碳通量。
当某植物功能型覆盖度减少时，其生物量和凋落物库按比例缩减，被置换的碳被分配至
即时大气通量及十年/百年产品库中。当植物功能型覆盖度增加时，新增建群生物量被加入。
该算子是 STOMATE 中土地利用和土地覆盖变化（LULCC）的核算层。

该算子已存在于算子库中（实现于
`src/orchidee_dgvm/operators/orchidee_stomate_lcchange.py`），
但尚未接入当前模拟链。

---

## 算法

算子主体与 `lcchange_main` 一一对应，分为四个逻辑阶段：

### 1. 初始化（源码第 :175–185 行）

六个 INTENT(out) 标量/数组被置零。`prod10[:,0]` 与 `prod100[:,0]`（产品库输入槽）
在累积前也清零。

### 2. 覆盖度变化向量与供体加权稀释（:194–208）

```
delta_veg = veget_cov_max_new - veget_cov_max_old          # (npts, nvm)
delta_veg_sum = SUM(delta_veg, MASK=delta_veg < 0.)        # (npts, 1)
```

对每个满足 `delta_veg(j) < -min_stomate`（减少，`j >= 2`）的植物功能型 `j`，
构建权重 `w(i,j) = delta_veg(i,j) / delta_veg_sum(i)`。这些权重驱动增加分支中
后续使用的三个供体缩减量：

- `dilu_lit(npts, nlitt, nlevs, nelements)` — 来自缩减植物功能型的加权凋落物。
- `dilu_soil_carbon(npts, ncarb)` — 加权土壤碳。
- `biomass_loss(npts, nparts, nelements)` — 加权生物量。

### 3. 逐植物功能型更新（在 `j = 1..NVM-1` 上静态展开）

Fortran 的 `DO j=2,nvm` 在 `Closures.NVM = 13` 上静态展开（模式 A5）。
槽位 0（Fortran 索引 1，裸土）始终不被触及。

**增加分支**（`delta_veg(j) > min_stomate`）：

- *新建群子分支*（`veget_cov_max_old < min_stomate`）：从 `CN_SAPL[j]`（乔木）
  或 `1.0`（草类）设置 `cn_ind`，设置 `ind = delta_veg / cn_ind`，标记
  `PFTpresent = True`、`senescence = False`、`everywhere = 1.0`、`age = 0`、
  `when_growthinit = LARGE_VALUE`、`npp_longterm = NPP_LONGTERM_INIT`、
  `leaf_frac[:,j,0] = 1.0`，以及
  `lm_lastyearmax = bm_sapl[j,ileaf,icarbon] * ind`。
- 生物量以旧生物量与新建群生物量的覆盖度加权平均更新，并以
  `bm_new / delta_veg` 不超过当前格点生物量密度为上限。
- `co2_to_bm` 增量为新生物量碳分量乘以 `dt_days / (ONE_YEAR * veget_cov_max_new)`。
- 植物功能型 `j` 的凋落物和土壤碳以供体植物功能型的加权平均稀释。
- 植物功能型 `j` 的 `bm_to_litter` 接收来自 `biomass_loss` 六个生物量分量
  （除 `isapabove` 外全部）的贡献。**注意：** 源 Fortran 公式中 `/ new` 除数
  仅作用于供体项，而非 `bm_to_litter * old` 项——JAX 代码忠实保留了这一运算符优先级。
- `age` 重新缩放：`age * veget_cov_max_old / veget_cov_max_new`。

**Else 分支**（`delta_veg(j) <= min_stomate`，即无增加）：

- `above = biomass(j, isapabove, icarbon) + biomass(j, iheartabove, icarbon)`。
- `convflux`、`convfluxpft`、`prod10[:,0]`、`prod100[:,0]` 各自累积
  以植物功能型专属系数 `COEFF_LCCHANGE_1/10/100[j]`（来自 `constantes_mtc.f90`）
  加权的 `above * delta_veg` 项。
- `fDeforestToProduct(j) = -above * delta_veg`。
- `fLulccResidue(j) = -(六个地下生物量分量之和) * delta_veg`。
- *完全消除子分支*（`veget_cov_max_new < min_stomate`）：将植物功能型 `j` 的
  `ind`、`biomass`、`age`、`PFTpresent`、`senescence`、`when_growthinit`、
  `everywhere`、`carbon`、`litter`、`bm_to_litter` 和 `turnover_daily`
  全部重置为零/False/UNDEF。

### 4. 产品库传送带（B5 固定位移）（:333–360）

**十年传送带**（`flux10` / `prod10`）：

```
cflux_prod10 += SUM(flux10[:,1:10], axis=1)            # accumulate ages 2–10
prod10[:,2:11] = clip_to_zero(prod10[:,1:10] - flux10[:,0:9])
flux10[:,1:10] = flux10[:,0:9]                         # right-shift
cflux_prod10 += flux10[:,0]                            # original age-1 slot
flux10[:,0]   = 0.1 * prod10[:,0]                      # drain 10 % from slot 0
prod10[:,1]   = prod10[:,0]
prod10[:,0]   = 0.                                     # cleared
```

**百年传送带**（`flux100` / `prod100`）：结构相同，使用 100 个槽位；排放系数为 `0.01`。

### 5. 时间缩放（:366–371）

`convflux`、`convfluxpft`、`fDeforestToProduct`、`fLulccResidue`、
`cflux_prod10`、`cflux_prod100` 在返回前均乘以 `dt_days / ONE_YEAR`。

---

## 即时编译入口点

```python
JITTED_OP = jax.jit(stomate_lcchange, static_argnames=("probe_id",))
```

该算子**不携带任何离散模式标志**。唯一的 `static_argnames` 键为 `probe_id`——
一个算子主体从不读取的仅用于追踪的令牌，仅在诊断测试框架中用于区分不同追踪。

---

## 输入

| 字段 | 形状 | dtype | INTENT | 说明 |
|---|---|---|---|---|
| `dt_days` | `()` | float64 | in | 时间步长（天） |
| `bm_sapl` | `(nvm, nparts, nelements)` | float64 | in | 各植物功能型/分量的建群生物量 |
| `veget_cov_max_old` | `(npts, nvm)` | float64 | in | 上一时间步长的植被覆盖分数 |
| `veget_cov_max_new` | `(npts, nvm)` | float64 | in | 当前时间步长的植被覆盖分数 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 各分量植被生物量 |
| `ind` | `(npts, nvm)` | float64 | inout | 个体密度 |
| `age` | `(npts, nvm)` | float64 | inout | 平均林龄 |
| `PFTpresent` | `(npts, nvm)` | bool | inout | 植物功能型存在标志 |
| `senescence` | `(npts, nvm)` | bool | inout | 衰老标志 |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | 距生长启动天数 |
| `everywhere` | `(npts, nvm)` | float64 | inout | 种子可用性分数 |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO₂ 转化为生物量通量 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | 生物量转凋落物通量 |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | inout | 日周转通量 |
| `cn_ind` | `(npts, nvm)` | float64 | inout | 单株碳氮比 |
| `flux10` | `(npts, 10)` | float64 | inout | 十年产品库各龄级通量 |
| `flux100` | `(npts, 100)` | float64 | inout | 百年产品库各龄级通量 |
| `prod10` | `(npts, 11)` | float64 | inout | 十年产品库库存（0:10） |
| `prod100` | `(npts, 101)` | float64 | inout | 百年产品库库存（0:100） |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 叶龄级分数 |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | 长期净初级生产力 |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | 上年最大叶质量 |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | float64 | inout | 凋落物库 |
| `carbon` | `(npts, ncarb, nvm)` | float64 | inout | 土壤碳库 |

---

## 输出端口（OUTPUT_PORTS）

共 26 个端口：6 个 INTENT(out) + 20 个 INTENT(inout) 重新发出。

| 端口 | 形状 | dtype | INTENT | 说明 |
|---|---|---|---|---|
| `convflux` | `(npts,)` | float64 | out | 向大气的即时总碳通量 |
| `cflux_prod10` | `(npts,)` | float64 | out | 十年产品库释放的碳 |
| `cflux_prod100` | `(npts,)` | float64 | out | 百年产品库释放的碳 |
| `convfluxpft` | `(npts, nvm)` | float64 | out | 逐植物功能型即时大气通量 |
| `fDeforestToProduct` | `(npts, nvm)` | float64 | out | 进入产品库的地上生物量 |
| `fLulccResidue` | `(npts, nvm)` | float64 | out | 进入残余物的地下生物量 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 更新后的植被生物量 |
| `ind` | `(npts, nvm)` | float64 | inout | 更新后的个体密度 |
| `age` | `(npts, nvm)` | float64 | inout | 更新后的平均林龄 |
| `PFTpresent` | `(npts, nvm)` | bool | inout | 更新后的植物功能型存在标志 |
| `senescence` | `(npts, nvm)` | bool | inout | 更新后的衰老标志 |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | 更新后的生长启动计时器 |
| `everywhere` | `(npts, nvm)` | float64 | inout | 更新后的种子可用性 |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | 更新后的 CO₂ 转化为生物量通量 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | 更新后的生物量转凋落物通量 |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | inout | 更新后的日周转通量 |
| `cn_ind` | `(npts, nvm)` | float64 | inout | 更新后的碳氮比 |
| `flux10` | `(npts, 10)` | float64 | inout | 更新后的十年龄级通量 |
| `flux100` | `(npts, 100)` | float64 | inout | 更新后的百年龄级通量 |
| `prod10` | `(npts, 11)` | float64 | inout | 更新后的十年产品库库存 |
| `prod100` | `(npts, 101)` | float64 | inout | 更新后的百年产品库库存 |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 更新后的叶龄级分数 |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | 更新后的长期净初级生产力 |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | 更新后的上年最大叶质量 |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | float64 | inout | 更新后的凋落物库 |
| `carbon` | `(npts, ncarb, nvm)` | float64 | inout | 更新后的土壤碳库 |

---

## 闭包常量（关键常量）

| 名称 | 数值 | 源文件 | 含义 |
|---|---|---|---|
| `NVM` | 13 | `pft_parameters_var.f90:37` | 植物功能型数（固定部署承诺） |
| `NPARTS` | 8 | `constantes_var.f90:161` | 生物量分量数 |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | 生物量化学元素数 |
| `NLEAFAGES` | 4 | `constantes_var.f90:150` | 叶龄级数 |
| `NLITT` | 2 | `constantes_var.f90:176` | 凋落物库类型数 |
| `NLEVS` | 2 | `constantes_var.f90:171` | 凋落物垂直层数 |
| `NCARB` | 3 | `constantes_var.f90:182` | 土壤碳库类型数 |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | 数值下限 / 分支阈值 |
| `LARGE_VALUE` | `1.0e33` | `constantes_var.f90:131` | 新建群时 `when_growthinit` 哨兵值 |
| `UNDEF` | `-9999.0` | `constantes_var.f90:125` | 完全消除时 `when_growthinit` 哨兵值 |
| `NPP_LONGTERM_INIT` | `10.0` | `constantes_var.f90:762` | 新建群时长期净初级生产力初始值 |
| `ONE_YEAR` | `365.2425` | `time.f90:77` + `calendar.f90:70` | 每年天数（公历默认值） |
| `IS_TREE` | `(F,T,T,T,T,T,T,T,T,F,F,F,F)` | `pft_parameters.f90:341-344` | 各植物功能型乔/草标志 |
| `CN_SAPL` | `(1.0, 0.5×8, 1.0×4)` | `stomate_data.f90:348-363` | 建群苗碳氮比（乔木 0.5，草类 1.0） |
| `COEFF_LCCHANGE_1` | `(-9999, 0.897, 0.897, 0.597×7, …)` | `constantes_mtc.f90:487-488` | 地上损失进入即时通量的比例 |
| `COEFF_LCCHANGE_10` | `(-9999, 0.103, 0.103, 0.299×7, …)` | `constantes_mtc.f90:491-492` | 进入十年产品库的比例 |
| `COEFF_LCCHANGE_100` | `(-9999, 0.0, 0.0, 0.104×7, …)` | `constantes_mtc.f90:495-496` | 进入百年产品库的比例 |

生物量分量索引（Fortran 1-based → Python 0-based）：`ILEAF=0`、
`ISAPABOVE=1`、`ISAPBELOW=2`、`IHEARTABOVE=3`、`IHEARTBELOW=4`、`IROOT=5`、
`IFRUIT=6`、`ICARBRES=7`、`ICARBON=0`。

---

## 形状轴编码

| 轴 | 类型 | 数值 | 说明 |
|---|---|---|---|
| `npts` | 运行时泛型 | 追踪时从 `.shape[0]` 读取 | 无格点间依赖；算子主体在前导轴上广播 |
| `nvm` | 物理语义，固定 | `Closures.NVM = 13` | ORCHIDEE 2.0 标准 13 植物功能型；源码运行时使用 `getin_p('NVM')` |
| `nparts` | 保留原值 | `Closures.NPARTS = 8` | 源码 `PARAMETER` |
| `nelements` | 保留原值 | `Closures.NELEMENTS = 1` | 源码 `PARAMETER` |
| `nleafages` | 保留原值 | `Closures.NLEAFAGES = 4` | 源码 `PARAMETER` |
| `nlitt` | 保留原值 | `Closures.NLITT = 2` | 源码 `PARAMETER` |
| `nlevs` | 保留原值 | `Closures.NLEVS = 2` | 源码 `PARAMETER` |
| `ncarb` | 保留原值 | `Closures.NCARB = 3` | 源码 `PARAMETER` |
| 产品库年龄轴 | 保留原值 | 10/100/11/101 | 源码字面体（`DO l=0,8` / `DO l=0,98`） |

---

## 来源与说明

Fortran 参考源码：`src_stomate/stomate_lcchange.f90`，子程序 `lcchange_main`，
第 76–376 行，commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。
单子程序目标；Fortran 主体不发出任何 `CALL`——不嵌入辅助子程序。

**范围说明：** 该算子尚未接入当前活跃的 STOMATE 模拟链。
尚未与 Fortran 二进制文件进行等价性测试。
