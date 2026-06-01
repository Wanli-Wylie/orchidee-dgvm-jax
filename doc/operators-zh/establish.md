> [English](../operators/establish.md) · **中文**

# establish — 植物功能型定殖与幼苗建群

`establish` 在 ORCHIDEE STOMATE 框架内实现基于 LPJ 方式的植物功能型 (PFT) 定殖。对每个格点，它根据气候约束和可用冠层空间判断哪些 PFT 具备定殖条件，通过向 `ind` 添加个体数并在 `biomass` 碳库中分配幼苗生物量的方式完成新幼苗的建群，并可选地处理食草动物驱动的植被变化。该算子在植被动态序列中位于第 5 位：fire → kill → gap → light → **establish** → crown → cover。

定殖资格受生物气候约束与残余冠层空隙率共同控制。当某个 PFT 满足条件时，固定的幼苗密度被加入 `ind`，幼苗生物量分配至 `biomass` 的各碳库。当 `treat_expansion` 激活时，还会处理已存在 PFT 的覆盖扩张。`ok_herbivores` 分支在基础动态之上额外施加食草动物驱动的移除。

实现代码位于 `src/orchidee_dgvm/operators/orchidee_establish.py`。

Fortran 源代码参考：`SUBROUTINE establish` @ `src_stomate/lpj_establish.f90:100-801`，
ORCHIDEE monorepo 提交 `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

---

## 算法概述

该算子是对 `lpj_establish.f90:100-801` 的忠实翻译，按顺序执行四个阶段。

**§1 — 初始化**（`:414-444`）。  
计算 `tau_eatup = ONE_YEAR / 2`（食草动物消耗时间尺度）以及每格点的总乔木覆盖度 `veget_cov_max_tree`。

**§2 — DGVM 分支：FPC 与 everywhere**（`:448-665`，当 `ok_dgvm=True` 时激活）。  
从冠幅面积（`cn_ind`）、个体密度（`ind`）、叶质量（`lm_lastyearmax`）、比叶面积（`SLA`）
及消光系数（`EXT_COEFF`）计算各 PFT 的叶面积覆盖率（`fpc_nat`），范围限于格点内的自然植被部分。
导出 `sumfpc` 和 `sumfpc_wood`（总 FPC 及仅乔木的 FPC）。基于气候门控
（`precip_annual ≥ PRECIP_CRIT` 且 `gdd0 ≥ GDD_CRIT_ESTAB`）和剩余冠层间隙率
（通过 `ESTABLISH_SCAL_FACT`）计算乔木和草地的最大定殖速率。
当 `treat_expansion=True` 时，使用由 `migrate[j]`、`dt` 及 `neighbours` 的 4 个方向条目
（8 邻域表中的索引 0、2、4、6，对应固定方向模板）驱动的前锋传播公式更新 `everywhere[i, j]`。
`need_adjacent` 标志选择仅边界扩张或边界加内部面积扩张两种模式。
随后基于定殖速率、`everywhere` 和 `avail_tree`（乔木）或 `npp_longterm` 加权草地竞争项设置
各 PFT 的个体数增量 `d_ind`。

**§3 — 静态分支**（`:671-733`，当 `ok_dgvm=False` 时激活）。  
从 `cn_ind × ind × (1 − exp(−k × LAI_ind))` 计算自然乔木和草地的 FPC，其中
`LAI_ind = sla[j] × lm_lastyearmax / (ind × cn_ind)`。乔木的 `d_ind` 设为
`ESTAB_MAX_TREE × gap_factor × dt / ONE_YEAR`（限制在 `ind ≤ 2` 时有效），
草地设为 `(1 − fpc_nat) × dt / ONE_YEAR`。在两种情形下，若 `ind == 0` 且 PFT 具有覆盖度，
则 `d_ind` 被设为 `IND_0_ESTAB`（从零启动幼苗定殖）。

**§4 — 生物量与年龄核算**（`:737-987`，始终对自然 PFT 执行）。  
对每个自然 PFT `j` 及每个生物量分室 `k ∈ {0..7}`：

- 若 `ok_herbivores`，`d_ind` 首先被 `exp(−tau_eatup / herbivores[:, j])` 衰减。
- 两个分支处理幼苗插入：**首次定殖**（`total_bm_c ≤ MIN_STOMATE`）直接添加
  `d_ind × bm_sapl[j, k] / veget_cov_max`；**既有种群定殖**（`total_bm_c > MIN_STOMATE`）
  按现有生物量剖面比例分配幼苗生物量。在两个分支中，当局部乔木比例较大
  （`veget_cov_max_tree > 0.1` 且该 PFT 份额低于乔木平均值）时施加**竞争拥挤修正**：
  超出 `npp_longterm / ONE_YEAR` 的过量生物量被转入 `bm_to_litter` 和 `co2_to_bm`。
- 乔木 PFT 的 `woodmass_ind` 通过现有木质量与幼苗木质量的面积加权平均更新。
- `leaf_age[:, j, 0]` 被入库的幼叶质量稀释。
- `leaf_frac` 在年龄级间重新归一化。一个数值稳定性门控
  （`biomass[ileaf] > 2 × MIN_STOMATE`，较 Fortran 原始门控 `> MIN_STOMATE` 加宽）
  防止首次定殖后叶库被限制在极小值时出现无意义的分母，该修改对 Fortran 参考实现和计算链
  对称施加，以保持原子与链的等价性。
- `age[:, j]` 被稀释：`age × ind / (ind + d_ind)`。
- `ind[:, j]` 增加 `d_ind`。

---

## 即时 (JIT) 编译入口

```python
JITTED_OP = jax.jit(
    establish,
    static_argnames=("probe_id", "ok_dgvm_i", "treat_expansion_i", "ok_herbivores_i"),
)
```

函数签名为：

```python
def establish(
    inputs: Inputs,
    *,
    probe_id: str = "",
    ok_dgvm_i: int = 0,
    treat_expansion_i: int = 0,
    ok_herbivores_i: int = 0,
) -> Outputs:
```

`probe_id` 是仅用于追踪的标记（以 `del probe_id` 消耗，不进入数值计算体）。
三个整型标志在函数体内被转换为 `bool`；由于每个标志都会真实改变计算图结构，
因此全部四个参数均被声明为 `static_argnames`。

### 模式标志

| 标志 | 类型 | 默认值 | 控制范围 |
|:--|:--|:--|:--|
| `ok_dgvm_i` | `int`（→ `bool`） | `0` | §2 与 §3 分支切换：DGVM 风格的 FPC+everywhere 计算，或静态 LPJ 风格 FPC |
| `treat_expansion_i` | `int`（→ `bool`） | `0` | 仅在 §2 内：基于方位方向前锋传播更新 `everywhere` |
| `ok_herbivores_i` | `int`（→ `bool`） | `0` | §4：在生物量插入前对 `d_ind` 施加 `exp(−tau_eatup / herbivores)` 衰减 |

---

## 输入

除非特别说明，所有字段均为 `jax.Array`（float64）。INTENT `in` 字段只读不修改；
INTENT `inout` 字段被修改并在 `Outputs` 中重新输出。

| 字段 | 形状 | dtype | intent | 含义 |
|:--|:--|:--|:--|:--|
| `dt` | `()` 标量 | float64 | in | 时间步长，天 |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT 存在掩码 |
| `regenerate` | `(npts, nvm)` | float64 | in | 更新分数；仅当 `> REGENERATE_CRIT` 时 PFT 方可定殖 |
| `neighbours` | `(npts, NbNeighb)` | int32 | in | 8 邻域的 1-based 索引（NbNeighb=8 固定）；方向 0、2、4、6 用于南/北/东/西前锋传播 |
| `resolution` | `(npts, 2)` | float64 | in | 格点边长（m），`[dx, dy]` |
| `need_adjacent` | `(npts, nvm)` | bool | in | 若为 True，`everywhere` 仅扩张边界；若为 False，额外加入内部面积贡献 |
| `herbivores` | `(npts, nvm)` | float64 | in | 食草动物压力（单位：天）；用于 `tau_eatup / herbivores` 指数 |
| `precip_annual` | `(npts,)` | float64 | in | 年降水量（mm yr⁻¹）；气候门控：`≥ PRECIP_CRIT` |
| `gdd0` | `(npts,)` | float64 | in | 0 °C 以上积温 (GDD₀)；气候门控：`≥ GDD_CRIT_ESTAB` |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | in | 上一年最大叶质量（gC m⁻²） |
| `cn_ind` | `(npts, nvm)` | float64 | in | 单个体冠幅面积（m²） |
| `lai` | `(npts, nvm)` | float64 | in | 当前叶面积指数；`VAL_EXP=999999` 表示"常绿哨值"，跳过 Beer 定律 FPC 项 |
| `avail_tree` | `(npts,)` | float64 | in | 可供乔木定殖的空间比例 |
| `npp_longterm` | `(npts, nvm)` | float64 | in | 长期平均净初级生产力（gC m⁻² d⁻¹）；用于草地竞争权重与拥挤上限 |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | 各 PFT 最大植被覆盖度 |
| `mortality` | `(npts, nvm)` | float64 | in | 各 PFT 死亡率（yr⁻¹）；用于拥挤修正的凋落物通量 |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | inout | 各叶龄级的叶龄（天） |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 各叶龄级所占叶质量比例 |
| `ind` | `(npts, nvm)` | float64 | inout | 个体密度（个体数 m⁻²） |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 各碳库及元素的生物量（gC m⁻²） |
| `age` | `(npts, nvm)` | float64 | inout | 平均林分年龄（年） |
| `everywhere` | `(npts, nvm)` | float64 | inout | 可达性分数 [0, 1]——格点内可通过扩散到达的比例 |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | 转化为生物量的 CO₂ 通量（gC m⁻² d⁻¹） |
| `woodmass_ind` | `(npts, nvm)` | float64 | inout | 单个体总木质量（gC） |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | 流向凋落物的生物量通量（gC m⁻² d⁻¹） |

---

## 输出端口

`OUTPUT_PORTS = ("ind", "everywhere", "co2_to_bm", "woodmass_ind", "age", "leaf_age", "leaf_frac", "biomass", "bm_to_litter")`

这 9 个 INTENT(inout) 字段由 `Outputs` 数据类重新输出。

| 端口 | 形状 | 含义 |
|:--|:--|:--|
| `ind` | `(npts, nvm)` | 更新后的个体密度 |
| `everywhere` | `(npts, nvm)` | 更新后的可达性分数 |
| `co2_to_bm` | `(npts, nvm)` | 更新后的 CO₂ 转生物量通量 |
| `woodmass_ind` | `(npts, nvm)` | 更新后的单个体木质量 |
| `age` | `(npts, nvm)` | 稀释后的平均林分年龄 |
| `leaf_age` | `(npts, nvm, nleafages)` | 稀释后的各叶龄级叶龄 |
| `leaf_frac` | `(npts, nvm, nleafages)` | 重新归一化的叶龄级比例 |
| `biomass` | `(npts, nvm, nparts, nelements)` | 更新后的生物量碳库 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | 更新后的凋落物通量 |

---

## 关键闭合常数

所有值均来源于 `orchidee_dgvm.pft.establish` 和 `orchidee_dgvm.pft.pft_tables`，
后者引用上述 monorepo 提交的 `constantes_var.f90` 和 `stomate_data.f90`。

### 数值/物理常数

| 名称 | 值 | 含义 |
|:--|:--|:--|
| `MIN_STOMATE` | `1e-8` | 近零量的下限保护值 |
| `VAL_EXP` | `999999.0` | 哨值：LAI 字段表示"常绿，跳过 Beer 定律项" |
| `MIN_COVER` | `0.05` | Beer 定律中 `max(…, MIN_COVER)` 的最小 FPC |
| `ONE_YEAR` | `365.0` | 每年天数（用于将基于 `dt` 的速率转换为年⁻¹） |

### 定殖常数

| 名称 | 值 | 含义 |
|:--|:--|:--|
| `ESTAB_MAX_TREE` | `0.12` | 乔木最大定殖速率（yr⁻¹） |
| `ESTAB_MAX_GRASS` | `0.12` | 草地最大定殖速率（yr⁻¹） |
| `ESTABLISH_SCAL_FACT` | `5.0` | 定殖公式 `(1−exp(−5×gap)) × gap` 中的缩放指数 |
| `MAX_TREE_COVERAGE` | `0.98` | 草地定殖速率的总 FPC 上限 |
| `IND_0_ESTAB` | `0.2` | `ind == 0` 时的启动个体密度 |
| `PRECIP_CRIT` | `100.0` | 气候门控的最小年降水量（mm yr⁻¹） |
| `GDD_CRIT_ESTAB` | `150.0` | 气候门控的最小 GDD₀ |
| `REGENERATE_CRIT` | `1/e ≈ 0.368` | PFT 接受新个体的最低更新分数 |
| `MIGRATE_TREE` | `10000.0` | 乔木扩散速度（m yr⁻¹）；用于前锋传播 |
| `MIGRATE_GRASS` | `10000.0` | 草地扩散速度（m yr⁻¹） |

### 管道模型常数（幼苗表推导）

| 名称 | 值 | 含义 |
|:--|:--|:--|
| `PIPE_TUNE1` | `100.0` | 管道模型叶面积-茎面积常数 |
| `PIPE_TUNE2` | `40.0` | 管道模型高度常数 |
| `PIPE_TUNE3` | `0.5` | 高度-直径指数 |
| `PIPE_TUNE4` | `0.3` | 最大直径缩放系数 |
| `PIPE_DENSITY` | `2.0e5` | 木材密度（g m⁻³） |
| `PIPE_K1` | `8.0e3` | 叶面积到边材面积的转换常数 |

---

## 形状轴编码

| 轴 | 大小 | 解析方式 |
|:--|:--|:--|
| `npts` | 运行时泛型 | 追踪时从 `inputs.PFTpresent.shape[0]` 读取 |
| `nvm` | 13（固定） | `Closures.NVM = pft_tables.NVM` |
| `NbNeighb` | 8（固定） | 若 ≠ 8 则源码中止；方向索引 `{0,2,4,6}` 固定对应 N/S/E/W |
| `nleafages` | 4（固定） | `Closures.NLEAFAGES = pft_tables.NLEAFAGES` |
| `nparts` | 8（固定） | `Closures.NPARTS = pft_tables.NPARTS` |
| `nelements` | 1（固定） | `Closures.NELEMENTS = pft_tables.NELEMENTS`；仅碳元素切片 |

该算子在内部对碳元素切片 `biomass[:,:,:,ICARBON]`（其中 `ICARBON=0`）进行操作，
返回前重新堆叠回完整的 `(npts, nvm, nparts, nelements)` 端口。

---

## 适用范围说明

当前文档仅描述 JAX 核心算子。`Inputs` 数据类定义了精确的端口面；
出现在 Fortran 参数列表中但不在 `Inputs` 内的字段（如 `senescence`、`cn_ind` 的更新、
`PFTpresent` 的修改）不由本算子写出。
