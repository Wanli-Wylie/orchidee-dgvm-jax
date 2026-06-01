> [English](../operators/gap.md) · **中文**

# gap — 计算背景林窗死亡并将生物量转移至凋落物

`gap` 是 ORCHIDEE STOMATE 动态全球植被模型 (DGVM) 植被动态序列中的第三个算子（fire → kill → gap → light → establish → crown → cover），对应 `lpj_gap.f90`。它根据生长效率（默认 DGVM 模式）或固定周转时间计算逐植物功能型 (PFT) 死亡率，相应减少个体密度（`ind`），将损失的生物量转移至 `bm_to_litter`，并输出 `mortality` 诊断量。

在 DGVM 树木分支（`ok_dgvm=1`）下，林窗死亡整合了冷胁迫、春霜损伤和基于净初级生产力 (NPP) 的生长效率致死。在草地分支（`.NOT. ok_dgvm .AND. .NOT. lpj_gap_const_mort`）下，触发简化的草地死亡规则。`lpj_gap_const_mort` 标志将树木分支的死亡公式替换为固定的 `dt / (residence_time * one_year)` 速率。

实现位于 `src/orchidee_dgvm/operators/orchidee_gap.py`。

Fortran 参考源：`SUBROUTINE gap` @ `src_stomate/lpj_gap.f90:117-341`
@ ORCHIDEE anyearth monorepo HEAD `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

---

## 算法

该算子对植物功能型 `j = 1..12`（0-based；Fortran `DO j = 2, nvm`）循环，在追踪时根据静态标志 `IS_TREE[j]` 进行分支。

### 树木分支（`IS_TREE[j] = True`）

**步骤 1 — 基础死亡率**

若 `lpj_gap_const_mort = False`（默认），采用生长效率死亡公式：

1. "lm 正值"掩码选取满足 `PFTpresent` 且 `lm_lastyearmax > MIN_STOMATE` 的格点。
2. 净盈余生物量：`delta_biomass = max(npp_longterm - turnover_sum, 0)`，其中 `turnover_sum` 为叶片、根系、果实、地上边材和地下边材碳库的长期周转之和。
3. 生长效率（活力）：对 lm 正值格点，`vigour = delta_biomass / (lm_lastyearmax * SLA[j])`，否则为 0。
4. 可用性：`availability = AVAILABILITY_FACT[j] / (1 + REF_GREFF * vigour)`。
5. 基础速率：`PFTpresent` 时 `mortality[j] = max(MIN_AVAIL, availability) * dt / ONE_YEAR`，否则保持不变。

若 `lpj_gap_const_mort = True`，速率简化为
`mortality[j] = dt / (RESIDENCE_TIME[j] * ONE_YEAR)`。

**步骤 2 — NPP 致死**（仅当 `ok_dgvm = True`）

任意满足 `npp_longterm[j] <= MIN_STOMATE` 且 `PFTpresent` 的格点标记为全死亡：`mortality[j] = 1.0`。

**步骤 3 — 冷胁迫死亡**（仅当 `ok_dgvm = True` 且 `TMIN_CRIT[j] != UNDEF`）

当 `t2m_min_daily < TMIN_CRIT[j]` 时，附加死亡率：
`mortality[j] = min(1, COLDNESS_MORT * (TMIN_CRIT[j] - t2m_min_daily) + mortality[j])`。

**步骤 4 — 春霜死亡**（仅当 `ok_dgvm = True`、`LEAF_TAB[j] == 1` 且 `PHENO_TYPE[j] == 2`）

对处于活跃春季时段（`0 < Tmin_spring_time[j] < SPRING_DAYS_MAX + 1`）且低于霜冻阈值（`t2m_min_daily < FROST_DAMAGE_LIMIT`）的格点：
`mortality[j] = min(1, 0.01 * (FROST_DAMAGE_LIMIT - t2m_min_daily) * Tmin_spring_time[j] / SPRING_DAYS_MAX + mortality[j])`。

**步骤 5 — 生物量与个体密度更新**

死亡损失生物量 `dmort = mortality[j] * biomass[j, :, :]` 加入 `bm_to_litter[j]` 并从 `biomass[j]` 中扣除，作用于所有存在的格点。当 `ok_dgvm = True` 时，个体密度按比例缩减：`ind[j] *= (1 - mortality[j])`。

### 草地分支（`IS_TREE[j] = False`）

仅当 `ok_dgvm = False` 且 `lpj_gap_const_mort = False` 时激活。任意满足 `npp_longterm[j] <= NPP_LONGTERM_INIT` 且 `PFTpresent` 的草地植物功能型格点触发全死亡（`mortality[j] = 1.0`）；随后按上述方式施加生物量通量。

### 最终归一化

植物功能型循环结束后，累积死亡率除以 `dt`：
`mortality = mortality / dt`。

---

## 即时(JIT)编译入口

```python
JITTED_OP = jax.jit(
    gap,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i"),
)
```

`probe_id` 仅用于追踪（被数值计算体丢弃）。两个模式标志为**静态**参数，因为它们通过 Python `if` 分支改变计算图结构；每个不同的 `(ok_dgvm_i, lpj_gap_const_mort_i)` 组合均产生独立编译的 XLA 程序。

| 静态关键字参数 | 类型 | 默认值 | 效果 |
|:--|:--|:--|:--|
| `ok_dgvm_i` | `int` | `1` | `1` — 启用 NPP 致死、冷胁迫、春霜死亡及 `ind` 衰减（树木分支）；`0` — 禁用所有 DGVM 专属子块并开放草地分支 |
| `lpj_gap_const_mort_i` | `int` | `0` | `0` — 生长效率死亡公式；`1` — 树木植物功能型采用固定 `dt/(residence_time * ONE_YEAR)` |

四种不同编译模式：

| `ok_dgvm_i` | `lpj_gap_const_mort_i` | 行为 |
|:-:|:-:|:--|
| 1 | 0 | DGVM 树木分支 — 生长效率死亡率（默认） |
| 1 | 1 | DGVM 树木分支 — 固定周转时间死亡率 |
| 0 | 0 | 非 DGVM 模式 — 草地分支激活，生长效率死亡 |
| 0 | 1 | 非 DGVM 模式 — 固定死亡率，草地分支抑制 |

---

## 输入端口

| 字段 | 形状 | dtype | 意图 | 描述 |
|:--|:--|:--|:--|:--|
| `dt` | `()` | f64 | in | 时间步长（秒） |
| `npp_longterm` | `(npts, nvm)` | f64 | in | 逐植物功能型长期平均净初级生产力 |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | f64 | in | 逐碳库长期平均生物量周转 |
| `lm_lastyearmax` | `(npts, nvm)` | f64 | in | 上一年最大叶片质量 |
| `PFTpresent` | `(npts, nvm)` | bool | in | 植物功能型在该格点是否存在 |
| `t2m_min_daily` | `(npts,)` | f64 | in | 日最低 2 m 气温（K） |
| `Tmin_spring_time` | `(npts, nvm)` | f64 | in | 春季冷期开始后的天数 |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | 逐碳库生物量碳 |
| `ind` | `(npts, nvm)` | f64 | inout | 个体密度 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | 生物量向凋落物的通量 |

`nparts = 8`、`nelements = 1`、`nvm = 13` 在追踪时固定。`npts` 为运行时泛型（从 `.shape[0]` 读取）。

---

## 输出端口

该算子返回 `Outputs` 数据类；共享状态写入端口同时列于 `OUTPUT_PORTS`：

| 端口 | 形状 | dtype | 意图 | 描述 |
|:--|:--|:--|:--|:--|
| `mortality` | `(npts, nvm)` | f64 | out | 林窗死亡率（day⁻¹） |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | 死亡移除后的生物量 |
| `ind` | `(npts, nvm)` | f64 | inout | 死亡缩减后的个体密度 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | 累积生物量向凋落物通量 |

---

## 关键常数（Closures）

| 名称 | 值 | 来源 | 含义 |
|:--|:--|:--|:--|
| `NVM` | 13 | `pft_parameters_var.f90:37` | 植物功能型数量（nvm 轴，固定） |
| `NPARTS` | 8 | `constantes_var.f90:161` | 生物量碳库数量（nparts 轴，固定） |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | 追踪的化学元素数量（固定） |
| `MIN_STOMATE` | 1.0e-8 | `constantes_var.f90` | 近零保护阈值；低于此值时净初级生产力或叶片质量视为有效零值 |
| `REF_GREFF` | 0.035 | `constantes_var.f90` | 可用性分母中使用的参考生长效率 |
| `MIN_AVAIL` | 0.01 | `constantes_var.f90` | 最小可用性（基础死亡率的下限） |
| `NPP_LONGTERM_INIT` | 10.0 | `constantes_var.f90` | 非 DGVM 模式下草地全死亡的净初级生产力阈值 |
| `COLDNESS_MORT` | 0.04 | `constantes_var.f90` | 冷胁迫对死亡率的贡献速率（每低于 TMIN_CRIT 1 K） |
| `ONE_YEAR` | 365.0 | `constantes_var.f90` | 每年天数，用于换算日速率 |
| `SPRING_DAYS_MAX` | 40.0 | `constantes_var.f90` | 最大春季时段长度（天） |
| `FROST_DAMAGE_LIMIT` | 270.15 K（−3 °C） | `constantes_var.f90` | 触发春霜死亡的温度阈值 |
| `UNDEF` | −9999.0 | `constantes_var.f90` | 植物功能型参数"未定义"的哨兵值 |

生物量碳库索引常数（`ILEAF=0`、`ISAPABOVE=1`、`ISAPBELOW=2`、`IHEARTABOVE=3`、`IHEARTBELOW=4`、`IROOT=5`、`IFRUIT=6`、`ICARBRES=7`、`ICARBON=0`）为 Fortran 1-based 索引的 0-based JAX 转换。

---

## 形状轴编码

| 轴 | 大小 | 处理方式 |
|:--|:--|:--|
| `npts` | 运行时 | 在追踪时从 `.shape[0]` 读取；所有格点操作在该轴上完全向量化 |
| `nvm` | 13（固定） | 通过 `for j in range(1, nvm)` 在追踪时展开，并对 `IS_TREE[j]` 进行静态分发 |
| `nparts` | 8（固定） | 编译期常数；通过命名索引常数切片访问 |
| `nelements` | 1（固定） | 编译期常数；仅访问元素 0（`ICARBON`） |

模式组合：`gap = D2 ∘ A5 ∘ B3`
- **D2**：标量模式标志分发（`ok_dgvm`、`lpj_gap_const_mort`）—— 两个标志，四种编译模式。
- **A5**：逐植物功能型列独立算术，在 NVM 上静态展开。
- **B3**：在 npts 格点轴上的格点独立算术（全数组 WHERE 块）。

---

## 数值说明

gap 输出适当的数值容差为 `atol=1e-10, rtol=1e-8`（略宽于更简单的算子，因为 `mortality` 是多步乘积，`biomass`/`bm_to_litter` 积累了更多浮点运算）。

除零通过 `_safe_div(x)` 保护，当 `|x| == 0` 时替换为 1，防止活力计算在 `lm_lastyearmax` 趋近零时产生 `NaN` 传播。
