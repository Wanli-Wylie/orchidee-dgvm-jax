> [English](../operators/light.md) · **中文**

# light — 冠层光竞争与死亡稀疏化

`light` 在 ORCHIDEE STOMATE 中实现 LPJ 风格的冠层光竞争。
对于每个格点，它计算各植物功能型 (PFT) 的叶面积投影覆盖度（`fpc_nat`），
识别被优势冠层遮蔽的个体，将其生物量路由至凋落物碳库（`bm_to_litter`），
并相应减少个体密度（`ind`）。
该算子位于植被动态序列的第 4 位：
fire → kill → gap → **light** → establish → crown → cover。

**Fortran 源码参考：**
`SUBROUTINE light` @ `src_stomate/lpj_light.f90:198-572`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

---

## 计算内容

该算子由 `ok_dgvm_i` 静态选择两个计算分支。

### DGVM 分支（`ok_dgvm_i=1`，`lpj_light.f90:198–339`）

1. **自然陆地比例** — 每个格点的 `fracnat` 计算为
   `1 − Σ veget_cov_max`，对农业（非自然、非裸地）PFTs 求和。

2. **各自然 PFT 的叶面积投影覆盖度** — 对每个自然 PFT `j≥1`：
   `fpc_nat[:,j] = cn_ind[:,j] * ind[:,j] / fracnat`；
   裸地 PFT-0 固定为 `fpc_nat=1`。
   `fracnat < MIN_STOMATE` 的格点令 `fpc_nat=0`。

3. **密林冠层判断** — `sumfpc = Σ fpc_nat[:,1:]`。
   当 `sumfpc > FPC_CRIT`（0.95）时，格点被判定为"密林"（`dense_mask`）。

4. **乔木存活率** — 对 `sumfpc_wood ≥ FPC_CRIT` 的密林格点，
   每个乔木 PFT 的存活分数为：
   `survive = 1 − min((fpc_nat − wood_excess × Δfpc / sumdelta_fpc_wood) / fpc_nat, 1)`
   其中 `wood_excess = sumfpc_wood − FPC_CRIT`，
   `Δfpc = max(fpc_nat − maxfpc_lastyear, 0)`。
   仅当 PFT 满足 `PFTpresent`、`fpc_nat > MIN_STOMATE`
   且 `sumdelta_fpc_wood > MIN_STOMATE` 时才执行稀疏化。

5. **草本存活率** — 对满足
   `sumfpc_grass ≥ 1 − min(FPC_CRIT, sumfpc_wood)` 的密林格点：
   `survive = 1 − grass_excess × fpc_nat / sumfpc_grass`
   其中 `grass_excess = sumfpc_grass − 1 + min(FPC_CRIT, sumfpc_wood)`。

6. **状态更新** — 对发生稀疏化的 PFT：
   `bm_to_litter += biomass × (1 − survive)`，
   `biomass       ×= survive`，
   `ind           ×= survive`。
   光死亡率：`light_death = (1 − survive) / dt`。

7. **`veget_lastlight` 重算**（`lpj_light.f90:485–520`）— 对每个自然 PFT `j≥1`，
   基于上一年叶质量计算 LAI 消光乘积：
   `extinction = 1 − exp(−lm_lastyearmax[:,j] × sla[j] × ext_coeff[j])`。
   对乔木：`vll = cn_ind × ind × max(extinction, MIN_COVER)`；
   对草本：`vll = cn_ind × ind × extinction`。
   当 `lai[:,j] == VAL_EXP`（"未计算 LAI"哨兵值）时，两种情况均取
   `vll = cn_ind × ind`。
   非自然 PFTs：`veget_lastlight[:,j] = 0`。

### 非 DGVM 分支（`ok_dgvm_i=0`，`lpj_light.f90:340–373`）

对每个自然 PFT `j≥1`：

1. `lai_ind = sla[j] × lm_lastyearmax[:,j] / (ind[:,j] × cn_ind[:,j])`
   （`ind×cn_ind ≤ MIN_STOMATE` 时取零）。
2. `fpc_nat_j = cn_ind[:,j] × ind[:,j] × max(1 − exp(−ext_coeff[j] × lai_ind), MIN_COVER)`。
3. 当 `fpc_nat_j > fpc_max[:,j]` 时：
   `light_death = min(1, 1 − fpc_max[:,j] / fpc_nat_j)`。
4. `bm_to_litter[:,j] += light_death × biomass[:,j]`，
   `biomass[:,j]       −= light_death × biomass[:,j]`，
   `ind[:,j]           −= light_death × ind[:,j]`。
5. PFT 循环结束后全局执行 `light_death /= dt`。

非 DGVM 分支**不**更新 `veget_lastlight`（该更新仅在 `ok_dgvm=.TRUE.` 分支内）。

---

## 即时(JIT)编译入口与模式标志

```python
JITTED_OP = jax.jit(light, static_argnames=("probe_id", "ok_dgvm_i"))
```

| 关键字参数 | 类型 | 默认值 | 控制内容 |
|-----------|------|--------|---------|
| `ok_dgvm_i` | `int`（0 或 1） | `1` | 选择完整 DGVM 个体级冠层稀疏化（`≠0`）或静态植被/农业覆盖度分数调整（`0`）。由于两个分支的逐 PFT 谓词结构不同，此处为 **Python 级分支**——两次追踪产生不同的 JAX 计算图。 |
| `probe_id` | `str` | `""` | 仅追踪用标签；立即被消费（`del probe_id`），无数值影响。 |

两个静态参数均列在 `static_argnames` 中；改变任一参数都会产生新的编译内核。

---

## 模式组合

```
light = D2 ∘ D1 ∘ A5 ∘ R1
```

| 层级 | 作用 |
|------|------|
| D2 | 基于 `ok_dgvm` 的标量模式标志分派；Python 级分支，而非 `lax.cond`。 |
| D1 | 逐 PFT 的 `natural` / `is_tree` 谓词；在 13-PFT NVM 静态轴上进行编译期展开。 |
| A5 | 逐（格点，PFT）的列式密林存活算术；在格点维度向量化。 |
| R1 | 逐格点归约 — `sumfpc`、`sumfpc_wood`、`sumdelta_fpc_wood`、`sumfpc_grass` — 通过 `jnp.where` 门控的 `jnp.sum`。 |

---

## 形状轴编码

| 轴 | 符号 | 大小 | 解析方式 |
|----|------|------|---------|
| 格点 | `npts` | 运行时 | 追踪时从 `ind.shape[0]` 读取 |
| 植物功能型 | `nvm` | **固定 = 13** | `Closures.NVM=13`；逐 PFT 表格静态展开于 `range(NVM)` |
| 生物量分量 | `nparts` | 保留原始值 | 从 `biomass.shape[2]` 读取 |
| 元素 | `nelements` | 保留原始值 | 从 `biomass.shape[3]` 读取 |

---

## 输入端口

| 字段 | 形状 | dtype | 意图 | 描述 |
|------|------|-------|------|------|
| `dt` | `()` | float64 | in | 时间步长（天） |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | 各 PFT 最大植被覆盖度分数 |
| `fpc_max` | `(npts, nvm)` | float64 | in | 各 PFT 最大叶面积投影覆盖度（仅非 DGVM 分支使用） |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT 存在掩码 |
| `cn_ind` | `(npts, nvm)` | float64 | in | 每个体冠层面积（m²） |
| `lai` | `(npts, nvm)` | float64 | in | 叶面积指数（DGVM 分支仅用于哨兵值判断） |
| `maxfpc_lastyear` | `(npts, nvm)` | float64 | in | 上一年最大叶面积投影覆盖度 |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | in | 上一年最大叶质量（gC m⁻²） |
| `ind` | `(npts, nvm)` | float64 | inout | 个体数量（m⁻²）；稀疏化时减小 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 按碳库和元素划分的碳生物量（gC m⁻²） |
| `veget_lastlight` | `(npts, nvm)` | float64 | inout | 最近一次光竞争调用时的植被覆盖度分数；DGVM 分支中重新计算 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | 生物量至凋落物的通量（gC m⁻² d⁻¹ × dt 累积器） |
| `mortality` | `(npts, nvm)` | float64 | inout | 死亡率 — **声明为 INTENT(inout)，但函数体从不写入** |
| `natural` | `(nvm,)` | bool | in（闭包） | 逐 PFT 自然标志（`pft_parameters_var.f90:76`） |
| `is_tree` | `(nvm,)` | bool | in（闭包） | 逐 PFT 乔木/草本标志（`pft_parameters_var.f90:61`） |
| `sla` | `(nvm,)` | float64 | in（闭包） | 比叶面积（`pft_parameters_var.f90:114`） |
| `ext_coeff` | `(nvm,)` | float64 | in（闭包） | 光消光系数（`pft_parameters_var.f90:299`） |

---

## 输出端口

五个 INTENT(inout) 端口在 `Outputs` 数据类中重新发出。

| 端口 | 形状 | 由哪个分支写入 | 说明 |
|------|------|--------------|------|
| `ind` | `(npts, nvm)` | 两个分支 | 稀疏化发生处减小 |
| `biomass` | `(npts, nvm, nparts, nelements)` | 两个分支 | 被稀疏化 PFT 乘以 `survive` |
| `veget_lastlight` | `(npts, nvm)` | 仅 DGVM 分支 | 由 `lm_lastyearmax`、`sla`、`ext_coeff` 重新计算 |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | 两个分支 | 累加稀疏化生物量 |
| `mortality` | `(npts, nvm)` | **从不写入** | 无操作透传；为等价性循环的不变性验证而发出 |

---

## 关键闭包常数

所有值均通过 `constantes_var.f90` 或 `pft_parameters_var.f90` 锁定至
`src_stomate/lpj_light.f90` @ commit `79e97066...`。

| 名称 | 值 | 含义 |
|------|----|------|
| `NVM` | `13` | 植物功能型数量（静态轴，`pft_parameters_var.f90:37`） |
| `IBARE_SECHIBA` | `0` | 裸地 PFT 的 Python 索引（Fortran `ibare_sechiba=1`） |
| `MIN_STOMATE` | `1.0e-8` | 分母和叶面积投影覆盖度的近零保护（`constantes_var.f90:130`） |
| `MIN_COVER` | `0.05` | 消光截断的最小覆盖度下限（`constantes_var.f90:743`） |
| `FPC_CRIT` | `0.95` | 触发稀疏化的密林叶面积投影覆盖度阈值（`constantes_var.f90:813`） |
| `VAL_EXP` | `999999.0` | "LAI 尚未计算"的哨兵值（`constantes_var.f90:123`） |
| `ZERO` | `0.0` | 源码命名零值（`constantes_var.f90:218`） |
| `UN` | `1.0` | 源码命名单位值（`constantes_var.f90:220`） |

---

## 范围说明

- `light_death` 在算子内部计算，但**不是**输出端口；
  仅用于在算子内更新 `bm_to_litter`、`biomass` 和 `ind`。
- `mortality` 原样透传；函数体从不写入。
  发出该端口是为了等价性循环验证无操作不变量
  （`OUTPUT_PORTS` 声明，`orchidee_light.py:50–52`）。
- 非 DGVM 分支**不**更新 `veget_lastlight`；返回入口值不变。
- Float64 累加：叶面积投影覆盖度减少量（`fpc_nat`、`sumfpc_*`）在 PFT 循环中累加；
  跨实现比较时适当容差为 atol=1e-10, rtol=1e-7。
