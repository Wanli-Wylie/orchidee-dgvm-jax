> [English](../operators/kill.md) · **中文**

# kill — 施加火烧和胁迫驱动的植物功能型 (PFT) 死亡

`kill` 是 ORCHIDEE STOMATE 动态全球植被模型 (DGVM) 植被动态序列中的第二个算子（fire → kill → gap → light → establish → crown → cover）。它作用于 `fire` 留下的输出碳库，移除不满足存活准则的个体：将被杀死植物功能型的生物量清零或减少，将其质量转移至 `bm_to_litter`，重置人口统计记账（`ind`、`age`、`cn_ind`、`RIP_time`、叶片状态），并在静态（非 DGVM）分支下覆盖草地植物功能型的 `npp_longterm`。

Fortran 参考源：`SUBROUTINE kill` @ `src_stomate/lpj_kill.f90:63–262`，
ORCHIDEE anyearth 单体仓库提交 `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

JAX 实现位于 `src/orchidee_dgvm/operators/orchidee_kill.py`。

## 算法

算子遍历所有**自然**植物功能型（索引 `j = 1 … NVM-1`；非自然植物功能型在追踪时通过静态 `continue` 跳过）。对每个自然植物功能型，以下子步骤在全部 `npts` 格点上并行执行：

**§1.1 — 死亡判据（DGVM 分支）** (`lpj_kill.f90:131–137`)。
当 `PFTpresent` 为真，且满足以下任一条件时，格点被标记为 `killed_dgvm`：个体密度 `ind < MIN_STOMATE`，或上年最大叶片质量 `lm_lastyearmax < MIN_STOMATE`。

**§1.2.1 — 死亡判据（静态 / STOMATE 非 DGVM 分支）** (`lpj_kill.f90:144–147`)。
当 `PFTpresent` 为真，且满足以下任一条件时，格点被标记为 `killed_static`：储备碳库 `biomass[ICARBRES, ICARBON] ≤ 0`、根系碳 `biomass[IROOT, ICARBON] < −MIN_STOMATE`、叶片碳 `biomass[ILEAF, ICARBON] < −MIN_STOMATE`；此外还要求 `ind > 0`。

**D2 模式分发。** `was_killed = where(ok_dgvm, killed_dgvm, killed_static)`。
`ok_dgvm` 是选择哪个判据生效的唯一开关。

**§1.2.2 — 草地净初级生产力长期值覆盖** (`lpj_kill.f90:154–160`)。
仅作用于非乔木植物功能型。当 `was_killed & ~lpj_gap_const_mort & ~ok_dgvm` 时，该格点的 `npp_longterm` 被字面量常数 `NPP_KILL_GRASS = 500.0` 覆盖。

**§1.3 — 生物量记账** (`lpj_kill.f90:167–195`)。
对每个被杀死的格点，整块生物量切片 `biomass[:, j, :, :]` 加入 `bm_to_litter[:, j, :, :]`，随后 `biomass[:, j, :, :]` 清零。

**§1.4 — 仅 DGVM 的状态更新** (`lpj_kill.f90:199–210`)。
由 `was_killed & ok_dgvm` 门控：清除 `PFTpresent`，将 `veget_cov_max` 置零，将 `RIP_time` 置零。

**§1.5 — 植被特征重置** (`lpj_kill.f90:214–232`)。
适用于所有被杀死格点（两个分支均适用）：将 `ind`、`cn_ind`、`age`、`everywhere` 置零；将 `senescence` 设为 `False`；将 `when_growthinit` 设为 `LARGE_VALUE = 1.0e33`。

**§1.6 — 叶龄重置** (`lpj_kill.f90:235–244`)。
对所有被杀死格点：将 `leaf_age[:, j, :]` 和 `leaf_frac[:, j, :]` 的全部 `nleafages` 类清零。

**§1.7 — 诊断输出** — 在 Fortran 源码中存在，但已省略；无数值输出。

## 即时 (JIT) 编译入口

```python
JITTED_OP = jax.jit(kill, static_argnames=("probe_id",))
```

`probe_id` 是仅用于追踪的字符串（静态参数），不参与数值计算。

两个模式标志是**被追踪的**（非静态）：以 `int` 关键字参数传入，并在函数体内通过
`jnp.asarray(flag_i) != 0` 强制转换为 0 维布尔数组。不同的
`(ok_dgvm_i, lpj_gap_const_mort_i)` 组合会生成不同的 XLA 计算图，但共享同一个编译入口。

| 标志 | 类型 | 默认值 | 门控内容 |
|:--|:--|:--:|:--|
| `ok_dgvm_i` | `int` | `1` | 选择 DGVM 死亡判据（`killed_dgvm`）或静态死亡判据（`killed_static`）；同时门控 §1.4 的 DGVM 专属状态更新 |
| `lpj_gap_const_mort_i` | `int` | `0` | 为 `1` 时，抑制 §1.2.2 中的草地净初级生产力长期值覆盖（固定周转时间死亡(率)变体） |

四种模式组合覆盖两个分支轴：

| `ok_dgvm_i` | `lpj_gap_const_mort_i` | 行为 |
|:-:|:-:|:--|
| 1 | 0 | DGVM 死亡模式 — 生长效率死亡(率)，无固定死亡(率) |
| 1 | 1 | DGVM 死亡模式 — 固定周转时间死亡(率) |
| 0 | 0 | 静态死亡模式 + 草地净初级生产力长期值覆盖 |
| 0 | 1 | 静态死亡模式 — `lpj_gap_const_mort` 抑制净初级生产力覆盖 |

## 输入端口

一个纯 INTENT(in) 字段与 14 个 INTENT(inout) 字段。除特别说明外，所有数组均为 float64。

| 字段 | 形状 | 数据类型 | 意图 | 描述 |
|:--|:--|:--|:--|:--|
| `lm_lastyearmax` | `(npts, nvm)` | f64 | in | 上年每个体最大叶片质量（g C m⁻²）；仅用于 DGVM 死亡判据 |
| `senescence` | `(npts, nvm)` | bool | inout | 每个植物功能型的衰老标志 |
| `PFTpresent` | `(npts, nvm)` | bool | inout | 植物功能型存在标志；在 `ok_dgvm` 下对被杀死植物功能型清除 |
| `cn_ind` | `(npts, nvm)` | f64 | inout | 每个体冠层面积（m² ind⁻¹）；死亡时置零 |
| `ind` | `(npts, nvm)` | f64 | inout | 个体密度（ind m⁻²）；死亡时置零 |
| `RIP_time` | `(npts, nvm)` | f64 | inout | 自上次扰动以来的时间（yr）；在 `ok_dgvm` 下死亡时置零 |
| `age` | `(npts, nvm)` | f64 | inout | 平均林分年龄（yr）；死亡时置零 |
| `when_growthinit` | `(npts, nvm)` | f64 | inout | 自上次生长初始以来的时间（yr）；死亡时设为 `LARGE_VALUE` |
| `everywhere` | `(npts, nvm)` | f64 | inout | 分数种子可用性（0–1）；死亡时置零 |
| `veget_cov_max` | `(npts, nvm)` | f64 | inout | 最大植被覆盖度；在 `ok_dgvm` 下死亡时置零 |
| `npp_longterm` | `(npts, nvm)` | f64 | inout | 长期平均净初级生产力（g C m⁻² yr⁻¹）；在静态分支中对被杀死草地覆盖为 `NPP_KILL_GRASS` |
| `leaf_age` | `(npts, nvm, nleafages)` | f64 | inout | 每个叶龄级的叶龄（d）；死亡时置零 |
| `leaf_frac` | `(npts, nvm, nleafages)` | f64 | inout | 每个叶龄级的叶片比例；死亡时置零 |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | 各分室和元素的生物量（g C m⁻²）；死亡时置零并转移至 `bm_to_litter` |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | 流向凋落物的生物量通量（g C m⁻² d⁻¹）；被杀死生物量加入该字段 |

## 输出端口

14 个 INTENT(inout) 端口以与 `OUTPUT_PORTS` 相同的顺序作为 `Outputs` pytree 重新输出。单一 INTENT(in) 字段（`lm_lastyearmax`）不重新输出。

| 端口 | 秩 | 写入位置 |
|:--|:--:|:--|
| `senescence` | 2 | §1.5 — 对被杀死格点清除为 `False` |
| `PFTpresent` | 2 | §1.4 — 在 `ok_dgvm` 下对被杀死格点清除 |
| `cn_ind` | 2 | §1.5 — 对被杀死格点置零 |
| `ind` | 2 | §1.5 — 对被杀死格点置零 |
| `RIP_time` | 2 | §1.4 — 在 `ok_dgvm` 下对被杀死格点置零 |
| `age` | 2 | §1.5 — 对被杀死格点置零 |
| `when_growthinit` | 2 | §1.5 — 对被杀死格点设为 `LARGE_VALUE` |
| `everywhere` | 2 | §1.5 — 对被杀死格点置零 |
| `veget_cov_max` | 2 | §1.4 — 在 `ok_dgvm` 下对被杀死格点置零 |
| `npp_longterm` | 2 | §1.2.2 — 仅在静态分支中，对被杀死草地覆盖为 `NPP_KILL_GRASS` |
| `leaf_age` | 3 | §1.6 — 对被杀死格点置零 |
| `leaf_frac` | 3 | §1.6 — 对被杀死格点置零 |
| `biomass` | 4 | §1.3 — 对被杀死格点置零 |
| `bm_to_litter` | 4 | §1.3 — 对被杀死格点加入死亡前生物量 |

## 关键常数（`Closures`）

| 名称 | 值 | 来源 | 含义 |
|:--|:--|:--|:--|
| `NVM` | `13` | `pft_parameters_var.f90:37` | 植物功能型总数（含索引 0 的裸土） |
| `NLEAFAGES` | `4` | `constantes_var.f90:150` | 叶龄级数 |
| `NPARTS` | `8` | `constantes_var.f90:161` | 生物量分室数 |
| `NELEMENTS` | `1` | `constantes_var.f90:185` | 追踪的化学元素数 |
| `ILEAF` | `0` | `constantes_var.f90:153` | 叶片分室在生物量中的索引（Fortran=1） |
| `ISAPABOVE` | `1` | `constantes_var.f90:154` | 地上边材索引 |
| `ISAPBELOW` | `2` | `constantes_var.f90:155` | 地下边材索引 |
| `IHEARTABOVE` | `3` | `constantes_var.f90:156` | 地上心材索引 |
| `IHEARTBELOW` | `4` | `constantes_var.f90:157` | 地下心材索引 |
| `IROOT` | `5` | `constantes_var.f90:158` | 根系分室索引 |
| `IFRUIT` | `6` | `constantes_var.f90:159` | 果实/繁殖分室索引 |
| `ICARBRES` | `7` | `constantes_var.f90:160` | 碳储备分室索引 |
| `ICARBON` | `0` | `constantes_var.f90:186` | 碳的元素索引（Fortran=1） |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | 死亡判据中的近零阈值 |
| `ZERO` | `0.0` | `constantes_var.f90:218` | 生物量重置用的字面零值 |
| `LARGE_VALUE` | `1.0e33` | `constantes_var.f90:131` | `when_growthinit` 的哨兵重置值 |
| `NPP_KILL_GRASS` | `500.0` | `lpj_kill.f90:157` | 静态分支中被杀死草地植物功能型的净初级生产力长期值覆盖量 |

## 形状轴编码

| 轴 | 范围 | 绑定方式 | 来源 |
|:--|:--|:--|:--|
| `npts` | 运行时 | 追踪时从 `.shape[0]` 读取 | — |
| `nvm` | `13` | 固定（`Closures.NVM`） | `pft_parameters_var.f90:37` |
| `nleafages` | `4` | 固定（`Closures.NLEAFAGES`） | `constantes_var.f90:150` |
| `nparts` | `8` | 固定（`Closures.NPARTS`） | `constantes_var.f90:161` |
| `nelements` | `1` | 固定（`Closures.NELEMENTS`） | `constantes_var.f90:185` |

`nvm` 轴在追踪时静态展开：Python `for j in range(1, C.NVM)` 循环在追踪时展开，生成由 `where` 保护的扁平数组操作序列（组合分类中的 A5 模式）。

## 组合模式

```
kill = D2 ∘ D1 ∘ A5
```

- **A5** — 植物功能型轴 `DO j = 2, nvm` 在追踪时静态展开。
- **D1** — 逐格点死亡判据和逐植物功能型表判据（`NATURAL`、`IS_TREE`）作为布尔掩码。
- **D2** — 标量模式标志分发（`ok_dgvm`、`lpj_gap_const_mort`），编码为被追踪的 `mode_param` 关键字 + `jnp.where` 分发。

## 范围与注意事项

`lai` 和 `whichroutine` 出现在 Fortran 正式参数列表中，但在函数体内未被使用，不属于逻辑 I/O 接口。

算子仅处理**自然植物功能型**（`Closures.NATURAL[j] == True`）；在默认 13 个植物功能型的部署中，管理型/农作物植物功能型（索引 11–12）在追踪时被无条件跳过。

生物量守恒残差（`|sum(biomass + bm_to_litter)_post − _pre| / |..._pre|`）是算子运行后对每个格点进行物理合理性校验的有效指标。
