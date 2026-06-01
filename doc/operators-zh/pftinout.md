> [English](../operators/pftinout.md) · **中文**

# pftinout — PFT 建群与移除及生物量初始化

`pftinout` 在每个时间步长 `dt` 内管理各格点植物功能型 (PFT) 的进入与退出。它是 DGVM 植被动态序列中的 STOMATE 算子。实现代码位于
`src/orchidee_dgvm/operators/orchidee_pftinout.py`，该文件重新实现了
ORCHIDEE 源码档案提交版本 `79e97066f747f84894ecdbcbda0d54f9f7db5d18` 中
`src_stomate/lpj_pftinout.f90:128-485` 的 `SUBROUTINE pftinout`。

**链状态。** pftinout 已存在于代码库中，但目前尚未接入活跃链。

## 算子计算内容

内核按顺序执行五个逻辑独立的步骤：

1. **可用量计算（第2节，`:203-235`）。** 计算 `fracnat`——格点中未被农业 PFT 覆盖的比例——然后对所有自然乔木 PFT 的木质叶面积覆盖度（FPC）求和，得到
   `sumfrac_wood`。由此：
   ```
   avail_grass = max(1 − sumfrac_wood, MIN_AVAIL)
   avail_tree  = max(FPC_CRIT − sumfrac_wood, MIN_AVAIL)
   ```
   FPC 项采用比尔-朗伯消光公式：`cn_ind * ind / fracnat *
   (1 − exp(−lm_lastyearmax * sla * ext_coeff))`。

2. **RIP_time 递增（第3节，`:237-239`）。** 对每个格点每个 PFT 的"上次消除以来时间"计数器增加 `dt / ONE_YEAR`。

3. **农业 PFT 初始化（第4节，`:241-281`）。** 对于 `veget_cov_max` 为正但尚未存在（`~PFTpresent`）的非自然、非乔木 PFT，内核执行完整的幼苗生物量初始化：以
   `ind / veget_cov_max` 为比例从 `bm_sapl` 设置 `biomass`，将 `PFTpresent` 标记为 `True`，设置 `everywhere = 1`，清除 `senescence` 和 `age`，并将注入碳量添加至 `co2_to_bm`。

4. **消除（第5节，`:283-302`）。** 对于已存在但长期气候适应性得分低于
   `ADAPTED_CRIT = 1 − 1/e` 的自然 PFT，将 `ind` 设为 0。（`PFTpresent` 不在此处清除；由残余 `ind` 传播。）

5. **引入（第6节，`:304-471`）。** 对于尚未存在的自然 PFT，引入需满足以下所有条件：`adapted > ADAPTED_CRIT`，`regenerate > REGENERATE_CRIT = 1/e`，`RIP_time >= RIP_TIME_MIN = 1.25 yr`，以及——当 `need_adjacent` 已设置时——至少有一个基数方向邻居其 `everywhere >= 1 − MIN_STOMATE`。邻居检验使用 C4 模板，遍历 Fortran 基数槽 1、3、5、7（0-based：0、2、4、6）。

   引入时，内核：
   - 将 `PFTpresent` 设为 `True`，清除 `senescence`。
   - 依据 `IS_TREE` 选择乔木或草地可用量，通过 `IND_0 * (dt / ONE_YEAR) * avail` 播种 `ind`。
   - 以 `ind / veget_cov_max` 为比例从 `bm_sapl` 初始化 `biomass`（仅碳元素）；将碳耗纳入 `co2_to_bm`。
   - 设置 `when_growthinit = LARGE_VALUE`，`age = 0`，`leaf_frac[:, :, 0] = 1`。
   - 播种 `npp_longterm = NPP_LONGTERM_INIT = 10 gC m⁻² yr⁻¹`。
   - 设置 `lm_lastyearmax = bm_sapl_leaf * ind`。
   - 通过对 `treat_expansion_i` 的 `lax.cond` 分发设置 `everywhere`：
     - `treat_expansion_i != 0` → `everywhere = EVERYWHERE_INIT = 0.05`
     - `treat_expansion_i == 0` → `everywhere = 1.0`

6. **邻接标志（第7节，`:473-481`）。** 对当前已存在的 PFT 清除 `need_adjacent`。

## 模式组合

```
pftinout = D2 ∘ D1 ∘ C4 ∘ A5
```

- **D2** — 通过对被追踪整数的 `lax.cond` 进行标量 `treat_expansion` 模式标志分发；单一编译体覆盖两个分支。
- **D1** — 通过 `jnp.where` 实现的逐格点/逐 PFT 数据谓词（`natural[j]`、`is_tree[j]`、`PFTpresent`、`need_adjacent`）。
- **C4** — 通过 `jnp.take` 进行聚集后掩码操作的邻居表模板（对 `everywhere` 的 `neighbours[i, k]` 索引读取）。
- **A5** — 在 `(npts, nvm)` 轴上广播的逐 PFT 列式算术运算。

## 即时(JIT)编译入口点

```python
JITTED_OP = jax.jit(pftinout, static_argnames=("firstcall_i", "probe_id"))
```

可调用签名为：

```python
def pftinout(
    inputs: Inputs,
    *,
    treat_expansion_i: int = 0,   # TRACED — lax.cond dispatch, default 0
    firstcall_i: int = 0,         # STATIC — trace token, no numerical effect
    probe_id: str = "",           # STATIC — trace token, no numerical effect
) -> Outputs:
```

| 标志 | 是否静态 | 默认值 | 效果 |
|------|---------|--------|------|
| `treat_expansion_i` | 否（被追踪） | `0` | `0` → 引入时 `everywhere = 1.0`；`!= 0` → `everywhere = EVERYWHERE_INIT = 0.05` |
| `firstcall_i` | 是 | `0` | 仅追踪时令牌；在函数体中被丢弃（`_ = firstcall_i`） |
| `probe_id` | 是 | `""` | 仅追踪时令牌；在函数体中被丢弃（`_ = probe_id`） |

## 输入端口

| 字段 | 形状 | dtype | 意图 | 描述 |
|------|------|-------|------|------|
| `dt` | 标量 | float64 | in | 时间步长（天） |
| `adapted` | `(npts, nvm)` | float64 | in | 长期气候适应性得分 [0, 1] |
| `regenerate` | `(npts, nvm)` | float64 | in | 再生得分 [0, 1] |
| `neighbours` | `(npts, NbNeighb)` | int32 | in | 邻居格点的 1-based 索引（8槽 Moore 邻域） |
| `cn_ind` | `(npts, nvm)` | float64 | in | 单株冠层面积（m²） |
| `veget_cov_max` | `(npts, nvm)` | float64 | inout | 最大分数植被覆盖度 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | 按植物部位和元素划分的每 PFT 生物量（gC m⁻²） |
| `ind` | `(npts, nvm)` | float64 | inout | 个体密度（m⁻²） |
| `age` | `(npts, nvm)` | float64 | inout | PFT 平均年龄（yr） |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | 各叶龄级叶片比例 |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | 长期平均净初级生产力（gC m⁻² yr⁻¹） |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | 上一年最大叶片质量（gC m⁻²） |
| `senescence` | `(npts, nvm)` | bool | inout | 衰老标志 |
| `PFTpresent` | `(npts, nvm)` | bool | inout | PFT 当前是否存在 |
| `everywhere` | `(npts, nvm)` | float64 | inout | 自然区域中该 PFT 的空间分布比例 [0, 1] |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | 自上次生长启动以来的时间（天） |
| `need_adjacent` | `(npts, nvm)` | bool | inout | PFT 是否需要相邻种源 |
| `RIP_time` | `(npts, nvm)` | float64 | inout | 自上次消除以来的时间（yr） |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | 归因于生物量初始化的 CO₂ 通量（gC m⁻² day⁻¹） |

轴范围：`nvm=13`，`nparts=8`，`nelements=1`，`nleafages=4`，`NbNeighb=8`。

## 输出端口

`OUTPUT_PORTS`（源码顺序）：

| 端口 | 形状 | dtype | 描述 |
|------|------|-------|------|
| `avail_tree` | `(npts,)` | float64 | 乔木定殖可用空间 |
| `avail_grass` | `(npts,)` | float64 | 草地定殖可用空间 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | 更新后的生物量 |
| `ind` | `(npts, nvm)` | float64 | 更新后的个体密度 |
| `age` | `(npts, nvm)` | float64 | 更新后的平均年龄 |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | 更新后的叶龄级比例 |
| `npp_longterm` | `(npts, nvm)` | float64 | 更新后的长期净初级生产力 |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | 更新后的上年最大叶片质量 |
| `senescence` | `(npts, nvm)` | bool | 更新后的衰老标志 |
| `PFTpresent` | `(npts, nvm)` | bool | 更新后的存在标志 |
| `everywhere` | `(npts, nvm)` | float64 | 更新后的空间分布比例 |
| `when_growthinit` | `(npts, nvm)` | float64 | 更新后的生长启动计时器 |
| `need_adjacent` | `(npts, nvm)` | bool | 更新后的邻接需求标志 |
| `RIP_time` | `(npts, nvm)` | float64 | 更新后的消除后时间 |
| `co2_to_bm` | `(npts, nvm)` | float64 | 更新后的 CO₂ 至生物量通量 |
| `veget_cov_max` | `(npts, nvm)` | float64 | 透传，值不变 |

## 关键闭包常数

| 常数 | 值 | 来源 | 含义 |
|------|-----|------|------|
| `NVM` | 13 | `pft_parameters_var.f90:37` | PFT 数量 |
| `NPARTS` | 8 | `constantes_var.f90:161` | 生物量分室（叶、地上边材、地下边材、地上心材、地下心材、根、果实、碳储量） |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | 追踪的生物地球化学元素（仅碳） |
| `NLEAFAGES` | 4 | `constantes_var.f90:150` | 叶龄级数 |
| `MIN_STOMATE` | 1.0e-8 | `constantes_var.f90` | 近零保护值，全局使用 |
| `ADAPTED_CRIT` | `1 − 1/e ≈ 0.6321` | `lpj_pftinout.f90` | 消除/引入的适应性阈值 |
| `REGENERATE_CRIT` | `1/e ≈ 0.3679` | `lpj_pftinout.f90` | 引入的再生阈值 |
| `FPC_CRIT` | 0.95 | `:840` | 木质 FPC 最大容许总量 |
| `MIN_AVAIL` | 0.01 | `:754` | 可用量下限 |
| `IND_0` | 0.02 | `:756` | 引入时的幼苗个体密度（m⁻²） |
| `RIP_TIME_MIN` | 1.25 | `:760` | 再次引入前的最小恢复时间（yr） |
| `NPP_LONGTERM_INIT` | 10.0 | `:762` | 引入时的净初级生产力播种值（gC m⁻² yr⁻¹） |
| `EVERYWHERE_INIT` | 0.05 | `:764` | treat_expansion 激活时的 `everywhere` 播种值 |
| `ONE_YEAR` | 365.0 | — | 每年天数（无闰年日历） |
| `LARGE_VALUE` | 1.0e33 | — | 引入时 `when_growthinit` 的哨兵值 |

## 形状轴编码

| 轴 | 状态 | 值 |
|----|------|-----|
| `npts` | 运行时泛型 | 追踪时从 `.shape[0]` 读取 |
| `nvm` | 固定 | 13（`Closures.NVM`） |
| `nleafages` | 固定 | 4（`Closures.NLEAFAGES`） |
| `nparts` | 固定 | 8（`Closures.NPARTS`） |
| `nelements` | 固定 | 1（`Closures.NELEMENTS`） |
| `NbNeighb` | 固定 | 8（若不等于 8 源码中止）；仅读取基数槽 0、2、4、6 |

## Fortran 来源

`SUBROUTINE pftinout` @ `src_stomate/lpj_pftinout.f90:128-485`，
ORCHIDEE 源码档案提交版本 `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。
幼苗初始化算术：`stomate_data.f90:252-312`。
