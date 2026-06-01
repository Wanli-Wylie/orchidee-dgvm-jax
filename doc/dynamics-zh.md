> [English](dynamics.md) · **中文**

# ORCHIDEE DGVM-STOMATE 组合

LPJ 植被动态模型 (DGVM) 尾部算子的 JAX 组合 — STOMATE 中的 9 个调用位点，覆盖 7 个唯一叶算子，按执行顺序排列：

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

## 本目录内容

| 模块 | 作用 |
|---|---|
| `state.py` | 共享状态模式 — 包含 32 个字段的 `ModelState` dataclass、`default_initial_state` 以及 `default_forcings`。契约文档：`state_contract.md`。 |
| `step.py` | DGVM 组合本体 — 导入各叶算子核（`orchidee_dgvm.operators.orchidee_<name>`），并将共享状态串联贯穿 9 个阶段。`step(state, forcings) -> state` 是纯组合函数，返回最终状态。 |
| `setup.py` | `make_inputs` — 组装初始条件与边界强迫（以合成默认值为基础，叠加真实预处理数据）。 |
| `driver.py` | 实验驱动器 — `run(...)` 通过 `setup` 组装输入，随后推进模式：固定天数（前向模拟），或积分至平衡态（`until_converged=True`，同时记录逐年轨迹）。前向模拟与启动积分 (spin-up) 共用同一个 `run`，仅停止规则不同。 |

分层结构与 ESM 运行相对应：**`state`（初始条件）→ `step`（模式，单日步长）→ `driver`（输入组装 + 时间循环 + 运行)**。前向模拟与启动积分 (spin-up) 是同一个 `driver.run` 在两种停止规则下的执行 — 固定天数与积分至平衡态 — 并非两套独立模式；spin-up 是一种运行模式，而非第二个模式。

真实数据摄取（将 WorldClim 气候数据及观测碳库重网格化至模式陆地向量）位于同级包 `orchidee_dgvm.preprocessing` 中。`inputs/` 目录中缓存的示例输入可使前向驱动器仅依赖核心依赖项（`jax`、`numpy`）即可运行；`realdata` 扩展包（`rasterio`、……）仅在需要从原始栅格重建缓存时才是必要的。

## 共享状态

每个阶段均读写同一个 `ModelState` pytree，该结构承载全部 32 个字段。`step` 在完成全部 9 个阶段后返回最终状态；不存在各阶段的中间快照。`state_contract.md` 是权威契约文档（入口状态、各阶段写入面、数据类型）。边界强迫以普通 dict 的形式在调用时传入。布尔型字段（`PFTpresent`、`senescence`）在传输中以 float64 0/1 表示。

## 适用范围

本组合计算的是植被**结构**，而非碳收支 — 不包含光合作用、分配、呼吸、周转或土壤碳（详见仓库 README）。正确性已通过源码编译的 Fortran 参照基准在外部验证；该参照基准装置单独维护，不属于本交付物的组成部分。
