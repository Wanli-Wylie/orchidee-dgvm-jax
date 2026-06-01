> [English](architecture.md) · **中文**

# 架构

本文档引导读者了解 `orchidee_dgvm` 代码库——这是对 ORCHIDEE / STOMATE 动态全球植被模型 (DGVM) 算子及其组合的 JAX 重新实现，将其组装成一个离线陆面模式的运行流程。本仓库是**科学代码本身**：算子核，各算子共享的逐植物功能型 (PFT) 常数，以及将植被状态串联穿越各算子的时间步骤。代码中刻意不包含实验运行器或调度层——代码即模拟本身，而非其外壳。

## 包结构

```
src/orchidee_dgvm/
  pft/         ORCHIDEE per-PFT tables (SLA, ext_coeff, natural/tree masks …) + closures
  operators/   leaf operator kernels, one module each (orchidee_<name>.py)
  dynamics/       the DGVM-STOMATE composition (`step`) + the experiment `driver` (run)
doc/           this document + a one-page description per operator (doc/operators/)
tests/         JAX-free smoke tests
```

## 科学组合：DGVM 时间步

DGVM 组合是 STOMATE 中 LPJ 植被动态的末段——9 个调用点覆盖 7 个唯一算子，按执行顺序排列：

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

它将一个**包含 32 个字段的共享植被状态**（`ModelState`，定义于 `dynamics/state.py`）串联穿越各阶段：扰动（fire）→ 死亡率过滤（kill）→ 密度自疏（gap）→ 光竞争（light）→ 定殖 / 建群（establish）→ 冠层异速生长（crown）→ 守恒碳库的植被覆盖度重缩放（cover）。`dynamics/step.py` 是一个薄层编排器——它导入每个算子的 JAX 核（`Inputs` + `JITTED_OP`）并路由共享状态，而非重新实现一个单体组合器。纯粹的组合函数为 `step(...)`。

## 算子模式

每个算子是一个独立的核模块加一页说明文档——所有十二个算子具有相同的形态：

| 文件 | 作用 |
|---|---|
| `operators/orchidee_<name>.py` | JAX 核：带类型的 `Inputs` 数据类、数值计算主体，以及经过 jit 编译的入口点 `JITTED_OP` |
| `doc/operators/<name>.md` | 算子的计算内容及其共享状态的输入 / 输出 |

这种可重复性正是设计的意图：理解了一个算子的审阅者即可理解所有算子，而时间步骤"不过是"它们的组合。

## 模拟驱动器

DGVM 时间步被驱动为一个离线陆面模式：

- `dynamics/step.py` — `step(...)`：9 阶段组合的一次通过（一个模式日）。
- `dynamics/driver.py` — `run(...)`：通过 `setup.make_inputs` 组装真实数据输入，然后推进模式——固定天数（前向模拟）或直至达到植被结构平衡态（`until_converged=True`，附带松弛轨迹 (时间序列)）。
- `dynamics/setup.py` — `make_inputs(...)`：将真实 WorldClim 气候（以及可选的观测碳库）叠加到合成播种初始条件加强迫场上。
- `orchidee_dgvm/preprocessing/` — 真实输入数据流水线：对观测数据进行重网格化并将其映射到 `ModelState` 上（需要 `realdata` 附加包）。
- `dynamics/state.py` — `ModelState` 模式（32 个字段）以及对无观测来源字段的确定性播种入口状态抽取。
- `dynamics/state_contract.md` — 权威的逐阶段状态契约。

## 范围

本组合计算的是植被**结构**，而非碳收支——其中不包含光合作用、分配、呼吸、周转或土壤碳机制，因此碳库被初始化并重新分配，而非经过演化。完整的碳循环已列入有据可查的路线图。

每个算子对源 Fortran 的正确性已通过带外方式验证（构建源码的 Fortran 预言机，逐阶段、逐字段进行差分测试 / 等价性检验）；该装置单独维护，不属于本交付物的范围，本交付物的目的是呈现 DGVM 代码结构。真实输入数据集以及任何已执行的基准测试数字同样超出本快照的范围。
