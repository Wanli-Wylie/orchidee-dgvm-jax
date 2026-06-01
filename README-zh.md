> [English](README.md) · **中文**

# orchidee_dgvm

ORCHIDEE/STOMATE **动态全球植被模型 (DGVM)** 植被动态算子的 JAX 重实现。

## 项目简介

本项目实现了 ORCHIDEE/STOMATE 中基于 LPJ 的植被动态部分，将其分解为可复用的**叶算子**，并重组为包含 9 个阶段的 **DGVM 组合**：

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

每个算子均为小型、可微分的 JAX 函数；该组合将包含 32 个字段的共享植被状态依次传递给各算子，同一时间步长也驱动基于真实气候数据的前向模拟。

## 目录结构

```
src/orchidee_dgvm/
  pft/         ORCHIDEE per-PFT tables + shared closures
  operators/   leaf operator kernels, one module each (orchidee_fire.py, orchidee_kill.py, …)
  dynamics/    the DGVM composition (`step`) + init wiring (`setup`) + forward/spin-up drivers
  preprocessing/  real-data ingestion — regrids WorldClim climate + carbon pools (`realdata` extra)
inputs/        cached example forcings + carbon pools (2°), so the forward model runs
doc/           architecture + a one-page description per operator (doc/operators/)
tests/         smoke tests
```

## 为何选用 JAX 而非 Fortran

| 优势 | 本仓库的体现 |
|---|---|
| **正确性** | 算子直接移植自 STOMATE 子程序；逐阶段与源 Fortran 的等价性已在外部完成差分测试（oracle 构建不包含在本仓库中） |
| **性能** | 每个算子均为 `jax.jit` 编译的内核——可在 CPU 或 GPU 上运行，并在陆地格点维度上向量化 |
| **可组合性** | 分解后的可微分算子通过显式可读的时间步长函数（`dynamics/step.py`）进行组合，而非依赖单体式 Fortran 组合器 |

## 现状说明

本仓库是一个经过精心整理、面向展示的**交付物**：包含 DGVM **科学代码**——算子内核、DGVM 组合以及前向模拟/启动积分 (spin-up) 驱动器——不含实验运行框架或调度层。`inputs/` 目录下预置了缓存的示例输入数据（2° 分辨率），因此无需原始栅格数据流水线即可运行前向模拟。设计上不纳入范围的内容：Fortran-oracle 对比装置（单独维护）及原始输入栅格；碳循环部分列于下方已记录的路线图中，并非当前功能声明。

### 科学范围（重要说明）

本组合是 STOMATE 中植被**结构**部分的动态尾端，不包含任何碳收支机制（光合作用、分配、呼吸、周转、土壤碳）。因此，碳库仅被初始化并*重新分配*，而非*动态演化*——完整的碳循环是已记录的路线图，并非当前功能。

## 快速上手

```sh
uv sync                       # create env, install deps + this package (editable)
uv run python -c "import orchidee_dgvm; print(orchidee_dgvm.__version__)"
```

GPU 执行与真实数据流水线为可选的额外依赖：

```sh
uv sync --extra gpu           # jax[cuda13]
uv sync --extra realdata      # rasterio + global-land-mask (WorldClim pipeline)
```
