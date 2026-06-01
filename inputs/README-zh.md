> [English](README.md) · **中文**

# 示例输入 — 真实气候强迫场 + 碳库（2°分辨率）

预构建、可再分发的示例数据，使 DGVM-STOMATE 链无需下载原始数据即可在**真实气候下进行前向模拟**。两个文件均基于**相同的 2° 全球陆地向量**（`npts = 5391` 个陆地格点，来自 90×180 经纬度规则网格），因此无需重新索引即可直接组合。

```
inputs/
  real_forcings_2deg.npz                      # 0.4 MB — 5 climate forcings + grid sidecar
  real_pools_2deg.npz                         # 7.8 MB — 4 ModelState carbon pools + raw totals
```

这些是 `orchidee_dgvm.preprocessing.forcing_real` 和 `orchidee_dgvm.preprocessing.pools_real` 中重网格化流水线的缓存输出。由于 `load_or_build()` 在缓存存在时直接返回缓存，**使用这些文件只需核心依赖（`jax`、`numpy`）** — `realdata` 扩展（`rasterio`、`pyhdf`、`pyproj`、`global-land-mask`）仅在从原始栅格*重建*时才需要。

## 使用方法

```python
from orchidee_dgvm.dynamics import driver

# Forward model — one model day on real WorldClim climate + real carbon pools:
out = driver.run(res_deg=2.0, data_dir="inputs", real_pools=True, pools_dir="inputs")
# out: the final ModelState — the 32 fields as top-level keys
#      (out["biomass"], out["veget_cov_max"], …) on the 5391-cell land vector
out["grid"]            # lat/lon sidecar (edges, per-cell coords, land index)

# Spin-up to equilibrium — the same driver under the until_converged stopping rule:
out = driver.run(res_deg=2.0, data_dir="inputs", until_converged=True, max_years=50)
out["trajectory"]      # year-by-year global ind / cover / biomass + convergence flag
```

`data_dir="inputs"` 相对于进程工作目录解析；如果从其他位置运行，请传入绝对路径。加载器按 `res_deg` 对文件进行索引，并自动匹配 `real_forcings_2deg.npz`。碳库文件平放在同一目录中，因此传入 `pools_dir="inputs"` — 否则链会在 `<data_dir>/real_pools/` 下查找。

---

## `real_forcings_2deg.npz` — 气候强迫场

该链在陆地向量上的 5 个可观测边界强迫，以及网格附属信息（grid sidecar）。`driver.run` 仅覆盖合成链输入的这 5 个端口（在严格的形状/数据类型一致性断言下）；其余部分保持合成初始化。

| 键名 | 形状 | 单位 | 推导方法 |
|---|---|---|---|
| `precip_annual` | `(5391,)` | mm/yr | WorldClim **BIO12**（年降水量），截取 ≥ 0 |
| `gdd0` | `(5391,)` | degree-days | Σ₁₂ 月 `clip(tavg_m, 0, ∞) · ndays_m`，来自 12 个月度 WorldClim `tavg` 瓦片 |
| `t2m_daily` | `(5391,)` | K | WorldClim **BIO1**（年均温，°C）+ 273.15 |
| `t2m_min_daily` | `(5391,)` | K | WorldClim **BIO6**（最冷月最低温，°C）+ 273.15 |
| `resolution` | `(5391, 2)` | m | `[dx = res·111320·cos(lat), dy = res·111320]`（dx 随纬度缩小） |
| `lat_pts`, `lon_pts` | `(5391,)` | ° | 各陆地格点的格点中心坐标 |
| `land_flat_index` | `(5391,)` | — | 各陆地格点在 90×180 网格中的 C 序展平索引 |
| `lat_e`, `lon_e` | `(91,)`, `(181,)` | ° | 网格格点边界（用于绘图 / pcolormesh） |
| `nlat`, `nlon`, `res_deg` | 标量 | — | 网格元数据（90, 180, 2.0） |

**数据来源：** WorldClim 2.1，10 角分瓦片（`bio1`、`bio6`、`bio12`、`tavg_01…12`），https://worldclim.org。可免费用于学术/非商业用途，但瓦片**不得再分发** — 这正是本仓库提供派生的 2° 聚合结果而非原始瓦片的原因。如需完全可再分发的重建，可替换为 CHELSA（CC-BY）。

**重网格化：** 每个 WorldClim 细分辨率像元被分入包含其中心点的 2° 格点；每个格点的值为忽略 NaN 的**块平均**（`bincount` 求和/计数）。陆地掩膜来自 `global_land_mask`。

---

## `real_pools_2deg.npz` — 碳库

在相同陆地向量上，4 个 ModelState 碳库字段的观测推导初始值。`driver.run(real_pools=True)` 将这些值注入以替代合成碳库（严格形状一致性，从不广播）。形状符号：`NVM=13` 个 PFT，`NPARTS=8` 个生物量分部，`NELEMENTS=1`，`NCARB=3` 个土壤碳库。

**模式就绪碳库（链实际使用的内容）：**

| 键名 | 形状 | 单位 | 含义 |
|---|---|---|---|
| `biomass` | `(5391, 13, 8, 1)` | gC/m² | 活体生物量碳，分为 8 个异速生长部分 |
| `carbon` | `(5391, 3, 13)` | gC/m² | 土壤有机碳，3 个碳库（活性/慢速/被动）— 注意轴顺序 `(npts, ncarb, nvm)` |
| `npp_longterm` | `(5391, 13)` | gC/m²/yr | 规定的生产力驱动量 |
| `veget_cov_max` | `(5391, 13)` | 比例 | 各 PFT 最大植被覆盖度（每行之和 ≈ 1） |

**原始重网格化总量（诊断 / 数据来源，链不使用）：**
`agb_c`、`bgb_c`、`total_live_c`、`soc_total`、`npp` `(5391,)`；`veget_max`
`(5391, 13)`。另附与强迫场文件相同的网格附属信息键。

**数据来源**（机器可读形式此前以 `*.provenance.json` 附属文件形式提供 — 现以 JSON 块内联于本文件末尾）：

| 字段 | 数据集 | 原始分辨率 | 许可证 |
|---|---|---|---|
| biomass | Spawn & Gibbs 2020，协调的地上/地下生物量碳 2010 — ORNL DAAC，DOI [10.3334/ORNLDAAC/1763](https://doi.org/10.3334/ORNLDAAC/1763) | 300 m，Mg C/ha | CC-BY 4.0 |
| soil_carbon | SoilGrids 2.0 OCS 0–30 cm — ISRIC（Poggio et al. 2021） | ~250 m，t/ha | CC-BY 4.0 |
| npp | MODIS MOD17A3HGF v061 2020 — NASA LP DAAC | 500 m 正弦投影，kgC/m²/yr | NASA 开放 |
| pft | ESA CCI Land Cover PFT v2.0.8（Harper et al. 2023），DOI [10.5285/26a0f46c95ee4c29b5c650b129aab788](https://doi.org/10.5285/26a0f46c95ee4c29b5c650b129aab788) | 300 m | CEDA（署名） |

**重网格化：** 原始 250–500 m 栅格经块平均降采样至 2°（远粗于原始分辨率）。MOD17 正弦投影 HDF-EOS 粒子通过 `pyproj` 重投影到经纬度；SoilGrids（中断古德匀面积投影）通过 `rasterio.warp` 重投影；CCI PFT NetCDF 通过 `rasterio` 进行抽取读取，并交叉映射到 ORCHIDEE 的 13 个 PFT。单位统一转换为 gC/m²（生物量、土壤碳）和 gC/m²/yr（净初级生产力 NPP）。

### ⚠ 占位 (暂定) 分配方案（建模假设，**非**实测值）

观测数据给出的是*总量*；模型需要数据中未包含的*分配方案*。以下是已记录的假设，待进一步完善（理想情况下，一旦碳循环算子就位，通过短期启动积分 (spin-up) 确定）：

- **8 部分生物量拆分** — `[0.03, 0.10, 0.04, 0.45, 0.18, 0.15, 0.01, 0.04]`，对应 `(leaf, sap_above, sap_below, heart_above, heart_below, root, fruit, carbres)`。
- **3 碳库土壤拆分** — `[0.02, 0.28, 0.70]`，对应 `(active, slow, passive)`。
- 每个格点净初级生产力 (NPP) 和土壤碳密度的**逐 PFT 广播**。
- **CCI → ORCHIDEE PFT 交叉映射**（`_pools_regrid_pft`）。

### 范围说明

本链是 STOMATE 的植被**结构**尾部 — 不包含光合作用/分配/呼吸/周转/土壤分解。使用 `real_pools=True` 时，碳库被**注入并重新分配**（通过死亡率、覆盖度变化），而**不是演化**的。因此，该路径是一次真实数据*管道贯通*运行（真实输入流经模式，输出保持有限值），而非碳平衡模拟。完整的碳循环是已记录的路线图，而非当前的功能声明。
