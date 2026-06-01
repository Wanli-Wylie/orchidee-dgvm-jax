> [English](../operators/season.md) · **中文**

# season — 季节性气候统计量与物候触发器积累

`season`（STOMATE `stomate_season.f90:168-1478`）积累长期及次年尺度气候统计量——
温度、土壤湿度、土壤温度、生长度日、降水量、湿度——并据此触发或重置各植物功能型
的物候触发器。它还内嵌了 `downward_solar_flux` 辅助函数（`src_global/solar.f90:288-596`），
由纬度和年积日推算日向下太阳辐照度，用于驱动 `gdd_init_date` 生长季边界检测。

该算子已存在于算子库中（实现于
`src/orchidee_dgvm/operators/orchidee_season.py`），
但尚未接入当前模拟链。

## 算法摘要

每个日时间步长执行 22 个编号节段。每步均执行的节段：

1. **首次调用重初始化（§1.3）：** 每个运行状态数组均受 `ABS(SUM(...)) < MIN_STOMATE`
   谓词保护。接近零的数组将被重初始化：湿度可用性和温度平均值从对应的日值播种；
   休眠累积器（`gdd_m5_dormance`、`gdd_midwinter`、`ncd_dormance`）设为 `UNDEF`；
   `minmoiavail_thisyear` 设为 `LARGE_VALUE`。

2. **太阳辐射通量 / `gdd_init_date` 更新（§1.3 之后）：** 内嵌的
   `_downward_solar_flux` 辅助函数通过开普勒/轨道力学参数
   （`ecc=0.016724`、`perh=102.04°`、`xob=23.446°`）与每格点天顶角几何关系，
   计算直接向下短波辐射通量 `solad`（形状 `(npts,)`）。当 `solad < gdd_init_date[:,1]`
   时，`gdd_init_date` 的两列同时更新，追踪年度太阳辐射最低点处的日期与通量
   （该边界用于重置生长度日累积器）。

3. **湿度可用性（§2）：** 线性松弛——月尺度（`tau_hum_month=20 d`）和周尺度
   （`tau_hum_week=7 d`）。对植物功能型 ≥ 1，低于 IEEE-754 `eps` 的近零值被清零。

4. **2 米气温（§3）：** `tau_longterm` 按 `min(tau_longterm + dt, 3 × 365 d)` 增长。
   `t2m_longterm` 在 `tau_longterm` 窗口内松弛，并截断到 `[253.1 K, 303.1 K]`。
   `t2m_month` 和 `t2m_week` 分别在 20 d 和 7 d 窗口内松弛。`Tseason_tmp` 和
   `Tseason_length` 每步在暖季（`t2m_week > 273.15 K`）时累积温度。春季最低气温计数器
   `Tmin_spring_time` 仅对阔叶夏绿植物功能型（leaf_tab=1，pheno_type=2）计数。
   `onset_date` 在 `begin_leaves` 为真时设为 `julian_diff`。

5. **土壤温度与土壤湿度（§4、§5）：** 20 d 月尺度松弛，附近零值清零。

6. **生长度日（§7–§10）：**
   - `gdd_from_growthinit`（仅非自然植物功能型）：当 `T > 273.15 K` 时累积
     `dt × (T − 273.15 K)`。
   - `gdd_m5_dormance`（所有三列 `pheno_gdd_crit` 均已定义的植物功能型）：
     以 `tau_gdd=40 d` 指数衰减；在 `−5 °C` 阈值以上累积；在太阳辐射最低点日期重置。
   - `gdd_midwinter`（`ncdgdd_temp ≠ undef` 的植物功能型）：仅在盛夏窗口之外
     （`t2m_month > t2m_week AND t2m_month > t2m_longterm`）累积。
   - `ncd_dormance`（同上门控）：计算冷日数，上限为 `ncd_max = 3 × 365 d`。
   - `ngd_minus5`（所有植物功能型）：计算 `−5 °C` 以上的暖日数；以 `tau_ngd=50 d`
     衰减。

7. **湿度休眠（§11）：** `hum_min_dormance` 追踪月湿度可用性的运行最低值；
   `time_hum_min` 计算自上次最低值被设定以来的经过天数。

8. **长期净初级生产力和周转（§12、§13）：** 在 `tau_longterm` 上松弛，
   乘以 `ONE_YEAR=365 d` 将日通量换算为年速率。

9. **周 GPP（§14）：** 在 `tau_gpp_week=7 d` 上松弛；`veget_cov_max ≤ 0` 处清零。

10. **年极值（§15–§18）：** 湿度可用性的运行最大/最小值、最大周 GPP、累积 GDD0、
    累积降水量——均在 `_thisyear` 数组中追踪。

11. **叶量最大值与冠层覆盖度（§19）：** `ok_stomate_i` 和 `ok_dgvm_i` 门控三个分支
    （见下方模式标志说明）。被验证的配置（`ok_stomate=1, ok_dgvm=0`）执行 §19.3 分支：
    对每个植物功能型 ≥ 1，当叶片生物量超过当前最大值时更新 `lm_thisyearmax`。
    在 DGVM 模式（`ok_dgvm=1`）下，§19.2 分支额外按每植物功能型叶片寿命时间尺度
    松弛 `maxfpc_lastyear` 和 `lm_thisyearmax`，并计算自然植被分数 `fracnat`。

12. **年末滚动（§21，`last_ts_year` 被追踪）：** 通过 `jax.lax.cond` 对被追踪的
    `last_ts_year` 标志进行调度。为真时：`_lastyear` 气候学数组在
    `tau_climatology=20 yr` 上松弛；`_thisyear` 数组重置；`Tseason` 计算为
    `Tseason_tmp / Tseason_length`（生长季非零处）；非自然植物功能型在
    `maxfpc_lastyear` 中的条目清零。

13. **食草动物压力（§22）：** 仅有的 INTENT(out) 端口 `herbivores` 对自然植物功能型
    由长期净初级生产力（`npp_longterm`）经幂律 HVC 公式（`HVC1=0.019`，`HVC2=1.38`）
    计算。非自然植物功能型和裸土格（植物功能型 0）赋饱和哨兵值 `100 000`。
    常绿植物功能型使用 `green_age_ever=2.0`；落叶使用 `green_age_dec=0.5`。

## 即时（JIT）编译入口点

```python
JITTED_OP = jax.jit(
    season,
    static_argnames=("probe_id", "ok_stomate_i", "ok_dgvm_i"),
)
```

**函数签名：**
```python
def season(
    inputs: Inputs,
    *,
    last_ts_year: jax.Array | int | bool,
    probe_id: str = "",
    ok_stomate_i: int = 1,   # Closures.OK_STOMATE_DEFAULT
    ok_dgvm_i: int = 0,      # Closures.OK_DGVM_DEFAULT
) -> Outputs:
```

### 静态关键字参数（模式标志）

| 标志 | 类型 | 默认值 | 门控内容 |
|---|---|---|---|
| `ok_stomate_i` | `int`（静态） | `1` | §19 叶量/冠层更新的外层门控。为 `0` 时，`lm_thisyearmax` 对每个植物功能型解析赋值为 `lai_max[j] / sla[j]`（§19.4 分支）。 |
| `ok_dgvm_i` | `int`（静态） | `0` | §19 内层门控。为 `1`（植被动态激活）时，计算 `fracnat` 并按叶片寿命时间尺度松弛 `maxfpc_lastyear` 和 `lm_thisyearmax`（§19.2 分支）。为 `0` 时使用更简单的 §19.3 运行最大值分支。需 `ok_stomate_i=1` 才能进入植被动态分支。 |
| `probe_id` | `str`（静态） | `""` | 追踪标签令牌；仅在 JIT 编译时消耗，不参与算术体。 |

### 被追踪的关键字参数

| 参数 | 类型 | 调度方式 |
|---|---|---|
| `last_ts_year` | `jax.Array \| int \| bool`（被追踪） | 在算术体内通过 `jax.lax.cond` 调度（§21 年末滚动）。采样比例 50/50。 |

## 输入端口

### 标量

| 字段 | 形状 | dtype | INTENT | 描述 |
|---|---|---|---|---|
| `dt` | `()` | float64 | in | 时间步长（天）。 |
| `tau_longterm` | `()` | float64 | inout | 长期松弛有效窗口（天）；趋向 `3 × 365 d`。 |
| `julian_diff` | `()` | float64 | in | 年积日（来自 `time.f90`）；用于太阳辐射通量和休眠重置逻辑。 |

### 活跃的 INTENT(in) 数组端口

| 字段 | 形状 | dtype | INTENT | 描述 |
|---|---|---|---|---|
| `veget_cov` | `(npts, nvm)` | float64 | in | 每植物功能型实际植被覆盖度。 |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | 每植物功能型最大植被覆盖度。 |
| `moiavail_daily` | `(npts, nvm)` | float64 | in | 每植物功能型日湿度可用性。 |
| `t2m_daily` | `(npts,)` | float64 | in | 日 2 米气温（K）。 |
| `tsoil_daily` | `(npts, nslm)` | float64 | in | 日土壤温度廓线（K）；`nslm=11` 个 CWRR 层次。 |
| `soilhum_daily` | `(npts, nslm)` | float64 | in | 日土壤湿度廓线；`nslm=11` 个 CWRR 层次。 |
| `lalo` | `(npts, 2)` | float64 | in | 纬度/经度（度）。第 0 列（纬度）供 `_downward_solar_flux` 使用。 |
| `precip_daily` | `(npts,)` | float64 | in | 日降水量。 |
| `npp_daily` | `(npts, nvm)` | float64 | in | 每植物功能型日净初级生产力。 |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | in | 生物量库；叶碳位于 `[:, :, ILEAF=0, ICARBON=0]`。 |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | in | 日生物量周转。 |
| `gpp_daily` | `(npts, nvm)` | float64 | in | 每植物功能型日总初级生产力。 |
| `when_growthinit` | `(npts, nvm)` | float64 | in | 自生长启动以来的天数（0 = 休眠）。 |
| `begin_leaves` | `(npts, nvm)` | bool | in | 当前时间步长的展叶标志。 |

### INTENT(inout) 数组端口（进入时读取，更新后返回）

| 字段 | 形状 | dtype | 描述 |
|---|---|---|---|
| `maxmoiavail_lastyear` | `(npts, nvm)` | float64 | 年最大湿度可用性——上一年气候学值。 |
| `maxmoiavail_thisyear` | `(npts, nvm)` | float64 | 当年运行年最大湿度可用性。 |
| `minmoiavail_lastyear` | `(npts, nvm)` | float64 | 年最小湿度可用性——上一年气候学值。 |
| `minmoiavail_thisyear` | `(npts, nvm)` | float64 | 当年运行年最小湿度可用性。 |
| `maxgppweek_lastyear` | `(npts, nvm)` | float64 | 年最大周 GPP——上一年气候学值。 |
| `maxgppweek_thisyear` | `(npts, nvm)` | float64 | 当年运行年最大周 GPP。 |
| `gdd0_lastyear` | `(npts,)` | float64 | 0 °C 以上年生长度日——上一年。 |
| `gdd0_thisyear` | `(npts,)` | float64 | 当年运行 0 °C 以上生长度日。 |
| `precip_lastyear` | `(npts,)` | float64 | 年总降水量——上一年。 |
| `precip_thisyear` | `(npts,)` | float64 | 当年运行年降水量总计。 |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | 年最大叶片生物量——上一年。 |
| `lm_thisyearmax` | `(npts, nvm)` | float64 | 当年运行年最大叶片生物量。 |
| `maxfpc_lastyear` | `(npts, nvm)` | float64 | 年最大冠层覆盖度——上一年。 |
| `maxfpc_thisyear` | `(npts, nvm)` | float64 | 当年运行年最大冠层覆盖度。 |
| `moiavail_month` | `(npts, nvm)` | float64 | 月尺度（20 天）湿度可用性。 |
| `moiavail_week` | `(npts, nvm)` | float64 | 周尺度（7 天）湿度可用性。 |
| `t2m_longterm` | `(npts,)` | float64 | 长期气温（K），截断至 [253.1, 303.1] K。 |
| `t2m_month` | `(npts,)` | float64 | 月尺度（20 天）2 米气温（K）。 |
| `t2m_week` | `(npts,)` | float64 | 周尺度（7 天）2 米气温（K）。 |
| `tsoil_month` | `(npts, nslm)` | float64 | 月尺度土壤温度廓线。 |
| `soilhum_month` | `(npts, nslm)` | float64 | 月尺度土壤湿度廓线。 |
| `npp_longterm` | `(npts, nvm)` | float64 | 每植物功能型长期年净初级生产力。 |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | float64 | 长期年周转量。 |
| `gpp_week` | `(npts, nvm)` | float64 | 每植物功能型周 GPP。 |
| `gdd_m5_dormance` | `(npts, nvm)` | float64 | −5 °C 以上生长度日累积器（休眠退出判据）。 |
| `gdd_midwinter` | `(npts, nvm)` | float64 | 寒冷季节生长度日累积器（仲冬积温）。 |
| `ncd_dormance` | `(npts, nvm)` | float64 | 休眠期间冷日数。 |
| `ngd_minus5` | `(npts, nvm)` | float64 | −5 °C 以上暖日数（指数衰减）。 |
| `time_hum_min` | `(npts, nvm)` | float64 | 自上次湿度最低值以来的经过天数。 |
| `hum_min_dormance` | `(npts, nvm)` | float64 | 休眠期间月湿度可用性最低值。 |
| `gdd_init_date` | `(npts, 2)` | float64 | 第 0 列：太阳辐射最低点年积日；第 1 列：该点辐射通量。 |
| `gdd_from_growthinit` | `(npts, nvm)` | float64 | 自生长启动以来的生长度日（仅非自然植物功能型）。 |
| `Tseason` | `(npts,)` | float64 | 暖季平均气温（年末计算）。 |
| `Tseason_tmp` | `(npts,)` | float64 | 运行暖季温度和。 |
| `Tseason_length` | `(npts,)` | float64 | 运行暖季持续时长（天）。 |
| `Tmin_spring_time` | `(npts, nvm)` | float64 | 阔叶夏绿植物功能型的春季天数计数器。 |
| `onset_date` | `(npts, nvm)` | float64 | 展叶起始年积日；展叶事件之外为 0。 |

## 输出端口（`OUTPUT_PORTS`）

共 39 个端口：38 个 INTENT(inout) 更新后重新发出 + 1 个 INTENT(out)。

| 端口 | 形状 | INTENT | 描述 |
|---|---|---|---|
| `tau_longterm` | `()` | inout | 更新后的有效长期窗口。 |
| `t2m_longterm` | `(npts,)` | inout | 更新后的长期气温。 |
| `t2m_month` | `(npts,)` | inout | 更新后的月尺度气温。 |
| `t2m_week` | `(npts,)` | inout | 更新后的周尺度气温。 |
| `Tseason` | `(npts,)` | inout | 暖季平均气温（年末更新）。 |
| `Tseason_tmp` | `(npts,)` | inout | 运行暖季温度和。 |
| `Tseason_length` | `(npts,)` | inout | 运行暖季持续时长。 |
| `gdd0_lastyear` | `(npts,)` | inout | GDD0 上一年（年末滚动）。 |
| `gdd0_thisyear` | `(npts,)` | inout | 当年运行 GDD0。 |
| `precip_lastyear` | `(npts,)` | inout | 上一年年总降水量。 |
| `precip_thisyear` | `(npts,)` | inout | 当年运行年降水量总计。 |
| `moiavail_month` | `(npts, nvm)` | inout | 月尺度湿度可用性。 |
| `moiavail_week` | `(npts, nvm)` | inout | 周尺度湿度可用性。 |
| `maxmoiavail_lastyear` | `(npts, nvm)` | inout | 上一年最大湿度可用性。 |
| `maxmoiavail_thisyear` | `(npts, nvm)` | inout | 当年运行最大湿度可用性。 |
| `minmoiavail_lastyear` | `(npts, nvm)` | inout | 上一年最小湿度可用性。 |
| `minmoiavail_thisyear` | `(npts, nvm)` | inout | 当年运行最小湿度可用性。 |
| `maxgppweek_lastyear` | `(npts, nvm)` | inout | 上一年最大周 GPP。 |
| `maxgppweek_thisyear` | `(npts, nvm)` | inout | 当年运行最大周 GPP。 |
| `lm_lastyearmax` | `(npts, nvm)` | inout | 上一年最大叶片生物量。 |
| `lm_thisyearmax` | `(npts, nvm)` | inout | 当年运行最大叶片生物量。 |
| `maxfpc_lastyear` | `(npts, nvm)` | inout | 上一年最大冠层覆盖度。 |
| `maxfpc_thisyear` | `(npts, nvm)` | inout | 当年运行最大冠层覆盖度。 |
| `npp_longterm` | `(npts, nvm)` | inout | 每植物功能型长期净初级生产力。 |
| `gpp_week` | `(npts, nvm)` | inout | 每植物功能型周 GPP。 |
| `gdd_m5_dormance` | `(npts, nvm)` | inout | −5 °C 以上生长度日累积器。 |
| `gdd_midwinter` | `(npts, nvm)` | inout | 仲冬生长度日累积器。 |
| `ncd_dormance` | `(npts, nvm)` | inout | 休眠期冷日数。 |
| `ngd_minus5` | `(npts, nvm)` | inout | 暖日数（衰减中）。 |
| `time_hum_min` | `(npts, nvm)` | inout | 自湿度最低点以来的天数。 |
| `hum_min_dormance` | `(npts, nvm)` | inout | 休眠最低湿度可用性。 |
| `gdd_from_growthinit` | `(npts, nvm)` | inout | 自生长启动以来的生长度日。 |
| `gdd_init_date` | `(npts, 2)` | inout | 太阳辐射最低点日期与通量。 |
| `Tmin_spring_time` | `(npts, nvm)` | inout | 阔叶夏绿植物功能型春季天数计数器。 |
| `onset_date` | `(npts, nvm)` | inout | 展叶起始年积日。 |
| `herbivores` | `(npts, nvm)` | **out** | 食草动物压力指数（天）；非自然植物功能型赋哨兵值 100 000。 |
| `tsoil_month` | `(npts, nslm)` | inout | 月尺度土壤温度廓线。 |
| `soilhum_month` | `(npts, nslm)` | inout | 月尺度土壤湿度廓线。 |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | inout | 长期年周转量。 |

## 关键源码锚定常数（`Closures`）

| 名称 | 值 | 含义 |
|---|---|---|
| `NVM` | `13` | 植物功能型数量（固定；静态展开各植物功能型循环）。 |
| `TAU_CLIMATOLOGY` | `20.0` | `_lastyear` 气候学数组松弛窗口（年）。 |
| `TAU_HUM_MONTH` | `20.0` | 月尺度湿度可用性松弛窗口（天）。 |
| `TAU_HUM_WEEK` | `7.0` | 周尺度湿度可用性松弛窗口（天）。 |
| `TAU_T2M_MONTH` | `20.0` | 月尺度 2 米气温松弛窗口（天）。 |
| `TAU_T2M_WEEK` | `7.0` | 周尺度 2 米气温松弛窗口（天）。 |
| `TAU_GPP_WEEK` | `7.0` | 周 GPP 松弛窗口（天）。 |
| `TAU_GDD` | `40.0` | `gdd_m5_dormance` 指数衰减时间尺度（天）。 |
| `TAU_NGD` | `50.0` | `ngd_minus5` 指数衰减时间尺度（天）。 |
| `COEFF_TAU_LONGTERM` | `3.0` | `tau_longterm_max = 3 × ONE_YEAR = 1095 d`。 |
| `TLONG_REF_MIN` | `253.1` | `t2m_longterm` 下截断值（K）。 |
| `TLONG_REF_MAX` | `303.1` | `t2m_longterm` 上截断值（K）。 |
| `NCD_MAX_YEAR` | `3.0` | `ncd_max = 3 × 365 d`；`ncd_dormance` 上限。 |
| `GDD_THRESHOLD` | `5.0` | 定义 −5 °C 生长度日基准的温度偏移量（°C）。 |
| `HVC1` | `0.019` | 食草动物消耗系数（幂律前因子）。 |
| `HVC2` | `1.38` | 食草动物消耗指数（幂律）。 |
| `GREEN_AGE_EVER` | `2.0` | 常绿植物功能型（pheno_model='none'）的绿叶龄乘数。 |
| `GREEN_AGE_DEC` | `0.5` | 落叶植物功能型的绿叶龄乘数。 |
| `ECC` | `0.016724` | 轨道偏心率（solar.f90 默认值）。 |
| `PERH` | `102.04` | 近日点经度（度，solar.f90 默认值）。 |
| `XOB` | `23.446` | 黄赤交角（度，solar.f90 默认值）。 |
| `LARGE_VALUE` | `1.0e33` | 初始化 `minmoiavail_thisyear` 所用哨兵值。 |
| `UNDEF` | `−9999.0` | 未设定休眠累积器的哨兵值。 |

## 形状轴编码

| 轴 | 类型 | 值 | 说明 |
|---|---|---|---|
| `npts` | 运行时泛型 | 从 `.shape[0]` 读取 | 空间范围；从不作为 `Closures` 属性。 |
| `nvm` | 固定 | `13` | 物理语义轴；各植物功能型循环通过 Python `for` 静态展开。 |
| `nslm` | 从形状推导（运行时） | `11`（CWRR 配置） | 由 `tsoil_*` 和 `soilhum_*` 数组携带；追踪时从 `.shape` 读取。 |
| `nparts` | 从形状推导（运行时） | 源声明范围 | 由 `biomass` 和 `turnover_*` 数组携带。 |
| `nelements` | 从形状推导（运行时） | 源声明范围 | 由 `biomass` 和 `turnover_*` 数组携带。 |

## 来源追溯

Fortran 参考源：`SUBROUTINE season`
@ `src_stomate/stomate_season.f90:168-1478`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`。

内嵌辅助函数：`downward_solar_flux` @ `src_global/solar.f90:288-596`。

算术体**不**将 `firstcall_season` 实现为运行时分支——经验证其始终为真，
其保护块无条件执行。`t2m_min_daily` INTENT(in) 端口在算术体中未被使用，
已从 `Inputs` 中删除。`time_lowgpp` DO 循环（`:693-710`）在源代码中
被完整注释掉（NVMODIF），不产生任何 JAX 操作。`sumfpc` 缩放块（`:1366-1377`）
同样被注释掉——无操作。
