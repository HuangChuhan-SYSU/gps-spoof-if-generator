# GPS L1 C/A 欺骗中频生成

用一条已知的接收机轨迹渲染 GPS L1 C/A 复数基带中频，并在同一条轨迹上叠加一个被位置牵引的欺骗信号。真实信号和欺骗信号分别按各自的轨迹渲染，因此欺骗信号的码相位、多普勒和载波相位在物理上是自洽的。

## 目录

```
gps_sim_spoof/                 生成库
  constants.py                 光速、L1/码频率、WGS84、GPS 常数
  ca.py                        C/A 码生成与线性插值采样
  navbits.py                   导航电文（子帧、HOW、奇偶校验）
  ephemeris.py                 RINEX 星历读取、卫星状态、几何距离、电离层/对流层
  geodesy.py                   WGS84/ECEF/ENU 转换、姿态矩阵、比力
  trajectory.py                轨迹插值、天线相位中心、惯导数据
  power.py                     欺骗功率优势曲线
  pull.py                      牵引剖面（距离/时长/峰值速度）
  signal.py                    单个采样块的码相位、载波相位与累加器
  scene.py                     场景参数合并与时间边界
  quantize.py                  float I/Q 到交织 int16
  simulate.py                  整套仿真流程与真值输出
  selfcheck.py                 自检（码相位、多普勒、旁瓣）
  cli.py / demo.py             命令行与示例

generators/                    面向具体实验的生成脚本
  generate_series.py           共用真实中频 + 多组牵引，按 v{速度}_{dB}dB_{距离}m 命名
  generate_full_clean.py       把共用的真实中频补齐到整段解算时长
  generate_v30_3dB.py          单组：30 m/s、+3 dB、北向 1000 m
  generate_slow_cases.py       慢牵引：5 m/s 到 1000 m、2.5 m/s 到 600 m
```

## 依赖

```
pip install -r requirements.txt
```

本机验证版本为 Python 3.7、numpy 1.18、scipy 1.4。

## 需要的输入数据

仓库不包含数据。脚本里的 `ROOT` 指向数据目录，请按本机情况修改：

| 文件 | 用途 |
| --- | --- |
| `cleanDynamicNav.mat` | TEXBAT clean dynamic 解算结果，`navSolutions` 含 `X/Y/Z` 与 `rxTime` |
| `experiments/ds6_pull_out/inputs/ds6_brdc.rnx` | 广播星历，同时提供电离层系数 |

## 生成流程

1. 读取 `navSolutions` 的 ECEF 位置，用 0.2 Hz 二阶零相位低通（`filtfilt`）去掉逐历元跳动；速度取平滑位置的时间导数，保证码相位和载波一致。
2. 按牵引剖面写一条欺骗轨迹：先加北向位移，再写成 CSV。
3. 两条轨迹各自实例化 `SignalModel`，按秒并行渲染。
4. 真实信号加噪声后量化；混合信号是「真实信号 + 缩放后的欺骗信号」再量化，两者共用同一量化增益和同一条噪声。

## 牵引剖面

四段等长，`tau = T/4`，峰值加速度 `amax = D / (2 tau^2)`：

```
0 -> +amax -> 0 -> -amax -> 0
```

前两段加速、后两段制动，牵引结束时相对速度回到 0。平均速度 `D/T`，峰值速度为平均速度的 2 倍。

## 时间线

| 时段 | 内容 |
| --- | --- |
| 0–40 s | 欺骗信号比同颗真实卫星低 6 dB，位置与真实轨迹重合 |
| 40 s | 功率阶跃到设定优势并保持；位置仍重合 |
| 40–50 s | 高功率对齐，建立码相位锁定 |
| 50 s 起，持续 `D/v` | 向北牵引到目标距离 |
| 其后 50 s | 保持该北向误差 |

## 输出格式

复数基带，I/Q 交织 int16，小端，2.5 MHz 采样，中频 0。每个 `.bin` 配一个同名 `.txt` 说明：量化增益、峰值余量、功率时间线、牵引轨迹核对。

## 用法

```bash
# 共用真实中频 + 多组牵引
python generators/generate_series.py
python generators/generate_series.py --no-clean --only v30_0dB_1000m

# 把共用真实中频补齐到整段解算时长
python generators/generate_full_clean.py

# 单组与慢牵引
python generators/generate_v30_3dB.py
python generators/generate_slow_cases.py
```

`generate_series.py --no-clean` 只重写混合文件，不改动已生成的共用真实中频，适合后续加新的牵引场景。

## 参数

| 参数 | 值 |
| --- | --- |
| 采样率 / 中频 | 2.5 MHz / 0 |
| 卫星 | PRN 3, 6, 9, 14, 15, 18, 21, 22, 27, 29 |
| 天顶载噪比 | 45 dB-Hz |
| 噪声种子 | 20261021 |
| 量化余量 | 10 dB |
| 共用真实中频增益 | 23.058725 |

## 说明

- 所有中频文件都很大（每 100 s 约 1 GB），仓库只放代码，`.bin` 与 `.mat` 已在 `.gitignore` 中排除。
- 生成脚本里的 `ROOT` 是绝对路径，换机器需要改。共用真实信号的路径是 `if_data/clean/clean.bin`。
- 混合文件里的真实部分与 `clean.bin` 对应时段逐样本相等，只是叠加了欺骗信号，便于单独比对。
