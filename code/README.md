# 程序与数据说明

本目录为「一种改进暗通道先验的雾天图像分区自适应去雾方法」专利实施例的全部程序源码与数据整理脚本。

## 一、目录结构

```
code/
├── dehaze/                  # 算法核心包
│   ├── __init__.py
│   ├── dcp.py               # 原始暗通道先验（DCP）基线实现（最接近现有技术）
│   ├── improved.py          # 本发明改进算法：多特征天空识别 + 雾浓度门控分区补偿
│   ├── postadjust.py        # 对照方法：事后亮度调整版（模拟现有技术思路）
│   └── utils.py             # 数据集配对扫描、PSNR/SSIM 指标、安全图像读取、可视化工具
├── explog.py                # 实验运行日志模块：时间戳目录归档 + experiments.log 参数/结果追加记录
├── run_experiment.py        # 主实验：DCP vs 本发明，逐图指标与平均汇总（多进程+分辨率统一）
├── run_ablation.py          # 消融实验（4方法对照）与 t0s 敏感性实验（多进程）
├── run_data_stats.py        # 数据集统计（图像对、尺寸、亮度、饱和度、天空占比）
├── scan_best_example.py     # 按天空掩码质量优选专利示例图
├── make_examples.py         # 生成专利附图2/3/4的中间结果与效果对比图
├── generate_figures.py      # 生成专利附图1（流程图）、5（柱状图）、6（敏感性曲线）
├── results/                 # 实验产出：顶层聚合csv + experiments.log + runs/逐次运行归档
└── requirements.txt         # 依赖清单
```

## 二、实验环境

- 操作系统：Windows 11
- Python 3.12
- 依赖：opencv-python 4.10.0、numpy 2.5.2、scikit-image 0.26.0、matplotlib 3.10、Pillow

安装依赖：

```bash
pip install -r requirements.txt
```

## 三、数据来源（全部为公开真实配对数据集）

| 数据集 | 内容 | 官方下载地址 |
|---|---|---|
| O-HAZE | 45 对室外真实场景有雾/无雾图像（雾机物理生成、真实相机拍摄） | https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/O-HAZE.zip |
| I-HAZE | 30 对室内真实场景有雾/无雾图像 | https://data.vision.ee.ethz.ch/cvl/ntire18/i-haze/I-HAZE.zip |
| Dense-Haze | 55 对稠密均匀雾真实场景图像 | https://data.vision.ee.ethz.ch/cvl/ntire19//dense-haze/files/Dense_Haze_NTIRE19.zip |

引用：
- Ancuti C O, Ancuti C, Timofte R, et al. O-HAZE: A Dehazing Benchmark with Real Hazy and Haze-Free Outdoor Images. CVPR Workshops (NTIRE), 2018.
- Ancuti C O, Ancuti C, Timofte R, et al. I-HAZE: A Dehazing Benchmark with Real Hazy and Haze-Free Indoor Images. ACIVS, 2018.
- Ancuti C O, Ancuti C, Timofte R, et al. Dense-Haze: A Benchmark for Image Dehazing with Dense-Haze and Haze-Free Images. ICIP, 2019.

## 四、运行步骤

1. 解压数据集到 `data/` 目录（保持 `hazy/` 与 `GT/` 子目录结构）：

```bash
python -c "import zipfile; zipfile.ZipFile('data/O-HAZE.zip').extractall('data/O-HAZE')"
```

2. 数据集统计（表1，主实验外的独立数据整理步骤）：

```bash
python run_data_stats.py --dataset_root "data/O-HAZE/# O-HAZY NTIRE 2018" --dataset_name O-HAZE --output_dir results
python run_data_stats.py --dataset_root "data/I-HAZE/# I-HAZY NTIRE 2018" --dataset_name I-HAZE --output_dir results
python run_data_stats.py --dataset_root "data/Dense-Haze" --dataset_name Dense-Haze --output_dir results
```

3. 主实验（DCP vs 本发明，逐图指标 + 平均汇总；评测分辨率统一为最长边1600，多进程并行）：

```bash
python run_experiment.py --dataset_root "data/O-HAZE/# O-HAZY NTIRE 2018" --dataset_name O-HAZE --workers 4 --output_dir results
```

4. 消融与敏感性实验（表3-5、图6；--workers 并行加速）：

```bash
python run_ablation.py --dataset_root "data/O-HAZE/# O-HAZY NTIRE 2018" --dataset_name O-HAZE --mode methods --workers 4 --output_dir results
python run_ablation.py --dataset_root "data/O-HAZE/# O-HAZY NTIRE 2018" --dataset_name O-HAZE --mode sensitivity --workers 4 --output_dir results
```

5. 生成专利附图：

```bash
# 图2/图3示例图先用 scan_best_example.py 按掩码质量优选（本实施例选定02号）
python scan_best_example.py
python make_examples.py --dataset_root "data/O-HAZE/# O-HAZY NTIRE 2018" --example_num 02_outdoor_hazy
python generate_figures.py --fig all --results_dir results --datasets O-HAZE,I-HAZE,Dense-Haze
```

全部结果输出至 `code/results/`，附图输出至 `patent/figures/`。

说明：为兼容 Windows 中文与特殊字符路径，图像读取统一采用 `dehaze.utils.imread_safe`（np.fromfile + cv2.imdecode），不直接调用 cv2.imread 的绝对路径方式。

## 四点五、数据存储与运行管理规范

实验脚本全部接入 `explog.py` 运行日志模块，执行以下规范：

1. **时间戳目录归档**：每次运行自动创建 `results/runs/<时间戳>_<脚本名>_<数据集>/` 目录，本次全部产出（逐图csv、汇总csv、summary.json）归档其中，文件名保留脚本与数据集关键字，历次运行互不覆盖、可按目录名直接定位；

2. **运行日志**：`results/experiments.log` 以追加方式记录每次运行的参数配置（param 行）与结果摘要（result 行），多行记录以 `====` 分隔线区分，完整保留全部过往记录——报告中的任何表格与图形均可在此溯源到具体一次运行与参数；

3. **存储类型精简**：图像以 uint8 存储与传输，仅计算阶段临时转 double，计算后量化回 uint8；

4. **标签单通道存储**：天空掩码以单通道 PNG（0/255）存储（`*_mask_1ch.png`），融合得分图以 uint8 量化 PNG 存储（`*_score_u8.png`），相对三通道存储占用约降 2/3；

5. **顶层聚合**：`results/` 顶层始终保持一套固定名聚合 csv（供报告生成脚本读取最新一次结果）。

查看某次运行：

```bash
# 查看全部运行历史（参数+结果）
type results\experiments.log
# 定位某次主实验的逐图明细
dir results\runs\*_run_experiment_O-HAZE
```

## 五、算法说明

本发明算法实现于 `dehaze/improved.py`，主入口为 `dehaze_improved()`，包含六个步骤：
S1 图像读取预处理；S2 暗通道与大气光估计；S3 初始透射率估计（暗通道先验）；
S4 多特征融合天空识别（`multifeature_sky_mask`：HSV亮度+低饱和度+Sobel梯度平坦度加权融合、Otsu自适应分割、形态学与连通域面积/亮度双重校验）；
S5 雾浓度自适应门控与分区差异化透射率补偿（`partition_transmission_compensation`：以全图初始透射率均值 μ 线性调节天空补偿下限 t0s_eff = t0g + (t0s−t0g)·min(1, μ/μ_ref)，天空/非天空区域分别施加差异化下限并经软掩码平滑融合）；
S6 导向滤波精修与大气散射模型反解。

全部算子为确定性传统图像处理运算，无训练参数，结果可完全复现。

## 六、实验结果摘要（详见 course 报告表3-5）

| 数据集 | 原始DCP PSNR/SSIM | 本发明 PSNR/SSIM | ΔPSNR | ΔSSIM |
|---|---|---|---|---|
| O-HAZE（45对，室外） | 16.01 / 0.6184 | 16.25 / 0.6368 | +0.24 | +0.018 |
| I-HAZE（30对，室内） | 12.47 / 0.5915 | 14.64 / 0.6670 | +2.17 | +0.076 |
| Dense-Haze（55对，稠密雾） | 12.21 / 0.3974 | 11.93 / 0.4239 | -0.28 | +0.027 |

消融验证：仅识别不补偿版本与原始DCP持平（16.01），性能增益来源于分区补偿环节；事后亮度调整版 SSIM 低于本发明，验证前置补偿的结构保持优势。Dense-Haze 为稠密雾边界场景，雾浓度自适应门控将固定下限方案的 0.93dB 退化收窄至 0.28dB。