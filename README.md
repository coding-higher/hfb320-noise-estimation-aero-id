# HFB-320 气动系数辨识复现项目

## 简介

本项目是对论文《基于噪声特性估计的气动系数辨识方法》的复现实现，基于 **HFB-320** 飞行试验数据，完整覆盖了纵向气动导数辨识工作流。论文未提供开源代码，本仓库根据文中描述的方法，使用 HFB-320 数据集独立实现了该辨识流程，旨在为相关研究提供一个清晰、可运行的参考实现。

## 复现论文

**中文引用**  
汪清, 郑凤麒, 丁娣, 岳茜. 基于噪声特性估计的气动系数辨识方法[J]. 航空学报, 2025, 46(7): 130920.

**English Citation**  
Qing WANG, Fengqi ZHENG, Di DING, Xi YUE. Aerodynamic coefficient identification method based on noise statistics estimation[J]. Acta Aeronautica et Astronautica Sinica, 2025, 46(7): 130920.

## 项目文件说明

- `论文markdown原作.md`：用于对照实现的精简版论文原文。
- `data/hfb320_1_10_withHeader.asc`：原始 HFB-320 飞行数据文件。
- `configs/config_hfb320_paper_reproduction.yaml`：与论文对齐的数据和模型配置。
- `configs/ukf_params_hfb320_paper_reproduction_200.yaml`：默认的 200 次迭代 SRUKF/URTSS 求解器配置。
- `preprocess.py`：将原始数据预处理到论文复现工作目录。
- `train.py`：执行 SRUKF 前向传播、URTSS 平滑以及迭代更新 `x0/P0/Q/R`。
- `evaluate.py`：评估状态和系数重构，包括公式 (69) 的对比。
- `fit_hfb320_aero_derivatives.py`：执行公式 (70) 的气动导数回归，并生成表 4 对比结果。
- `run_hfb320_paper_reproduction.py`：一键运行完整复现流程的脚本。
- `models/` 和 `utils/`：上述脚本所需的共享实现模块。
- `data/processed/paper_reproduction_hfb320/`：当前主要的复现输出目录。

## 推荐运行方式

在项目根目录下运行完整流程：

```bash
python run_hfb320_paper_reproduction.py
```

该命令使用以下配置文件：
- `configs/config_hfb320_paper_reproduction.yaml`
- `configs/ukf_params_hfb320_paper_reproduction_200.yaml`

### 分步运行方式
如需手动执行每个阶段：

```bash
python preprocess.py --config configs/config_hfb320_paper_reproduction.yaml
python train.py --data-config configs/config_hfb320_paper_reproduction.yaml --ukf-config configs/ukf_params_hfb320_paper_reproduction_200.yaml --output-dir data/processed/paper_reproduction_hfb320
python evaluate.py --data-config configs/config_hfb320_paper_reproduction.yaml --ukf-config configs/ukf_params_hfb320_paper_reproduction_200.yaml --input-dir data/processed/paper_reproduction_hfb320
python fit_hfb320_aero_derivatives.py --data-config configs/config_hfb320_paper_reproduction.yaml --input-dir data/processed/paper_reproduction_hfb320
```

## 关键输出文件

流程运行结束后，主要可查看以下文件：

- `data/processed/paper_reproduction_hfb320/training_setup.json`
- `data/processed/paper_reproduction_hfb320/evaluation_summary.json`
- `data/processed/paper_reproduction_hfb320/table4_aero_parameter_estimates.json`
- `data/processed/paper_reproduction_hfb320/figure13_paper_style.png`
- `data/processed/paper_reproduction_hfb320/paper_reproduction_manifest.json`

## 复现状态与已知局限

- CA（轴向力系数）和 CN（法向力系数）的复现质量良好，与论文结果高度吻合。
- 六个论文式观测通道的状态重构效果出色。
- CM（俯仰力矩系数），尤其是动导数 Cmq，仍与论文存在偏差，是目前主要未解决的差距，可能需要进一步调试初始参数或优化策略。

## 免责声明

- 本仓库是论文《基于噪声特性估计的气动系数辨识方法》的**非官方复现**，与论文作者无关。
- 代码仅用于学术研究、学习和复现验证目的，不保证结果完全符合论文精度，不作为任何工程或商业应用的依据。
- 使用者需自行判断代码与数据的适用性，作者不对使用本项目导致的任何后果承担责任。

## 致谢

感谢论文作者公开了详实的方法描述，为气动参数辨识研究提供了新的思路。本项目仅作为学术复现与学习用途，如有问题欢迎通过 Issue 交流。