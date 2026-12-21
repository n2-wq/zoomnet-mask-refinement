# ZoomNet 伪装目标掩膜细化：代码、结果与预测图

本仓库是论文《Refining camouflaged object masks using scale disagreement and directional weighting of two crop predictions》的公开研究材料，包含代码、冻结配置、逐图结果、表格、曲线数据和预测图。原始 ResNet-50 ZoomNet 权重与原始图像数据集不在本仓库中，获取方法见“权重与数据来源”。英文说明见 [README_EN.md](README_EN.md)。

四组预测与论文表 3 对应：

| 目录 | 配置 | 系数 |
|---|---|---:|
| baseline | 原始 ZoomNet | — |
| A | 图像特定裁剪 | 0.50 |
| B | 方向加权 | 0.50 |
| AB | 先裁剪再加权 | 0.75 |

## 仓库内容

| 内容 | 位置 |
|---|---|
| 代码、冻结配置、图像清单 | [code/](code/)，见 [code/README.md](code/README.md) |
| 逐图结果与配对区间 | [code/results/](code/results/) |
| 表 3 至表 6 的复算数据 | [results/tables/](results/tables/)、[results/timing_per_image.csv](results/timing_per_image.csv) |
| 扩展结果工作簿 | [results/Experiments.xlsx](results/Experiments.xlsx) |
| 阈值曲线 | [results/curves/](results/curves/) |
| 补充探索结果 | [results/exploratory/](results/exploratory/) |
| 预测图（CAMO 250 幅、CHAMELEON 76 幅，各 4 组） | [predictions/](predictions/) |
| 冒烟测试合成图 | [demo/smoke_input.png](demo/smoke_input.png) |

## 1 快速开始（Windows CPU 单图）

以下命令在 PowerShell 中从仓库根目录执行（Python 3.13）。权重未随仓库分发，`download.py` 会从原作者发布页下载并校验权重。

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements-cpu.txt
& $python code/download.py --data-root weights --weights
& $python predict.py --input demo/smoke_input.png --out run_one --device cpu
```

`demo/smoke_input.png` 是仅用于检查推理流程的合成图。组合方法输出为 `run_one/AB/smoke_input.png`。可以把输入换成任意本地 RGB 照片或只含输入照片的目录；输出目录应位于输入目录之外，每次使用新目录。

## 2 离线核对

在同一个 PowerShell 会话中继续执行：

```powershell
& $python check_files.py
& $python code/verify_results.py
& $python code/paper_tables.py
```

第一条按清单核对仓库文件；后两条核对逐图结果，并用存档分数和计时复算表 3 至表 6。以上检查不需要下载完整数据集，也不会重新测量显卡耗时。完整评测和 Linux GPU 环境的命令见 [README_EN.md](README_EN.md) 与 [code/README.md](code/README.md)。

## 3 权重与数据来源

- 原始权重：[ZoomNet v0.0.1 release](https://github.com/lartpang/ZoomNet/releases/tag/v0.0.1)。`code/download.py --data-root weights --weights` 可下载并校验 SHA-256。
- 图像与标注：固定数据快照 [cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod/tree/c4e97371fa835cd0a778ba67c071f24ca5deaf11)。
- 上游代码：<https://github.com/lartpang/ZoomNet/tree/d21a3fc2d89db9cac7e87f4a3011768905c58e8d>，相关文件保留 [MIT 许可](code/vendor/ZoomNet/LICENSE)。

原始权重、原始图像与标注的再分发条件由原作者和数据集提供方决定，本仓库不分发这些文件。预测图与结果用于支持论文复现，其使用仍应遵守相应数据集条款。
