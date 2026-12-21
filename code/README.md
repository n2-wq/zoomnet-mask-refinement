# ZoomNet 伪装目标分割精度实验代码

本包以作者发布的 ResNet-50 ZoomNet 权重为基础，提供原模型及两种精度改动的可执行推理、20 项小实验的重算和正式比较。原始权重未随本公开仓库再分发；首次运行请按第 1 节命令从原作者发布页下载，或用 `--weights` 指定本地权重路径。完整图像、掩膜和作者参考预测通过固定版本的公开资源获取。包内固定实验配置位于 `config/`，内部草稿与筛选过程的临时输出不参与运行。

## 1　环境、数据与权重

在本仓库的 code 目录中执行下列 Linux 命令。服务器实测 Python 3.12.3、PyTorch 2.8.0+cu128、torchvision 0.23.0、timm 0.4.12。推荐在独立的 Linux GPU 环境安装依赖并查看实际 CUDA 可用性。CUDA 12.8 的 PyTorch 可以从下方索引安装。主评分使用 PySODMetrics 1.6.2，论文版 1.2.4 单独装入本目录，避免两者混用。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps --target paper_metric_env -r requirements-paper-metric.txt
python -c 'import torch, cv2, timm; print(torch.cuda.is_available(), cv2.__version__, timm.__version__)'
```

通过 `--data-root` 指定独立的资源目录。同目录允许复用已经核验的文件，现有同名文件内容有误时会报错。单图推理仅需要权重，全部复核需要对应划分的 RGB 图和 GT。作者代码固定在 `d21a3fc2d89db9cac7e87f4a3011768905c58e8d`，必要的推理模块、原作者评估包装器和许可证保存在 `vendor/ZoomNet/`。权重和原预测取自作者 v0.0.1；数据镜像固定在 `c4e97371fa835cd0a778ba67c071f24ca5deaf11`，每个文件按原始 SHA-256 验证。[ZoomNet 作者发行版](https://github.com/lartpang/ZoomNet/releases/tag/v0.0.1)；[数据集快照](https://huggingface.co/datasets/cod-tdq/cod/tree/c4e97371fa835cd0a778ba67c071f24ca5deaf11)

```bash
DATA=../resources
CKPT="../weights/cod_zoomnet_r50_bs8_e40_2022-03-04.pth"
# 运行开发、确认和正式评估前获取相应文件
python download.py --data-root "$DATA" --reference-maps --split fit dev confirm camo_formal
```

如未携带 weights 目录，可执行 `python download.py --data-root ../weights --weights` 从作者发布页获取权重。权重应为 130135900 字节，SHA-256 为 `855cfe9fedc5bd64cdf75863f835b76d0cac53ec96cc14ed5522b4ee90cccb58`。原作者参考图 ZIP 的 SHA-256 为 `5bd67fac5dff90c78313193c85f13c4672c72f225773539ef37103d7b127be0c`。输入目录允许使用已有服务器数据；根目录下应能找到清单记录的 `Dataset/...` 相对路径。下载器只获取明确指定的权重、参考图和清单列出的文件。

## 2　单图与目录推理

```bash
python infer.py --weights "$CKPT" --input "$DATA/Dataset/TestDataset/CAMO/Imgs/camourflage_00012.jpg" --out results_one
python infer.py --weights "$CKPT" --input "$DATA/Dataset/TestDataset/CAMO/Imgs" --out results_folder
```

默认生成 `baseline/`、`A/`、`B/` 和 `AB/` 四个目录，保留输入目录的相对子路径。每张输出与输入原始高宽一致，为 0–255 的 8 位单通道前景概率图。原图以 OpenCV 读取为 RGB，经指定均值与标准差处理。多尺度网络在 384 像素标准尺度下计算，概率先双线性回原尺寸，再乘 255 截断转整数；量化前没有额外逐图拉伸。重复使用同一输出目录会更新同名预测，独立验证请另设输出目录。

A 从深浅层四个尺度干预预测取得当前图修正上限的经验分布，按原模型预测的二元歧义顺序分配上限。B 依据修正方向取两裁剪中更保守的前景或背景支持，平滑后调制更新。AB 先限幅、后乘方向支持。原始预测保留 float32，其余干预和局部视图按研究流程经过 uint16 定点舍入后恢复 float32。这一步会影响少数最终 PNG 像素，因此也保留在可执行入口中。具体先例及对照边界见 `references/`。

`--mode controls` 一次生成冻结方案和直接机制对照，共 14 组。`--mode candidates` 生成基线、G01–G10 和 L01–L10 及各自直接对照，共 41 组。`--device cuda` 是服务器实测硬件。也可显式传 torch 设备名称；其他设备产生的数值须自行核对。

## 3　复核候选、消融及完整比较

`config/roster.json` 含 128 张拟合、96 张开发、120 张确认及 250 张 CAMO 正式测试原图，文件 SHA-256 为 `1c3e06a0c02f1a8933eb6f4f5ea6e4aff56e7af6a4dcea9ddaf23a4f590129b9`。拟合子集来自原权重训练来源，仅用于确定几个离散系数；本包无从零训练原始数千万参数模型的主张。确认、开发与正式结果须分别报告。主分析沿用正式全集，另用 `config/sensitivity.json` 指明应排除的潜在上游训练图对应项，每次从清单计算保留图数。

```bash
python experiment.py --weights "$CKPT" --data-root "$DATA" --split dev --mode candidates --out dev_grid --cache replay_cache
python experiment.py --weights "$CKPT" --data-root "$DATA" --split fit --mode refit --out refit --cache replay_cache
python experiment.py --weights "$CKPT" --data-root "$DATA" --split confirm --mode controls --out confirm_results --cache replay_cache
python experiment.py --weights "$CKPT" --data-root "$DATA" --split camo_formal --mode controls --out camo_results --cache replay_cache --write-primary-maps --exclude config/sensitivity.json
```

`refit` 只在 fit 划分重估初筛系数、跨图分位数分布和冻结公式系数，输出 `fit_verification.json`。不会用新结果覆盖包内冻结配置。默认单图和评估入口读取包内固定系数。可选缓存根据原图哈希、核心源码、权重和设备区分，适用于同环境的近连续复核。实验输出要求新建目录，以免混入已有结果。

实验输出含 `per_target.csv`、`summary.csv` 及 `paired.csv`。每个模型使用同一张原图和同一指标；原图级 bootstrap 的固定种子为 761113，重复 6000 次。主比较使用加权 F，同时报告 S 和 MAE。每臂 MAE 越低越好，差值为前项减后项。只排特定原图的分析从同一逐图表派生，输出在 `sensitivity/`。

如需独立检查完整候选覆盖及成对区间：

```bash
python audit.py --root . grid --roster config/roster.json --split dev --per-target dev_grid/per_target.csv --summary dev_grid/summary.csv --coefficients config/candidate_scales.json
python audit.py --root . paired --per-target confirm_results/per_target.csv --stats confirm_results/paired.csv --expect-pair AB=A --expect-pair AB=B
```

此处路径相对于审计根目录，示例把输出放在解压目录内。审计的标准格为 96×41；控制组使用 `--models` 明列期望模型名。`audit.py` 也可验证冻结哈希映射。对于包内自校验，执行下一节的 `sha256sum`。

## 4　论文口径的九项指标与文件完整性

```bash
python paper_metrics.py --data-root "$DATA" --predictions camo_results/predictions --metrics-path paper_metric_env --reference-zip "$DATA/CVPR-2022-ZoomNet-COD.zip" --exclude config/sensitivity.json --out camo_paper_metrics.csv
sha256sum -c SHA256SUMS
```

`paper_metrics.py` 分别汇总四组本项目预测和可选作者参考 PNG，并同时输出全集与排除清单后的指标。F 和 E 的 adaptive、mean、max 分栏保存；曲线型指标先逐图聚合，再从平均曲线取均值或最大值。不得把不同版本、选择式子或不同图集合的最好指标拼为同一行。英文论文的表 3 使用 PySODMetrics 1.6.2 汇总值。执行 `python paper_tables.py` 可复核表 3 至表 6。


## 5　已验证的结果与局限

数据清单和各组数值保留原样。provenance 及 runtime_meta.json 中的源码文件名和指纹用于追溯原始实验版本。复现实验请使用本文所列入口。计时复核使用原始逐图记录，不含独立的显卡基准测试程序。

`results/development_grid/` 是 96 张开发原图的 41 臂逐图结果；`development_budgets/`、`development_local_combinations/` 保留了后续上限选择与局部组合筛选。`results/confirmation/` 是冻结后 120 张确认图；`results/CAMO/` 与 `CAMO_sensitivity/` 是 250 张、238 张对应结果，各自包含逐图记录、均值和成对区间。复算包内表的命令如下。

```bash
python verify_results.py
python experiment.py --weights "$CKPT" --data-root "$DATA" --split confirm --mode directional --out extra_directional --cache replay_cache
```

正式 CAMO 250 的原作者版本评估器结果显示，基线加权 F 为 0.75224138、A 为 0.75541263、B 为 0.75711366、AB 为 0.75822528。组合相对基线提高 0.5984 个百分点，S 提高 0.4934 个百分点、MAE 下降 0.0802 个百分点。AB 在全量的 S 低于 A 和 B 各自的 S。120 张确认图上，A 的加权 F 与只按原生歧义限幅的对照近乎持平，AB 的加权 F 低于一种无方向的裁剪一致度对照。探索性方向分解结果另列 `exploratory_directional_*`，不作为另一轮独立验证。正式九项指标全集和敏感性结果见 `results/official_all_metrics.csv`，各原图的三项主要指标及其对照均可在相应目录内定位。除试验锁定配置所测试的任务、模型和数据外，迁移效果仍待验证。

外部基准 CHAMELEON 含 76 张。依据训练来源核查保守排除 56 张后，20 张组成敏感性分析。CHAMELEON 的 76 张和 20 张逐图表、分组原图级配对区间及作者参考图结果，分别保存在 `results/CHAMELEON/`、`results/CHAMELEON_sensitivity/`。来源审计与被排除图号见 `references/chameleon_source_overlap.json`。外部数据中有两图的发布图像尺寸与掩膜尺寸不同；运行清单保留两种尺寸，按论文评估流程把完整概率面直接插值到对应的标签尺寸。部署单图预测默认输出原始 RGB 尺寸。

```bash
python download.py --data-root "$DATA" --split chameleon
python experiment.py --weights "$CKPT" --data-root "$DATA" --roster config/chameleon_roster.json --split chameleon --mode primary --out chameleon_results --write-primary-maps --exclude config/chameleon_sensitivity.json
```

单次输出 AB 的实测延迟中位数为 192.08 ms，基线为 54.96 ms；独立推理入口一次输出基线、A、B、AB 四组为 295.81 ms。实验使用 RTX 4090、FP32、batch size 1。更多计时设置、输入编号和逐阶段记录见 `results/runtime_*`。模型以更多推理计算换取上述精度。四组主要预测跳过仅 20 候选筛选所需的额外翻转和宽视野整网前向；经验证输出与冻结全路径逐像素相同。
