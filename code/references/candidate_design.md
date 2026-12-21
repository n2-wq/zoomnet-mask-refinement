# ZoomNet 伪装目标分割精度候选的文献与机制对照

本表对应 `candidates.py`、`features.py`、`experiment.py`。依据为已发表论文与实际推理代码。20 行代表 20 个待检验公式，文献条目给出启发来源，同一篇论文可支持多行。它们既不是 20 篇整模型的复现，也不自动构成 20 项原创贡献。此记录按现有代码事后对照文献，不充当候选选择前的预注册。

## 实际接入位置与比较口径

原模型为 Pang 等 CVPR 2022 的 ZoomNet。它本身已含 1.5、1.0、0.5 倍输入、尺度整合单元 SIU、层级混合解码器 HMU 及不确定性正则 UAL。作者后续 ZoomNeXt 已采用多头聚合。提出新的跨尺度权重或置信度时，须明确说明输入证据、选择规则和可辨识的新行为。[ZoomNet 原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Pang_Zoom_in_and_Out_A_Mixed-Scale_Triplet_Network_for_Camouflaged_CVPR_2022_paper.pdf)；[ZoomNeXt，IEEE TPAMI 2024](https://pubmed.ncbi.nlm.nih.gov/38905087/)

全图候选 G 在 384×384 概率域叠加调整。基础预测 p 由原 SIU 和解码器得到。外部预测为翻转还原与反射填边后回投的宽视野。四张内部探测图使用同一网络，在深层三级或浅层两级，以 55% 原融合特征加 45% 大／小尺度分支特征重新解码。局部候选 L 以 p 提取至多三个主要预测分量的联合框，以两档外扩边距裁剪原图（最少 16 像素），使用同一冻结网络重编码，回投到原预测坐标。每个窗口边缘以 16 像素过渡。GT 不参与产生分量、裁剪框、探测图和推理门控。全图预测与局部预测并非独立来源，均出自同一权重。

每项均将“候选调整量”与本行的“直接调整量”分别乘一个系数叠加到 p；系数在同一 fit 原图集、同一四值网格、同一代价上单独选择。表内“对照”指同一缓存资源及训练预算下的对应公式，不等于对照一定使用了候选涉及的全部证据或具有同等自由度。对照未实际利用某类输入时在下表列明；入选之后应补可使用该证据的有效对照。表内“边缘”涉及 Sobel 时均为梯度幅值，无方向向量比较。分割指标需按 ZoomNet 官方口径另跑；本表不包含性能结论。

## G01–G10 全图与分支融合

|编号|实际改动、待解决的问题|论文启发及相对先例的变化|代码中的直接对照与解释限制|
|---|---|---|---|
|G01|用大尺度深浅均值与翻转预测的一致度、小尺度深浅均值与宽视野的一致度，分别控制两视图的像素权重。检验翻转与缩放造成的局部误差。|[Attention to Scale](https://openaccess.thecvf.com/content_cvpr_2016/html/Chen_Attention_to_Scale_CVPR_2016_paper.html) 学习不同尺度的融合权重。本式在冻结模型上指定外部视图与内部尺度配对，按预测差的指数函数赋权。|两外部视图均值；直接公式没有利用内部探测图，还应比较交换配对及两个视图共享同一内部证据。|
|G02|按两外部视图二值结果的局部一致率，以及外部与内部平均图的局部一致性，衰减混合更新。希望限制孤立伪前景。|[分割预测的变换不确定性](https://pubmed.ncbi.nlm.nih.gov/31595105/) 从多种预测反映歧义。本式用两个固定邻域的软门控，无单独连通分量识别。|同样的全图及内部预测直接平均更新；可隔离成“仅标签一致／仅局部均值一致”子消融。|
|G03|以两外部视图平均图为参照，比较大／小深层探测图的低频结构，再对深层融合残差平滑，避免局部纹理主导整体外形。|[Attention to Scale](https://openaccess.thecvf.com/content_cvpr_2016/html/Chen_Attention_to_Scale_CVPR_2016_paper.html) 提供尺度选择原则；这里以外部视图低通均值作为选择参考。|同一深层探测图等权平均，使用相同低通与外部残差。|
|G04|把大／小浅层图各自减去局部均值，并以浅层梯度强弱差和原图灰度梯度选择要保留的细节。|[FEDER](https://openaccess.thecvf.com/content/CVPR2023/html/He_Camouflaged_Object_Detection_With_Feature_Decomposition_and_Edge_Reconstruction_CVPR_2023_paper.html) 对频带进行可学习分解并重建边缘。本式用固定方框滤波提取概率图高频，采用图像梯度门控。|相同细节等权平均并减同一原图预测高频；对照未利用灰度信息，可增设简单 RGB 梯度门控。|
|G05|原图、两外部视图与两个深层预测取逐像素中位数，与外部均值再平均。抑制单个尺度极端偏差。|[On Combining Classifiers](https://doi.org/10.1109/34.667881) 讨论多预测的组合规则。这里主要换用稳健统计量，属于组合候选。|相同五图算术均值，完全相同的第二步外部均值和调整系数。|
|G06|保留“应增大前景”和“应减小前景”两个方向的局部支持。对宽视野与小尺度深层图分别用高、低阈值检测前景、背景共同支持。|[SegMaR](https://openaccess.thecvf.com/content/CVPR2022/papers/Jia_Segment_Magnify_and_Reiterate_Detecting_Camouflaged_Objects_the_Hard_Way_CVPR_2022_paper.pdf) 以粗到细和放大重检恢复遗漏区域。本式在全图原坐标对已有更新按方向门控，没有复制其迭代裁剪。|同一宽视野、翻转及小尺度深层图形成的更新，去掉前／背景区域门控。|
|G07|当翻转和宽视野相对 p 的更新符号相反，仅衰减翻转项；衰减幅度由翻转变化符号与大小尺度深层差的局部积确定。检验相反修正导致的错误。|[Better Aggregation in Test-Time Augmentation](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) 研究增强融合损害原正确预测的情形。本式增加基于内部深层差异的单侧冲突处理。|翻转与宽视野等权；需用冲突位置固定衰减作为更强对照以隔离深层调节作用。|
|G08|用 4p(1−p) 型歧义函数及各视图与内部均值的差，共同产生两视图权重。旨在避开本身不确定且不获内部支持的视图。|[ZoomNet](https://openaccess.thecvf.com/content/CVPR2022/papers/Pang_Zoom_in_and_Out_A_Mixed-Scale_Triplet_Network_for_Camouflaged_CVPR_2022_paper.pdf) 已有 UAL。本式将类似歧义量用于推理融合，并引入内外预测差。4p(1−p) 不是香农熵。|两个视图算术均值；需比较仅歧义与仅内外差以分解来源。|
|G09|低频用外部均值的调整，高频分别从两个外部视图取得，以各自梯度幅值与灰度梯度幅值的接近程度赋权。|[多频带空间分解](https://www.rctn.org/bruno/public/papers/Laplacian-pyramid-Burt%2BAdelson1983.pdf) 和 [FEDER](https://openaccess.thecvf.com/content/CVPR2023/html/He_Camouflaged_Object_Detection_With_Feature_Decomposition_and_Edge_Reconstruction_CVPR_2023_paper.html) 启发频带分工。此处是一层平滑残差分解，不是小波或可学习金字塔。|两外部视图均值调整。高频等权时两式在线性滤波下等价，因此可检验幅值匹配的作用。|
|G10|用两深层图相近且原预测处于极高／极低置信的像素作锚点，令两个视图前／背景中位响应与原图对齐。低样本或锚点分离不足则回退。|[预测置信度校准](https://proceedings.mlr.press/v70/guo17a.html) 提供区分分数尺度的依据。本式为测试图内双锚点仿射归一，对齐目标来自原模型，无真实正确率校准证据。|两视图直接平均；补用同样双锚点但取消深层稳定条件，方能区分校准与锚点筛选。|
## L01–L10 局部区域与伪装边界

表中“普通局部融合”均指两裁剪概率按有效权归一，叠加其相对于 p 的调整量，按最大有效权淡化边缘。有些规则专门改变这一步。

|编号|实际改动、待解决的问题|论文启发及相对先例的变化|代码中的直接对照与解释限制|
|---|---|---|---|
|L01|两裁剪预测差异越大，越抑制普通局部更新，避免局部视野缺少语义背景时过度修正。|[SegMaR](https://openaccess.thecvf.com/content/CVPR2022/papers/Jia_Segment_Magnify_and_Reiterate_Detecting_Camouflaged_Objects_the_Hard_Way_CVPR_2022_paper.pdf) 提供区域放大重检依据；[分割 TTA 不确定性](https://pubmed.ncbi.nlm.nih.gov/31595105/) 提供跨预测分歧依据。本式仅用两档固定边距。|普通局部融合。仅在两个窗口的共同有效区，两图都包含独立裁剪的预测；另一窗口外的“共识”部分是与原图预测比较。|
|L02|采用深、浅分支都对内部尺度稳定的像素作为锚点，在每个裁剪的高有效区分别对齐前／背景响应。检验裁剪后整体分数漂移。|[模型置信度校准](https://proceedings.mlr.press/v70/guo17a.html) 与 [SegMaR](https://openaccess.thecvf.com/content/CVPR2022/papers/Jia_Segment_Magnify_and_Reiterate_Detecting_Camouflaged_Objects_the_Hard_Way_CVPR_2022_paper.pdf) 分别提供响应尺度与放大重检的来源。本式为区域间响应对齐。|普通局部融合，不校准；应另比较在裁剪内所有高／低置信位置上校准，不筛分支稳定性。|
|L03|宽裁剪提供平滑语义差，窄裁剪提供相对基础预测的高频差；由大尺度浅层预测的局部梯度幅值调制后者。|[FEDER](https://openaccess.thecvf.com/content/CVPR2023/html/He_Camouflaged_Object_Detection_With_Feature_Decomposition_and_Edge_Reconstruction_CVPR_2023_paper.html) 学习不同频带。本式把频带来源指定给不同裁剪上下文，在预测域操作。|两裁剪相对 p 的调整按各自有效权后各乘 0.5；对照未使用固定频带分工，入选后还应去掉梯度门控作对照。|
|L04|按原预测赋权估计 17×17 邻域前／背景灰度均值；裁剪修改方向与像素更接近的一侧一致时保留较大更新。|[局部区域拟合能量](https://www.imagecomputing.org/~cmli/pdf/Minimization_of_Region-Scalable_Fitting_Energy_for_Image_Segmentation.pdf) 用局部强度差刻画区域。本式用软概率估计两侧强度，只门控现有修改量；未拟合概率分布。|普通局部融合；额外应比较同样灰度均值但不区分修改方向的门控。|
|L05|取裁剪融合与 p 的 0.5 阈值二值分歧掩膜，按分歧连通块面积平滑衰减小块修改；希望减少孤立误报。|[Connected Operators](https://doi.org/10.1109/83.403422) 奠定按连通区域筛选的基础。本式是对分歧区域的软面积滤波，属于组合候选。|普通局部融合。连通块由二值分歧统一产生，连续相邻的增减可能同块；细小真目标亦可能受损。|
|L06|在边距有效权上，再按两个裁剪各自的梯度幅值与“图像／基础预测梯度幅值的较大者”匹配度，重分配裁剪贡献。|[BGNet](https://www.ijcai.org/proceedings/2022/186) 用目标相关边缘语义引导 COD。本式无边缘标注监督，考察现有双裁剪是否对图像或预测边缘有一致响应。|普通局部融合，已有同一羽化权重；应与只匹配预测梯度或只匹配图像梯度比较。|
|L07|将局部更新裁剪在可变区间内。深／浅层大小尺度改动越小，允许的局部偏移越小，避免裁剪在整体稳定区产生过修。|[预测分歧估计](https://pubmed.ncbi.nlm.nih.gov/31595105/) 与 [ZoomNet](https://openaccess.thecvf.com/content/CVPR2022/papers/Pang_Zoom_in_and_Out_A_Mixed-Scale_Triplet_Network_for_Camouflaged_CVPR_2022_paper.pdf) 启发跨尺度稳定性判断；区间上下限及线性映射为本次工程假设。|普通局部融合。应补与其平均裁剪量匹配的固定限幅和仅用 p 不确定度的限幅。|
|L08|以前景高置信原预测与宽裁剪共同支持的像素作种子，在可能前景的连通域中选择可达分量，优先采纳连通的前景扩张；收缩用双裁剪一致度另行控制。|[二值形态重建](https://doi.org/10.1109/83.217222) 已有种子／掩膜重建。这里借用连通重建保护局部新增前景，不主张形态学新算子。|普通局部融合；种子仅由 p 生成与前／背景共用同一门控可作为进一步的直接对照。|
|L09|估计高置信区域的裁剪概率中位偏差与 25 像素方窗低频偏差，从局部更新中扣除；边缘或不确定位置少扣除。旨在缓解区域内整体漂移。|[Laplacian Pyramid](https://www.rctn.org/bruno/public/papers/Laplacian-pyramid-Burt%2BAdelson1983.pdf) 提供低频／细节分工。本式是中位偏置与单层低频补偿的组合，不确保数学意义的面积守恒。|普通局部融合。应增加只扣全局偏差、只抑制低频两项，确认各部分有用。|
|L10|正向编辑按两裁剪较低前景分数、负向编辑按两裁剪较低背景支持度，求局部均值后缩放，保护两种裁剪均同意的方向。|[QuBER](https://arxiv.org/abs/2306.16132) 已显式区分边界假阳性和假阴性。本式无四分类误差网络，使用裁剪预测中更保守的一侧支持而非监督式纠错。|普通局部融合。L01 是可直接比较的方向无关的双裁剪门控；两种门控均利用同一局部预测。|

## 与发表工作的接近程度及实验量

* **基线的后续强参考。** ZoomNeXt 已在协作金字塔中做多头尺度聚合和不确定性处理；SegMaR 已用局部放大反复分割，BGNet、FEDER 已研究伪装边界。因此，普通多尺度平均、重复局部重检、边缘加权及中位数均应列作已有原则或直接比较。候选是否能成为两项独立贡献，要看同数据、同一模型调用预算下的直接对照和组合效果。[ZoomNeXt](https://pubmed.ncbi.nlm.nih.gov/38905087/)；[SegMaR](https://openaccess.thecvf.com/content/CVPR2022/papers/Jia_Segment_Magnify_and_Reiterate_Detecting_Camouflaged_Objects_the_Hard_Way_CVPR_2022_paper.pdf)；[BGNet](https://www.ijcai.org/proceedings/2022/186)；[FEDER](https://openaccess.thecvf.com/content/CVPR2023/html/He_Camouflaged_Object_Detection_With_Feature_Decomposition_and_Edge_Reconstruction_CVPR_2023_paper.html)
* **特征融合与对象边缘融合。** He Ye 等的 COS-former 在四个公开基准上评估层级特征融合与对象边缘融合。这些结构为分析特征融合与边缘信息的作用提供了参照。[COS-former](https://doi.org/10.1117/1.JEI.34.3.033030)
* **机制消融与指标口径。** 跨模态单向注入融合研究分别检验深度图来源、融合策略及网络部件。SPANet 在 CAMO、CHAMELEON、COD10K、NC4K 上采用结构度量、加权 F、增强对齐及 MAE。比较增强对齐指标时需核对采用的是均值、自适应值还是最大值。[跨模态单向注入融合](https://doi.org/10.1049/ipr2.70241) · [SPANet](https://doi.org/10.1049/cvi2.12310)
* **本项目的对照与数据独立性。** 归档记录保留 20 个候选及其直接对照。基线、A、B 和 A＋B 使用同一组原图及评测指标，入选机制另做同输入、同尺度的直接对照。报告记录与作者预训练数据的同源情况，并给出剔除同源样本后的敏感性结果。
