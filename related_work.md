# 图像复原查找表的存储与推理优化：相关工作综述

同一组查找表（LUT）用于不同分辨率的图像时，表的容量固定，临时特征却随像素数增加。已有工作通过压缩表项减小模型体积，通过融合算子减少中间结果的读写，或将图像分块以限制同时驻留在内存中的特征量。

## 1　感受野扩展与查找表压缩

ShiftLUT 以可学习逐通道空间位移扩大感受野，将高位和低位信息交给不同深度的分支处理，并根据各子表的插值误差选择采样步长。这样，同一模型中插值误差较小的子表可以保留更少的节点〔[1](https://doi.org/10.1109/cvpr54509.2026.02795)〕。

MuLUT 用并行互补索引、级联重索引与通道索引组织多张表协作，使总表容量随索引容量线性增长。TinyLUT 采用可分离映射，使表容量随卷积核尺寸的增长由指数级降至线性，并通过动态离散化进一步压缩量化尺度〔[2](https://doi.org/10.1109/tpami.2024.3401048)，[3](https://doi.org/10.52202/079017-2709)〕。

## 2　网络结构与算子执行中的融合

Shift 用位移替代空间卷积，再把位移与逐点卷积组合为端到端可训练的模块。位移只改变读取位置，不引入可训练参数，也不需要浮点运算；逐点卷积负责混合不同通道的信息〔[4](https://doi.org/10.1109/cvpr.2018.00951)〕。

与 Shift 改变网络结构的做法不同，Qararyah 等保留逐通道卷积与逐点卷积的计算，通过融合 GPU 内核减少中间结果的读写。FusePlanner 结合设备特性，估计分开执行与融合执行的访存量，据此选择要融合的卷积层和内核参数〔[5](https://doi.org/10.1145/3677333.3678153)，[4](https://doi.org/10.1109/cvpr.2018.00951)〕。

## 3　分块推理中的边界与重复计算

USR-LUT 以查表计算单元和数据映射支持不同核尺寸的卷积与反卷积，并用分块计算减少片上存储需求和外部访存。Zhuang 等则按感受野划分输入，在卷积网络前段逐块计算，再将各块的特征拼接后送入后段。前段可以只保留当前块的中间结果，代价是相邻块重叠处的重复计算〔[6](https://doi.org/10.1109/iscas58744.2024.10558295)，[7](https://doi.org/10.1561/116.00000015)〕。

Majurski 和 Bajcsy 关注大图分割中块间接缝的数值误差。他们按网络感受野半宽向外扩展输入块，以去除边带后的有效块尺寸为滑动步长，使输入相互重叠而输出恰好拼接。与 Zhuang 等侧重压低峰值内存不同，这项工作把分块输出与整图输出是否一致作为选择边带宽度的依据〔[8](https://doi.org/10.6028/jres.126.009)，[7](https://doi.org/10.1561/116.00000015)〕。

## 4　带位移查表的边界问题

块间接缝可以从相邻块取得真实像素，整幅图像的边缘则依赖模型的填充规则。若移位后的中心落在图外而某个邻居落在图内，先限制中心坐标再选邻居，与先合并偏移再限制坐标，可能读到不同像素。当各通道的位移方向和幅度不同时，还需判断上下两侧各要保留多少行，才能在给定缓存容量下保持整图推理的结果并减少重复计算。

## 参考文献

1. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://doi.org/10.1109/cvpr54509.2026.02795). 2026. [P1](https://openalex.org/W7133326175)
2. [Toward DNN of LUTs: Learning Efficient Image Restoration With Multiple Look-Up Tables](https://doi.org/10.1109/tpami.2024.3401048). 2024. [P4](https://openalex.org/W4396909911)
3. [TinyLUT: Tiny Look-Up Table for Efficient Image Restoration at the Edge](https://doi.org/10.52202/079017-2709). 2024. [P3](https://openalex.org/W4415796709)
4. [Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions](https://doi.org/10.1109/cvpr.2018.00951). 2018. [P63](https://openalex.org/W2963844898)
5. [Fusing Depthwise and Pointwise Convolutions for Efficient Inference on GPUs](https://doi.org/10.1145/3677333.3678153). 2024. [P15](https://openalex.org/W4401454756)
6. [USR-LUT: A High-Efficient Universal Super Resolution Accelerator with Lookup Table](https://doi.org/10.1109/iscas58744.2024.10558295). 2024. [P14](https://openalex.org/W4400232220)
7. [Convolutional Neural Networks Inference Memory Optimization with Receptive Field-Based Input Tiling](https://doi.org/10.1561/116.00000015). 2023. [P32](https://openalex.org/W4317209755)
8. [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). 2021. [P29](https://openalex.org/W3166115647)

## 检索方法

2026 年 12 月 21 日，文献检索 Agent 以 ShiftLUT 为起点，在 OpenAlex 执行 27 次检索请求。三个初始分支各设一条对照查询，其余检索词由 DeepSeek Flash 提出。按 DOI 或作品编号去重后得到 82 条记录，其中 30 条具备 DOI 和摘要，并通过关键词初筛。Agent 调用 DeepSeek Flash 根据题名和摘要生成、复核综述。定稿对照论文校订了方法描述与比较。正文引用 8 篇论文，参考文献中的 P 编号对应检索记录中的原始题录。

| 节点 | 父节点 | 操作 | 实际检索词 | 新增候选 | 得分 |
|---|---|---|---|---:|---:|
| N0 | — | seed | ShiftLUT | 1 | 5 |
| N1 | N0 | draft | look-up table image restoration；image restoration lookup table；efficient lookup table super-resolution | 8 | 8 |
| N2 | N0 | draft | depthwise pointwise fusion；channel shift convolution；spatial shift operator | 6 | 10 |
| N3 | N0 | draft | tile-based inference；tiled inference boundary artifact；exact tiled convolution | 7 | 6 |
| N4 | N2 | improve | fused depthwise convolution；shifted window convolution | 0 | 0 |
| N5 | N4 | debug | learned spatial shift；shift-invariant convolution indexing | 1 | 3 |
| N6 | N1 | improve | spatial shift convolution indexing；shift kernel fusion indexing | 5 | 10 |
| N7 | N6 | improve | shift operator indexing convolution；depthwise pointwise kernel fusion | 2 | 6 |

得分仅用于安排补查次序。每个新增候选所覆盖的主题取并集，每类计 2 分，再加新增候选篇数（最多 4 分）。同分时先扩展较早建立的分支；没有新增候选时优先改写一次查询。

[检索程序与复放](agent/SKILL.md) · [分支、题录与调用记录](agent/trace.json) · [模型输出](agent/response.json) · [文字校订](agent/copyedits.json) · [实验报告](report.md)
