# 图像复原查找表的访存开销与边界等价性

同一组查找表用于不同分辨率的图像时，表的容量固定，临时特征却随像素数增加。已有研究分别从查表结构、算子融合和分块推理入手，减少存储与访存开销。

## 1　查找表常驻存储与临时特征

ShiftLUT 以可学习逐通道空间位移扩大感受野，将高位和低位信息交给不同深度的分支处理，并根据各子表的插值误差选择采样步长。由此减少的是部署时保存的节点数。推理时还需为逐层生成的特征图分配空间〔[1](https://doi.org/10.1109/cvpr54509.2026.02795)〕。

MuLUT 用并行互补索引、级联重索引与通道索引组织多张表协作，使总表项随索引容量线性增长。TinyLUT 用可分离映射把单表存储由随核尺寸指数增长转为线性，再用动态离散化压缩量化尺度。两者均约束常驻表项数〔[2](https://doi.org/10.1109/tpami.2024.3401048)，[3](https://doi.org/10.52202/079017-2709)〕。

## 2　网络结构与算子执行中的融合

Shift 用无参数无浮点运算的位移替代空间卷积，再把位移与逐点卷积组合为端到端可训练模块，以超参数权衡精度与效率。位移改变邻域读取位置，逐点卷积完成通道混合，组合发生在网络结构层〔[4](https://doi.org/10.1109/cvpr.2018.00951)〕。

FusePlanner 与融合卷积模块把深度卷积和逐点卷积在图形处理器上合并执行，用成本模型估计内存访问并选择融合参数，避免写回中间量。该融合发生在执行层，与网络结构层的组合分工不同〔[5](https://doi.org/10.1145/3677333.3678153)，[4](https://doi.org/10.1109/cvpr.2018.00951)〕。

## 3　分块推理中的边界与重复计算

USR-LUT 以查表计算单元和数据映射支持不同核尺寸的卷积与反卷积，并用分块计算降低存储资源与外部访存。在卷积网络中，按感受野划分输入块后，前几层只需保留当前块的特征。相邻块的覆盖区越大，重复计算的代价越高〔[6](https://doi.org/10.1109/iscas58744.2024.10558295)，[7](https://doi.org/10.1561/116.00000015)〕。

在大图分割中，可按感受野半宽向外扩展输入块，只拼接各块内部的有效输出。块与块之间的重叠边带保留了真实邻域；整幅图像外缘缺少真实像素，仍须遵循原网络的边界规则〔[8](https://doi.org/10.6028/jres.126.009)，[7](https://doi.org/10.1561/116.00000015)〕。

## 研究假设与判别实验

若移位后的中心落在图外而某个邻居落在图内，先截断中心再截断邻居，与先相加偏移再限制坐标，可能读到不同像素。复制边界由此在输出中留下可定位的差异。

固定查表与权重，在同一批输入上逐像素对照原路径、单次限制与两次限制的整数输出，定位边界错误并记录峰值显存。在相同缓存行数下，比较对称边带与按方向回推的边带各需计算多少行特征，并在拼接处逐值核对整图输出。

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

2026-12-21，检索程序访问 OpenAlex，按 DOI 或作品编号去重后得到 82 条记录，其中 30 条有 DOI、摘要并通过主题筛选。以论文简称为起点，三个初始分支各设一条对照查询。DeepSeek Flash 提出其余检索词并依据题名和摘要起草、复核综述。正文引用 8 条记录。P 编号可在检索记录中追溯。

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
