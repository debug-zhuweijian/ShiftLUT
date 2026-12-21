# 图像复原查找表的存储与推理优化：相关工作综述

[文献检索 Agent](agent/SKILL.md) 根据 OpenAlex 题录与摘要生成[初稿](agent/response.json)，定稿对照论文原文校订。见[检索记录](agent/trace.json)。

同一组查找表（LUT）用于不同分辨率的图像时，表容量固定。输入图像的宽和高各扩大一倍，在通道数和数据精度相同的条件下，保存一张与输入同分辨率的特征图就要占用四倍空间。分析大图推理开销时，需要区分模型的表容量、算子间的读写量和临时特征占用的峰值内存。

## 1　感受野扩展与查找表压缩

ShiftLUT 以可学习的逐通道空间位移扩大感受野，用较深的分支处理像素的高六位，用较浅的分支处理低两位。其误差有界自适应采样（EAS）对每张子表分别试算多个步长，选用插值误差低于阈值的最大步长，以减少需要保存的采样点〔[1](https://doi.org/10.1109/cvpr54509.2026.02795)〕。

MuLUT 用并行互补索引、级联重索引与通道索引组织多张表协作，使总表容量随索引容量线性增长〔[2](https://doi.org/10.1109/tpami.2024.3401048)〕。TinyLUT 将多维映射拆成多个一维映射，使表容量随邻域采样位置数线性增长，避免了多维表的指数增长，再用动态离散化减少量化级数〔[3](https://doi.org/10.52202/079017-2709)〕。MuLUT 和 TinyLUT 改变表的组织方式，EAS 则在已有映射上调整采样密度。

表容量和推理时间的变化并不同步。Zeng 等在小米 11 上用 320 × 180 的输入图像测试四倍超分辨率。[原论文表 4](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=8)显示，采用 EAS（ε = 0.4）后，表容量从 217 KB 降至 104 KB，推理时间从 81 ms 变为 84 ms；步长为 2 的均匀采样占 112 KB，推理耗时 213 ms。作者将两种采样方案的时间差归因于插值方式：EAS 把插值结果存入共享缓冲区，省去了逐像素的重复插值。

## 2　空间位移与算子融合

Wu 等提出的 Shift 用无参数、无浮点运算的位移替代空间卷积，再用逐点卷积混合通道信息。[原文第 2.1 节](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wu_Shift_A_Zero_CVPR_2018_paper.pdf#page=3)还提出一种融合实现：让后续 1 × 1 卷积直接从移位后的地址读取特征，省去单独写出移位特征图的步骤〔[4](https://doi.org/10.1109/cvpr.2018.00951)〕。

Qararyah 等保留逐通道卷积与逐点卷积的计算，用融合的 GPU 内核减少中间结果的读写。FusePlanner 根据设备特性估计两层分开执行和融合执行的访存量，再选择值得融合的层和内核参数〔[5](https://doi.org/10.1145/3677333.3678153)〕。

## 3　分块推理与精确拼接

USR-LUT 以查表计算单元和数据映射支持不同核尺寸的卷积与反卷积，用分块计算降低片上存储需求和外部访存量〔[6](https://doi.org/10.1109/iscas58744.2024.10558295)〕。在卷积网络中，Zhuang 等按感受野划分输入，先在网络前段逐块计算，再把各块特征拼接后送入后段。拼接层的选择影响同时驻留的特征量，也影响相邻块重叠区域的重复计算量〔[7](https://doi.org/10.1561/116.00000015)〕。

Majurski 和 Bajcsy 进一步分析了分块输出与整图输出一致的条件。他们根据感受野半宽估算输入块的重叠边带，再把边带宽度和有效输出块尺寸向上取整到网络下采样倍率的整数倍，按有效输出块尺寸滑动。[原文第 7 页](https://nvlpubs.nist.gov/nistpubs/jres/126/jres.126.009.pdf#page=7)以 U-Net 为例：下采样倍率为 16，理论边带为 92 像素，实际取 96 像素以保持各块的采样位置对齐〔[8](https://doi.org/10.6028/jres.126.009)〕。

## 4　方法取舍与边界条件

| 优化对象 | 代表工作 | 主要取舍 | 评价指标 |
|---|---|---|---|
| 查找表容量 | MuLUT、TinyLUT、ShiftLUT | 分解映射或加大采样步长可减少表项，但需兼顾表达能力与插值误差 | 表容量、复原质量、插值耗时 |
| 算子间读写 | Shift、FusePlanner | 融合可省去写回，收益受算子组合和设备特性影响 | 访存量、推理时间 |
| 分块时的临时特征 | USR-LUT、Zhuang 等、Majurski 和 Bajcsy | 缩小图块可降低峰值内存，但会提高固定宽度边带的重算比例 | 峰值内存、重复计算量、拼接误差 |

这三类方法处理的是不同开销。对带通道位移的查表模型，分块接缝可以从邻块取得真实像素，整幅图像的外缘却只能按填充规则取值。前者需要根据位移方向确定各侧边带的宽度，后者要求融合后仍按原来的次序确定采样中心和邻点。

## 参考文献

1. X. Zeng, Y. Yu, S. Xiong, et al. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://doi.org/10.1109/cvpr54509.2026.02795). *CVPR*, 2026, 29959–29968. [P1](https://openalex.org/W7133326175)
2. J. Li, C. Chen, Z. Cheng, et al. [Toward DNN of LUTs: Learning Efficient Image Restoration With Multiple Look-Up Tables](https://doi.org/10.1109/tpami.2024.3401048). *IEEE TPAMI*, 2024, 46(12): 8284–8301. [P4](https://openalex.org/W4396909911)
3. H. Li, J. Guan, R. Lai, et al. [TinyLUT: Tiny Look-Up Table for Efficient Image Restoration at the Edge](https://doi.org/10.52202/079017-2709). *NeurIPS*, 2024, 37: 85340–85359. [P3](https://openalex.org/W4415796709)
4. B. Wu, A. Wan, X. Yue, et al. [Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions](https://doi.org/10.1109/cvpr.2018.00951). *CVPR*, 2018, 9127–9135. [P63](https://openalex.org/W2963844898)
5. F. Qararyah, M. W. Azhar, M. A. Maleki, et al. [Fusing Depthwise and Pointwise Convolutions for Efficient Inference on GPUs](https://doi.org/10.1145/3677333.3678153). *ICPP Workshops*, 2024, 58–67. [P15](https://openalex.org/W4401454756)
6. X. Zhao, Z. Hu, L. Chang. [USR-LUT: A High-Efficient Universal Super Resolution Accelerator with Lookup Table](https://doi.org/10.1109/iscas58744.2024.10558295). *ISCAS*, 2024, 1–5. [P14](https://openalex.org/W4400232220)
7. W. Zhuang, T. Hascoet, X. Chen, et al. [Convolutional Neural Networks Inference Memory Optimization with Receptive Field-Based Input Tiling](https://doi.org/10.1561/116.00000015). *APSIPA Trans. Signal Inf. Process.*, 2023, 12: e3. [P32](https://openalex.org/W4317209755)
8. M. Majurski, P. Bajcsy. [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). *J. Res. Natl. Inst. Stand. Technol.*, 2021, 126: 126009. [P29](https://openalex.org/W3166115647)

<details>
<summary>附录：Agent 检索、筛选与技术校订</summary>

2026 年 12 月 21 日，Agent 以 ShiftLUT 为起点，用 18 组检索词向 OpenAlex 发出 27 次请求。按 DOI 或作品编号去重后得到 82 条记录，其中 30 条具有 DOI 和摘要，并通过关键词初筛。可按参考文献中的 P 编号在[检索记录](agent/trace.json)中查阅题录、来源分支和查询词。

**关键词初筛会影响扩展顺序。** P44 研究数学中的平铺问题，也被归入“边界与分块”。N6 的 5 条新增记录中有 3 条讨论分布式通信或自回归解码（P68、P69、P73），都计入了“算子融合”。按[评分规则](agent/SKILL.md)，若只剔除这 3 条，N6 将从 10 分降到 6 分，与较早建立的 N3 同分，下一轮会先扩展 N3。实际检索沿 N6 扩展。

**技术校订。** DeepSeek Flash 依据[审读意见](agent/review.txt)复核引文。定稿保留模型引用的 8 篇论文，按原文补充出处、实验条件和数据，修订了位移融合与精确拼接的描述，并将实验设想整理为方法对照。

[逐项校订](agent/copyedits.json) · [离线复放](agent/SKILL.md) · [课程报告](report.md)

</details>
