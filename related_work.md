# 从逐表保真到聚合保真：图像复原查找表压缩研究进展

[复现实验与方法证明](report.md) · [Agent 用法](agent/SKILL.md) · [DeepSeek 原始回答](agent/response.json) · [检索词与来源](agent/trace.json)

**研究问题。** 一层网络会把 16 张表的输出相加，再除以 16 并取整。假设一张表的所有节点同时加 1，另一张表同时减 1，只要没有越界，所有输入的输出都保持不变。要求解码器逐张恢复这 16 张表，会不会迫使它保留对推理没有影响的信息？

本综述从 DeepSeek Flash 的检索稿出发，结合 Consensus 检索、原论文、公开实现和专利文本复核。文中的 [1]–[8] 对应 Consensus 检出的八项图像复原工作，P 编号则指本地 Agent 记录。两种编号各自对应独立的检索结果。

## 1　压缩发生在哪一步？

### 1.1　从输入邻域到查询地址

若同时用多个像素的强度寻址，每增加一个输入维度就要再乘一次离散等级数。Li 等的 MuLUT [7] 及其期刊扩展 [2] 把大映射拆成多张相互配合的小表，通过互补采样和重索引逐层组合信息。TinyLUT [3] 进一步采用可分离映射与动态离散化。它们先改变函数的表示结构，再生成部署表。

ShiftLUT [1] 借助通道位移把更远位置的信息送进逐点混合层。浅分支处理低两位，高六位进入深分支。其重要性质是，网络可以利用更大的空间邻域，**每次查表仍然只需一个标量地址**。在固定输出通道内，多个独立查询最终汇入一个加法器。这正是本研究可以放宽逐表保真约束的位置。

### 1.2　从稠密节点到稀疏节点

DFC [4] 利用自然图像局部像素相关、联合输入集中在对角线附近的特点，区别对待对角区与非对角区。AutoLUT [5] 学习采样位置及残差，IQ-LUT [8] 把插值与量化结合；ShiftLUT 的 EAS [1] 则为每张表选择满足给定误差阈值的最大步长。它们分别处理不同的冗余，比较时要说明原始模型、输入分布与精度预算。

本实验以作者**已经完成 EAS 的文件**为起点。再增大步长可能降低表项数，也可能改变插值函数。由于目标是保持现有预测，本实验固定步长与节点位置，以能完整恢复每条曲线的差分编码作直接对照。

### 1.3　最容易混淆的反例：DILUT

Ko 等的预印本 DILUT [6] 把像素对的差值送入一维查找表，用低成本显式建模输入间的相互作用，再依据敏感度删减节点。其差分在**输入端**计算，两个像素值会共同决定一次查表。ShiftPack 的差分发生在**模型打包时**，例如把相邻节点 5、8 写成起点 5 和增量 3。前者决定查哪个地址，后者决定如何记录该地址上的值。

## 2　已有工作对创新点的约束

| 相近方法 | 已有技术 | 对本研究的影响 |
|---|---|---|
| [CompressedLUT，FPGA 2024](https://doi.org/10.1145/3626202.3637575) 与[后续研究](https://arxiv.org/abs/2609.36634) | 分解与自相似性编码支持常量表的无损恢复 | 单表无损压缩已有先例。用逐表可逆方案作强对照，并保持压缩器和分页约束相同。 |
| [Lengerich 等，AISTATS 2020](https://proceedings.mlr.press/v108/lengerich20a.html) | 加性分量和交互分量之间可以转移效应，需指定规范表示 | 加性分解的非唯一性是已知性质。这里把它落实到有符号节点、线性插值、整数取整及文件格式。 |
| [US8294953B2](https://patents.google.com/patent/US8294953B2/en) | 色彩转换表使用分级差分或插值预测记录节点 | 预测与残差编码本身已有公开方案，因而单独测量保留首值的二阶差分。 |
| [EP4070305A1，段落 0010](https://patents.google.com/patent/EP4070305A1/en) | 在不同显示条件的伽马表之间保存基表与差值表 | 跨表差值已有先例。该方案按显示条件恢复所需映射，本研究保留的是多个独立寻址结果在同一输出中的和。 |

检索日期为 2026-12-21。Google Patents 检索词包括 `lookup table compression differences`、`color LUT compression` 和 `delta tables`。本次核对的论文和公开专利文本中，尚未找到同时采用以下三项约束的方案：固定 ShiftLUT 的 EAS 采样函数；将每组独立子表的首值替换成一个整数和；利用逐地址常数差与聚合校验，保证分页解码后在除法取整前精确抵消。若后续找到直接披露这一组合的工作，贡献应收窄为在五个公开模型上的实现和验证。

## 3　从 Agent 检索到可检验的对照

[李宏毅 2026 春季机器学习 HW2，第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28) 的示例让模型提出代码、执行并根据反馈修正。这里把行动从“写分类程序”改为“提出能推翻当前判断的检索词”。[search.py](agent/search.py) 访问 OpenAlex；[run.py](agent/run.py) 调用 DeepSeek 的 [Flash API](https://api-docs.deepseek.com/news/news261214/)，读取检索反馈、提出新查询并生成初稿。

| 阶段 | 观察与下一步 |
|---|---|
| 初检 | 8 个种子查询覆盖 ShiftLUT、TinyLUT、DILUT、硬件表压缩和函数方差分解。 |
| 第一次反馈 | 模型将加性可辨识性和无损表分解列为最接近的已有思想，补查 `lossless LUT compression additive decomposition` 等 3 组词。该反例对应实验中的逐表首值差分对照。 |
| 第二次反馈 | 模型追问能否把等价类本身作为编码单位，补查 `canonical additive representation lookup table compression` 等 3 组词。由此引出“相同聚合值到底可对应多少组原表”的计数实验。 |
| 初稿与复核 | 合并 51 条记录后，17 条通过题名、摘要和 DOI 过滤。2 次规划和 1 次综合均通过格式校验。模型引用 11 项；复核版将针对图像数据本身的差分压缩移出核心比较，补入公开专利与源代码分析。 |

**Agent 原始假设**（[原始字段](agent/response.json) `hypothesis`）：

> 若在相同查询地址、插值、Q6舍入与字节计数下，首节点和共享加节点差分能逐地址保持聚合前和与取整结果，且包体不增，则支持候选；若任一地址取整输出变化或重排抵消失败，则证伪。

**复核后的判据。** 首先，Q6 在这里表示用 64 倍整数精确表示插值结果，取整只发生在聚合求平均后。逐地址检查的是中心化前后的差是否恒定，跨表求和后再验证差值抵消。其次，在相同页长上限下以严格节省字节作为成功标准。五个模型合计由 131,518 降到 122,288 字节；相对于固定使用共享首值和二阶差分的 122,292 字节，混合预测器只多省 4 字节。因此主要贡献是聚合表示，预测器选择在这组模型上的边际收益很小。详见[字节明细](course/storage.csv)和[逐组计数](course/ambiguity.csv)。

## 4　参考文献

[1] Xiaolong Zeng et al. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html). CVPR, 2026. [检索记录](https://consensus.app/papers/zeng-yu-shiftlut-spatial-shift-enhanced-lookup-tables-for/w:9981e18f-4cda-4eca-aadc-e7aaff3992e0/)

[2] Jiacheng Li et al. [Toward DNN of LUTs: Learning Efficient Image Restoration With Multiple Look-Up Tables](https://doi.org/10.1109/TPAMI.2024.3401048). IEEE TPAMI, 2024. [检索记录](https://consensus.app/papers/li-chen-toward-dnn-of-luts-learning-efficient-image/w:7de90b42-b668-4ba6-9c32-a5704639e0d6/)

[3] Huanan Li et al. [TinyLUT: Tiny Look-Up Table for Efficient Image Restoration at the Edge](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9b01c4a7d3fc49875dad3c13848bcd9e-Abstract-Conference.html). NeurIPS, 2024. [检索记录](https://consensus.app/papers/li-guan-tinylut-tiny-lookup-table-for-efficient-image/w:f88cfb2d-448d-4688-94fc-f85897f7676e/)

[4] Yinglong Li et al. [Look-Up Table Compression for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Look-Up_Table_Compression_for_Efficient_Image_Restoration_CVPR_2024_paper.pdf). CVPR, 2024. [检索记录](https://consensus.app/papers/li-li-lookup-table-compression-for-efficient-image/w:368d1f64-d37e-418f-996d-f2c5383a1b42/)

[5] Yuheng Xu et al. [AutoLUT: LUT-Based Image Super-Resolution with Automatic Sampling and Adaptive Residual Learning](https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_AutoLUT_LUT-Based_Image_Super-Resolution_with_Automatic_Sampling_and_Adaptive_Residual_CVPR_2025_paper.pdf). CVPR, 2025. [检索记录](https://consensus.app/papers/xu-yang-autolut-lutbased-image-superresolution-with/w:7c2cd478-d44e-4be7-a2e0-b1f56c3355e8/)

[6] Jongwon Ko et al. [DILUT: Difference-Indexed Look-Up Tables for Efficient Image Restoration](https://arxiv.org/abs/2612.17971). arXiv 预印本, 2026. [检索记录](https://consensus.app/papers/ko-lee-dilut-differenceindexed-lookup-tables-for/w:4d1a8ae2-582e-4b8d-b4eb-f704fdfa32ab/)

[7] Jiacheng Li et al. [MuLUT: Cooperating Multiple Look-Up Tables for Efficient Image Super-Resolution](https://doi.org/10.1007/978-3-031-19797-0_14). ECCV, 2022. [检索记录](https://consensus.app/papers/li-chen-mulut-cooperating-multiple-lookup-tables-for/w:31d720f3-d5a8-434f-ab4f-1a47e82c08b4/)

[8] Yu Zhang et al. [IQ-LUT: Interpolated and Quantized LUT for Efficient Image Super-Resolution](https://doi.org/10.1109/ICASSP55912.2026.11461965). ICASSP, 2026. [检索记录](https://consensus.app/papers/zhang-dong-iqlut-interpolated-and-quantized-lut-for-efficient/w:1e5c77ad-e944-4f80-8a46-ab0294b3082f/)
