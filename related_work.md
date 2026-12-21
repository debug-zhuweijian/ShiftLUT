# 基于查找表的图像复原与显存受限推理研究进展

查找表压缩后表项数可大幅减少，但整图推理时中间特征缓冲区的占用随像素数增长，仍限制显存可用量，因此即便压缩查找表也需控制中间特征的大小。

## 1　查找表容量与临时工作区

TinyLUT 用可分离映射使查找表存储量随卷积核尺寸线性而非指数增长，并以动态离散化压缩量化尺度进一步缩减表项存储〔[1](https://doi.org/10.52202/079017-2709)〕。

与直接压缩表项不同，ShiftLUT 以可学习逐通道空间位移扩大感受野，用非对称双分支按信息密度分配计算，并以误差有界自适应采样压缩特征级表项〔[2](https://doi.org/10.1109/cvpr54509.2026.02795)〕。

## 2　通道位移与内核融合

Shift 将位移视为零参数零浮点运算的内存操作，并指出实现上可将位移与后继逐点卷积融合，使逐点卷积直接按移位地址读取数据〔[3](https://doi.org/10.1109/cvpr.2018.00951)〕。

Qararyah 等提出融合逐通道与逐点卷积的 GPU 内核，并用代价模型估计访存量以选择融合方案，从而减少两算子间的中间访存〔[4](https://doi.org/10.1145/3677333.3678153)〕。

## 3　感受野分块与精确拼接

Zhuang 等按感受野将低层子网的输入分块依次推理，保持输出不变并降低峰值内存，代价是重叠边带被重复计算〔[5](https://doi.org/10.1561/116.00000015)〕。

Majurski 与 Bajcsy 以感受野一半设输入边带、按不含边带的步长遍历，使输入边带重叠而输出块精确拼接。其文中所用 U-Net 最小边带为 92 像素，又因输入尺寸须为 16 的倍数而向上取整为 96 像素〔[6](https://doi.org/10.6028/jres.126.009)〕。

## 4　依赖回推与网络切分

Occam 从输出行反推各层的依赖闭包，当闭包超出片上容量时用动态规划选择层间切分点，在给定片上容量下最小化分段边界的片外传输〔[7](https://doi.org/10.1145/3566052)〕。

程然等以连续层组成的可独立推理分块子图为划分单元，在子图内对输入特征图分块逐块推理以降低存储。该方法再用动态规划选择子图组合，在满足存储约束下最小化总开销〔[8](https://mc.spacejournal.cn/article/doi/10.19304/J.ISSN1000-7180.2024.0220?viewType=HTML)〕。

## 5　ShiftLUT 推理中的两个问题

Shift 提出可将位移与后继逐点卷积融合，逐点卷积按移位地址直接读取；前推到前一层 3 × 3 邻域查表时，直接合并偏移可能改变边缘取值。Occam 与程然等的动态规划分别选层间切分点与子图组合；固定网络层次时，本项目选择输出图像在哪些行切分。图像内部接缝需保留相邻块的上下文，原图外缘需保持复制边界的坐标限制次序，二者不同。

| 研究问题 | 本项目的做法 | 对照与指标 |
|---|---|---|
| [报告 §6.1](report.md#61融合查表时的边界处理)　位移并入前一层邻域查表时，如何使融合后的整数输出与参照逐值一致？ | 先限制采样中心，再以该中心为基准限制邻域坐标，以保留复制边界的原始取值次序 | 单次与双重截断分别对照参考实现逐值比较，统计不一致的通道值数 |
| [报告 §6.2](report.md#62按位移方向反推行带范围)　行数受限时如何减少分块的重复计算？ | 四个旋转方向按层取有符号纵向位移极值，动态规划按输出行切分，最小化隐藏层总计算行数 | 相同行数上限下对照逐层对称扩展，比较隐藏层总行数，另行实测时延 |

## 参考文献

1. H. Li, J. Guan, R. Lai, et al. [TinyLUT: Tiny Look-Up Table for Efficient Image Restoration at the Edge](https://doi.org/10.52202/079017-2709). NeurIPS, 2024, 37: 85340–85359.
2. X. Zeng, Y. Yu, S. Xiong, et al. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://doi.org/10.1109/cvpr54509.2026.02795). CVPR, 2026, 29959–29968.
3. B. Wu, A. Wan, X. Yue, et al. [Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions](https://doi.org/10.1109/cvpr.2018.00951). CVPR, 2018, 9127–9135.
4. F. Qararyah, M. W. Azhar, M. A. Maleki, et al. [Fusing Depthwise and Pointwise Convolutions for Efficient Inference on GPUs](https://doi.org/10.1145/3677333.3678153). ICPP Workshops, 2024, 58–67.
5. W. Zhuang, T. Hascoet, X. Chen, et al. [Convolutional Neural Networks Inference Memory Optimization with Receptive Field-Based Input Tiling](https://doi.org/10.1561/116.00000015). APSIPA Trans. Signal Inf. Process., 2023, 12: e3.
6. M. Majurski, P. Bajcsy. [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). J. Res. Natl. Inst. Stand. Technol., 2021, 126: 126009.
7. A. Gondimalla, J. Liu, M. Thottethodi, et al. [Occam: Optimal Data Reuse for Convolutional Neural Networks](https://doi.org/10.1145/3566052). ACM Transactions on Architecture and Code Optimization, 2023, 20(1): 1–25.
8. 程然, 王君鹏, 葛梦柯, 陈松. [基于分块子图的CNN推理任务划分与存储调度算法](https://mc.spacejournal.cn/article/doi/10.19304/J.ISSN1000-7180.2024.0220?viewType=HTML). 微电子学与计算机, 2025, 42(7): 21–29.
