# ShiftLUT 图像复原的边界等价融合与显存受限推理

[原论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf)　[上游代码](https://github.com/Sailor-t/ShiftLUT)　[相关工作](related_work.md)　[检索程序](agent/SKILL.md)　[实验数据](course/)

## 摘要

ShiftLUT 用一维查找表代替卷积计算。表的容量与输入分辨率无关，推理所需的中间特征却随像素数增长。本文研究如何在保持原模型整数输出的条件下，减少中间特征的存储与重复计算。将通道位移并入邻域读取时，复制边界会使两种看似等价的寻址次序产生差异。本文推导误差传播的空间上界，按原运算次序构造融合内核，并根据各层的有向位移反推行依赖，在给定行缓存上限下求解总计算行数最少的分带方案。

在五个公开模型、六个数据集的 403 组配对实验中，直接合并偏移使 5.84% 的输出通道值发生变化；保留两次边界限制后，103,589,512 个通道值全部与参考路径一致。对于 3840 × 2160 灰度去噪，在每个缓冲区限存 64 行时，按方向回推比逐层对称扩展少计算 18.80% 的特征行，单图中位时延由 398.52 ms 降至 323.46 ms。取消行数限制后，整图融合推理更快，但需要更大的工作区。

**关键词**　图像复原；查找表；复制边界；算子融合；分块推理

## 1　研究背景与原论文方法

Xiaolong Zeng 等的 [*ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration*](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html) 发表于 CVPR 2026 主会，页码 29959–29968。论文讨论的困难在于，扩大空间感受野通常会增加查找表的容量。若联合索引四个 8 位像素，便有 $256^4$ 种地址组合。拆成四张一维表只需 $4\times256$ 个表项，但单次查询失去了对像素间相互作用的直接描述。

![ShiftLUT 的训练、推理和本文的执行次序](course/pipeline.png)

**图 1　ShiftLUT 的计算流程。** （a）训练时学习位移，制表时选择采样步长；（b）低位分支在首个逐通道模块后汇入高位分支，图中省略残差支路；（c）本文将运行时的位移改写为读取地址，并按图像行调度计算。蓝色对应原文的位移、双分支与采样设计，绿色为本文扩展。

### 1.1　可学习空间位移

逐点卷积只混合同一位置的不同通道。ShiftLUT 先预测各通道的位移，再将不同位置的特征送入同一个逐点模块。令 F 为输入特征，C 为通道数，原文式 (1)、(2) 分别定义位移预测与空间平移：

```math
\{(\Delta x_c,\Delta y_c)\}_{c=1}^{C}=\mathcal{O}(F)\qquad (1)
```

```math
F'_c(x,y)=F_c(x-\Delta x_c,y-\Delta y_c).\qquad (2)
```

第一阶段通过双线性采样联合训练偏移预测器和主干网络。随后对各层、各通道的预测位移求样本均值并取整。第二阶段移除预测器，以固定整数位移继续训练。部署时仅需保存位移并按索引读数。

式 (2) 描述特征向何处移动，源码记录输出点应去何处取样。代码按 dy、dx 的顺序保存反向采样增量，输出点读取 (x + dx, y + dy)。下文的 d 均采用源码约定。

### 1.2　高低位分支的计算分配

原文第 3.3 节报告，若高低位采用同样深的网络，低位分支后段的激活大多为零。作者因此让低两位只经过一次 3 × 3 空间运算，把主要计算留给高六位。输入减去 128 后，高位取向下整除 4 的商，低位取余数。这样的分解也适用于负值。

论文中对称与非对称网络在五套超分数据上的平均 PSNR 均为 28.19 dB，SSIM 从 0.8016 变为 0.8014，作者测得时延从 164 ms 减至 84 ms。第 5 节的本地实验使用另一种实现和计时条件。

### 1.3　误差有界自适应采样

EAS 为不同子表选择不同的采样步长。令 T 为密表，以 $Q_s$ 表示步长 s 下的线性插值函数。将原文式 (3) 的期望展开到 64 个合法查询地址，并将保留密表的情形单列，有

```math
E(s)=\frac{s}{s-1}\cdot\frac{1}{64}\sum_{u=0}^{63}|Q_s(u)-T[u]|,\qquad
s^*=\max\bigl(\{1\}\cup\{s\in S:s>1,\ E(s)<\varepsilon\}\bigr).\qquad (3)
```

步长 1 对应密表。对其余候选，制表程序将权重移至阈值一侧，比较平均绝对误差与 `EPS*(1-1/candidate_step)`。原文限制的是单张子表的平均插值误差。本研究以已经采样的公开文件为基准，保持每张子表的步长和节点不变。

## 2　文献检索与研究问题

### 2.1　从模型压缩到推理工作区

[MuLUT](https://doi.org/10.1109/TPAMI.2024.3401048) 以多表协作扩展可索引的邻域，[TinyLUT](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9b01c4a7d3fc49875dad3c13848bcd9e-Abstract-Conference.html) 通过可分离映射降低表容量。二者回答的是如何存放映射关系。实际运行时，批量查表还会生成按图像位置排列的索引和中间值。在本地去噪实现中，压缩包只有 28,246 字节，而 256 × 256 输入的张量化查表需要 171 MiB 增量峰值显存。两者相差数千倍，原因在于后者显式展开了邻域及通道维度。

[Shift](https://doi.org/10.1109/CVPR.2018.00951) 已将空间位移和逐点卷积组合为网络模块。[Qararyah 等](https://arxiv.org/abs/2404.19331) 则研究如何在 GPU 上融合逐通道和逐点卷积以减少中间读写。因此，单纯把两个算子放进同一内核不足以说明本文方法的差别。对 ShiftLUT 而言，空间运算和通道混合之间还有一次带复制边界的位移。融合需要保留原先两次寻址的先后关系。

[精确分块推理](https://www.nist.gov/publications/exact-tile-based-segmentation-inference-images-larger-gpu-memory) 通过重叠输入边带保持接缝处的邻域完整。[按感受野划分输入](https://doi.org/10.1561/116.00000015) 把显存消耗与重复计算联系起来。ShiftLUT 的偏移已知，且上下两侧的极值往往不对称。若仍按最大绝对位移向两侧等量扩展，一部分读入的行不会影响任何有效输出。

### 2.2　检索程序与技术对照

本文将[李宏毅 2026 春季机器学习 HW2 第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28)介绍的 [AIDE 方案树](https://arxiv.org/abs/2502.13138)用于文献检索。原作业执行候选分类程序并评估预测效果；这里执行候选查询，以新增候选数和主题覆盖度选择待扩展的叶节点。DeepSeek Flash 提出查询并读取反馈，[OpenAlex 检索器](agent/search.py)负责实际请求，程序保留查询词、返回编号、父节点和分数。

![检索树及逐节点新增文献数](course/agent-tree.png)

**图 2　文献检索树。** 8 个节点共执行 27 次检索请求，去重后得到 82 条题录，30 条通过筛选。N4 无新增候选，N5 改写检索词后找到 ShiftLIC。与本文最相近的 GPU 融合和位移工作分别来自 N2 的 P15 与 N6 的 P63。检索得分只决定搜索次序。具体题录、模型回答及文字校订见[综述](related_work.md)和[检索记录](agent/trace.json)。

另外，以 `neural network overlap data between tiles` 和 `lossless tiling convolution networks` 检索公开专利文本。[US20220413752A1](https://patents.google.com/patent/US20220413752A1/en) 讨论相邻块重叠数据的存储管理，[WO2022212107A1](https://patents.google.com/patent/WO2022212107A1/en) 描述卷积网络的无损分块配置。上述论文及公开文本已覆盖算子融合和重叠分块。本文将贡献限定在 ShiftLUT 的双重坐标截断、误差边带上界，以及固定行预算下按四个方向分别求解的分带算法。

## 3　边界等价的查表融合

### 3.1　坐标截断与平移的次序

设一维信号长度为 H，以 $C_H(t)=\min(H-1,\max(0,t))$ 表示复制边界。为简洁起见，下文省略下标 H。设 p 为输出位置，d 为通道位移，u 为逐通道卷积核的邻域偏移。先完成空间运算再移动特征图时，该通道在位置 p 读取的原始地址为

```math
a(p,d,u)=C\bigl(C(p+d)+u\bigr).\qquad (4)
```

若将两个偏移直接相加，地址变为 $C(p+d+u)$。当位移后的中心仍在图内时，两式相等。差别出现在中心越界、邻居又向图内移动的情形。

![两种地址计算在左边界的取值](course/boundary-rule.png)

**图 3　最小反例。** p = 0、d = −1、u = 1 时，先将中心限制到位置 0，再向右读取位置 1；直接合并偏移则读取位置 0。邻域值不同就可能改变后续层的输入。

二维情形对两个坐标分别使用式 (4)。每个 CUDA 半线程束处理一个像素的 16 个通道。各线程读取本通道的九个邻居，完成逐通道查表、残差相加与限幅，再在线程间交换通道值，执行逐点查表。该实现省去向全局显存写出完整的中间 DW 图。

### 3.2　四路旋转与整数聚合

四路推理原本将输入旋转 0°、90°、180° 和 270°，再分别逆旋转结果。本文在原图坐标系内计算各路响应。例如，逆时针旋转 90° 的路上，位移 (dy, dx) 映射为 (dx, −dy)。3 × 3 邻域的表号按同一方向重排。对四倍超分，还需重排 4 × 4 子像素相位；否则灰度去噪可能完全正确，超分图像的像素位置却会错位。

发布模型的采样步长均为 2 的整数次幂，最大为 64。将插值结果乘以 64 即可用整数精确表示。若第 i 条曲线的首值为 $a_i$，将中心化后的整数查询值记作 $g_i(x)=64(f_i(x)-a_i)$，则聚合结果为

```math
y=\mathrm{round}\biggl(\frac{\sum_i g_i(x_i)+64\sum_i a_i}{64m}\biggr),\quad m\in\{9,16\}.\qquad (5)
```

线性插值的权重之和等于 1，减去常数不改变曲线的增量。中心化查询值的绝对值最多为 16,320，以 int16 保存；累加与首值补偿用 int32，最后一次取整采用半值取偶。将补偿放在除法之后会破坏等价性。固定步长、插值和取整顺序后，式 (4) 保证查询地址相同，式 (5) 保证聚合结果相同，因而可逐层传递输出等价性。

### 3.3　单次截断的误差传播范围

考虑某一方向，记第 k 个空间模块所有通道在该方向上的最小位移为 $d_k^-$，用 $w_k$ 表示从图像左边界起可能发生差异的列数。两条路径共用相同输入，故 $w_0=0$。一次 3 × 3 空间运算最多把已有差异向内扩展一列。如果前一层没有差异，则新增差异只可能来自本层越界的中心。故可取如下保守上界：

```math
w_k=\max\bigl(0,w_{k-1}+\mathbf{1}_{w_{k-1}>0}-d_k^-\bigr).\qquad (6)
```

右侧边界将位移取反，上下边界使用纵向分量。逐点混合不会扩大空间范围。取四个方向的最大值即可覆盖四路合成输出。该界只依赖网络偏移，不需要读取图像。取整、限幅与不同路径间的抵消会使实际误差范围更窄。

## 4　固定显存预算下的分带算法

### 4.1　由有效输出反推输入行

将整幅图像沿高度切成互不重叠的输出行带。设某层只需计算半开区间 $[a,b)$，该层纵向偏移的最小和最大值分别为 $d^-$ 和 $d^+$。式 (4) 对中心坐标单调，3 × 3 邻域的半径为 1，因此前一层必须提供的连续行区间为

```math
\bigl[\max(0,C(a+d^-)-1),\ \min(H,C(b-1+d^+)+2)\bigr).\qquad (7)
```

右端点加 2 同时包含一个邻域半径和半开区间的端点转换。从输出层递推到输入层，所有截断均以**整幅图像**为边界。相邻行带之间虽有重复计算，但不会在内部接缝处复制像素。

![不同边带规则下的实际逐层行范围](course/intervals.png)

**图 4　去噪模型一个旋转方向上的依赖区间。** 目标输出为第 1080 至 1099 行。统一半径需要在第一层保留 104 行；逐层按最大绝对位移对称扩展需要 58 行；使用有符号极值只需 52 行。区间坐标来自[公开偏移与回推结果](course/intervals.csv)。

### 4.2　按计算行数求最优分带

对输出带 $[i,j)$，令第 k 层待计算区间为 $[L_k(i),U_k(j))$。设每个工作缓冲区最多容纳 B 行，各层均需满足 $U_k(j)-L_k(i)\le B$。原始输入常驻显存，不计入隐藏层行数。在所有通道共同保留一个连续行区间、各带独立求值的条件下，以计算的隐藏层总行数为目标：

```math
D(0)=0,\qquad D(j)=\min_{0\le i\le j-1}\biggl[D(i)+\sum_k\bigl(U_k(j)-L_k(i)\bigr)\biggr].\qquad (8)
```

最小值只在满足行数上限的起点中选取。由于左右端点都单调，随 j 增加，超过行数限制的起点构成一个只向前移动的前缀。把只依赖 j 的上端点和移出最小值，剩余候选的排序键即 $D(i)-\sum_k L_k(i)$。若较晚起点的值更小，它失效的时间也更晚，较早的候选便可删除。

每个起点至多入队、出队一次。对 K 层、高 H 的图像，每个方向的规划复杂度为 $O(KH)$。同等计算量优先选择行带较少的方案。该目标计量重复计算，不包括内核启动开销。用短序列穷举所有切分点，对照[单调队列解](shiftpack/test_bands.py)的总行数和带数。

## 5　实验与结果

### 5.1　复现条件

实验固定上游发布的五套查找表，分别用于灰度去噪、JPEG 去伪影和四倍超分辨率（S、M、L）。六套数据共有 152 张参考图。所有实验使用同一台 Windows 11 主机、GeForce RTX 3080、PyTorch 2.6.0+cu126，批量为 1。复现对象是发布模型的推理结果，未重新训练网络。

图像质量使用[原仓库指标函数](common/utils.py)逐图计算后取算术平均。灰度任务不裁边，超分辨率按 Y 通道计算，PSNR 裁掉四周各 4 个像素，SSIM 按原脚本在未裁边图像上使用 11 × 11 高斯窗。输入基准为带噪灰度图或双三次放大的低分辨率图。

**表 1　公开模型的复现结果。** PSNR 单位为 dB。末列取自原文表 1、2。

| 任务、模型与数据集 | 图数 | 输入 PSNR | 复原 PSNR | 复原 SSIM | 论文同项 PSNR |
|---|---:|---:|---:|---:|---:|
| 去噪，Set12 | 12 | 24.7036 | 32.4258 | 0.8912 | 32.43 |
| 去噪，BSD68 | 68 | 24.8142 | 31.3210 | 0.8740 | 31.32 |
| 超分 S，Set5 | 5 | 28.4290 | 30.4943 | 0.8608 | 30.50 |
| 超分 S，Set14 | 14 | 26.0851 | 27.5357 | 0.7522 | 27.54 |
| 超分 M，Set5 | 5 | 28.4290 | 30.7689 | 0.8682 | 30.77 |
| 超分 M，Set14 | 14 | 26.0851 | 27.7350 | 0.7581 | 27.74 |
| 超分 L，Set5 | 5 | 28.4290 | 31.3229 | 0.8799 | 31.33 |
| 超分 L，Set14 | 14 | 26.0851 | 28.1001 | 0.7689 | 28.11 |

去噪结果保留两位小数时与论文一致，六组超分 PSNR 和论文印刷值相差均小于 0.01 dB。由 S 增至 L 后，Set5 的平均 PSNR 提高 0.83 dB，Set14 提高 0.56 dB。图 5 中的细部表明，较深的模型仍会平滑蝶翼边缘的细纹。[去噪逐图数据](course/dn.csv)　[超分逐图数据](course/sr.csv)

![三类图像的局部复原结果](course/reconstruction.png)

**图 5　相同空间区域的输入、复原与参考图。** 第一行为 Set12/02，第二行为 LIVE1/bikes，第三行为 Set5/butterfly。超分输入为双三次放大图，复原结果为 L 模型。图中裁切用于观察细节，评价使用整图协议。

JPEG 复现对亮度转换较敏感。[评测加载器](LUT_test/deblocking/data_ddp_deblocking.py#L142-L177)要求预先提供二维图，而公开 LIVE1 为 RGB。先采用 Pillow 全范围灰度，所得 PSNR-B 为 28.0352 dB。改用[训练代码的 Y 通道函数](LUT_test/deblocking/data_ddp_deblocking.py#L95-L103)，保持 OpenCV 编解码器与质量因子 10 不变，得到 28.9608 dB，与原文表 3 的 28.96 dB 一致。29 对图像的差值均为正，平均差 0.9256 dB。转换同时改变了编码输入与参考图，因而这部分差异应归于评价协议。原始数据见[全范围灰度](course/jpeg.csv)及[Y 通道](course/jpeg_y.csv)。

### 5.2　边界误差与逐值等价性

直接对照作者 `inference` 函数的 195 组包括 80 组去噪、两种亮度协议下的 58 组去伪影和三档模型的 57 组超分。另用种子 1、2 在 Set12、BSD68、Kodak24 复测 208 组去噪，以未合并首值的原表缓存为参考。各路径共用相同输入，在最终裁剪到 [0,255] 之前逐通道比较。重复输入和不同模型分别计为实验条件。

**表 2　直接合并偏移的误差及传播范围。** 误差宽度从图像最外圈起算，以输入像素为单位。超分输出按放大倍数折回输入尺度。理论上界来自式 (6)，末列为 48 行预算下双重截断分带输出相对分阶段 CUDA 的最大绝对误差。

| 模型 | 组数 | 单次截断差异率 | 最大绝对差 | 理论宽度 | 观测宽度 | 本文最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| 去噪 | 288 | 5.71% | 16 | 20 | 20 | 0 |
| 去伪影 | 58 | 3.54% | 17 | 20 | 19 | 0 |
| 超分 S | 19 | 3.12% | 56 | 2 | 2 | 0 |
| 超分 M | 19 | 5.10% | 45 | 3 | 3 | 0 |
| 超分 L | 19 | 14.03% | 34 | 14 | 12 | 0 |

单次截断在 403 组实验中都产生了差异。6,048,250 个差异值中，4,881,580 个对应的输入位置距外边界至少一个像素，占 80.71%。只校正图像的第一圈像素仍会留下大部分误差。S 模型的最大误差较大，受影响的区域却仅宽 2 个输入像素。L 模型的差异范围扩展至 12 个像素，表明误差幅值与传播距离需要分开报告。

![单次截断、双重截断误差图与分距离误差率](course/edge-profile.png)

**图 6　边界误差的空间分布。** （a）Set5/butterfly 的四倍超分 L 输出。每个位置取三个颜色通道中最大的绝对差，两图色标相同，黑色表示零。（b）按距最近图像边界的距离分组，纵轴为该距离上有差异的通道值比例。为便于比较，图中列出两档超分模型，完整数据含 M 档。

分阶段 CUDA、整图融合以及固定 64 行输出带的融合实现，与各自参考路径比较时，103,589,512 个通道值均一致。另将每个工作缓冲区上限设为 48 行，按式 (8) 自动划分输出带，在全部 403 组中与分阶段 CUDA 逐值相同。五组模型在理论边带外的差异数均为零。[逐图比较](course/boundary.csv)　[逐距离计数](course/distance.csv)　[上界与分带检验](course/support.csv)

### 5.3　显存和时延

同一张 256 × 256 去噪图上，张量化 PyTorch 查表、分阶段 CUDA 和融合 CUDA 的中位时延依次为 54.475、1.959、1.635 ms，增量峰值显存为 171.00、2.25、2.25 MiB。分阶段 CUDA 已采用有符号八位中间特征，且不显式展开索引矩阵。由此可见，缩小工作区的主要原因是取消中间矩阵的物化。进一步融合的作用主要体现在时延上。

为检验高分辨率下的工作区开销，按文件名顺序循环取 Kodak24 的 500 × 500 图像拼成 5 行 8 列，截取左上角 3840 × 2160 区域，加标准差 15 的高斯噪声，种子为 123。这是固定的计算负载，未纳入表 1 的画质评价。

三种分带规则共用同一 CUDA 内核和式 (8) 的规划器。**统一半径**对同一方向的每层使用最大绝对位移；**逐层对称**按该层的最大绝对位移向两侧扩展；**方向回推**直接使用该层的正负极值。每条路径先预热两次，再轮换执行顺序，计时前后同步 CUDA。表中为 14 次测量的中位数和四分位区间。峰值为单次推理相对调用前的 PyTorch 已分配显存增量，包含输出张量；输入、常驻表、首次编译与可复用的调度计划均在测量前准备。

**表 3　3840 × 2160 灰度去噪的同机对照。** 行带数和特征行数为四个旋转方向之和。整图路径一次处理一个方向。

| 实现 | 每缓冲区行上限 | 行带数 | 特征行数 | 中位时延 [P25, P75] / ms | 峰值 / MiB |
|---|---:|---:|---:|---:|---:|
| 分阶段 CUDA | 整图 | 4 | 69,120 | 229.10 [227.54, 229.74] | 285.64 |
| 融合 CUDA | 整图 | 4 | 69,120 | 200.39 [199.63, 203.70] | 285.64 |
| 统一半径 | 160 | 124 | 113,136 | 336.59 [334.51, 341.95] | 50.39 |
| 逐层对称 | 160 | 72 | 81,156 | 238.16 [236.84, 241.42] | 50.39 |
| 方向回推 | 160 | 68 | 78,272 | **230.19 [228.87, 232.72]** | 50.39 |
| 逐层对称 | 64 | 358 | 132,348 | 398.52 [397.12, 403.28] | 39.14 |
| 方向回推 | 64 | 272 | 107,464 | **323.46 [322.27, 325.48]** | 39.14 |

![给定缓存预算下的特征行数及 GPU 时延](course/schedule.png)

**图 7　行预算的影响。** （a）横纵轴取对数，纵轴以整图的 69,120 行为基准。缺少的点表示该预算无法容纳相应规则所需的最小区间。（b）蓝色方形为逐层对称，棕色三角形为方向回推。横线为四分位区间。[规划结果](course/budgets.csv)　[逐次计时](course/execution.csv)

在 64 行预算下，方向回推减少了 24,884 行计算，14 次配对的时延均低于逐层对称方案。行预算放宽至 160 后，两者中位时延的相对差缩小到 3.35%。原因在于输出带越高，重复处理的边带占比越小。若工作区允许整图推理，整图融合的速度最快。

显存也可由张量形状核算。两个八位缓冲区各存 16 个通道，另保留一个浮点输出。对于高度 H、宽度 W 的单张灰度图，当规划实际使用 B 行时，主要开销为 $32BW+4HW$ 字节。将 B 从 2160 降至 160，增量峰值从 285.64 降至 50.39 MiB，降幅 82.36%，对应的时延代价为 14.87%。若继续压缩缓冲区，完整输出的 31.64 MiB 已构成显著下限。

## 6　讨论与结论

在 ShiftLUT 中，空间位移与逐点混合可以在同一内核执行，前提是保留位移中心和邻域读取各自的边界规则。式 (6) 从已发布的偏移预测误差能影响多宽的边带；式 (7) 则从需要输出的行反向计算必须保留的输入。前者解释了错误从哪里传播，后者决定了哪些行可以省去。

实验中的 64 行和 160 行配置给出了不同的时延与显存折中。以本机 4K 负载为例，约 50 MiB 的增量空间允许每方向平均计算 17 个行带，中位时延接近整图分阶段执行。若只能提供约 40 MiB，64 行方案仍可执行，代价是更多的边带重算。这里的时间来自单张 RTX 3080 和一个固定拼接负载，适用于比较执行策略。对小显存设备，下一项值得检验的因素是输出是否必须整图驻留。

## 7　论文公式与程序对照

下表链接固定到[增加中文注释的版本](https://github.com/debug-zhuweijian/ShiftLUT/commit/be7cf362ff58627caa4da6f467922abd69846fb0)。以去噪分支说明共用结构；超分辨率输出头单列。

| 原文位置 | 文件及行号 | 变量或计算 |
|---|---|---|
| 式 (1) 生成位移 | [Net_train/denoising/model_1.py:198–230](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L198-L230) | `conv_mlp` 输出 2C 个值，`accum` 按样本收集 |
| 式 (2) 连续平移 | [model_1.py:231–249](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L231-L249) | 将偏移按图像宽高归一化，使用 `grid_sample` 双线性采样 |
| 式 (1) → 式 (2) 的固化 | [eval_offset.py:89–92](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/eval_offset.py#L89-L92)、[model_2.py:217–222](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L217-L222) | 保存样本轴、求均值、取整并写入固定参数 |
| 式 (2) 整数平移 | [model_2.py:205–215](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L205-L215)、[LUT_test/denoising/model_LUT.py:144–155](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L144-L155) | 两阶段中的固定平移与部署查表使用相同边界规则 |
| 式 (3) 计算误差 | [net2LUT.py:101–118](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L101-L118) | `Query` 读取密表两端节点，`cal` 对 64 个地址求均值 |
| 式 (3) 选择步长 | [net2LUT.py:120–161](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L120-L161) | 每对输入、输出独立遍历候选步长，保存节点和 JSON 元数据 |
| 式 (3) 在线查询 | [model_LUT.py:15–31](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L15-L31) | 稀疏文件中两端节点已经相邻，取余得到插值权重 |
| 图 2(a) DW 与 PW | [model_LUT.py:49–76](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L49-L76)、[96–103](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L96-L103) | 先分别累加 9 个空间位置或 16 个通道的查询结果，再求平均取整 |
| 图 2(a) 双分支与输出 | [model_LUT.py:137–142](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L137-L142)、[157–202](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L157-L202)、[sr/model_LUT.py:171–193](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/sr/model_LUT.py#L171-L193) | 低位只在首层汇入；四路逆旋转后求和；超分支另做残差与像素重排 |
| 式 (4) 与四路相位 | [pullback.cu:21–83](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.cu#L21-L83)、[pullback.py:50–57](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.py#L50-L57) | 位移中心与邻域分别截断，重排方向及子像素输出 |
| 式 (5) 整数聚合 | [codec.py:41–52](shiftpack/codec.py#L41-L52)、[pullback.cu:3–17](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.cu#L3-L17) | Q6 整数展开，首值补偿，除法取整 |
| 式 (6) 误差上界 | [support.py:9–15](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/support.py#L9-L15) | 从各方向偏移极值递推边带宽度 |
| 式 (7) 区间回推 | [bands.py:5–20](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/bands.py#L5-L20) | 从输出端计算每个模块的上下边界 |
| 式 (8) 最少计算行数 | [bands.py:23–53](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/bands.py#L23-L53)、[pullback.py:79–131](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.py#L79-L131) | 单调队列选择分带，两个缓冲区交替读写 |

**版本差异。** 当前 `net2LUT.py` 只枚举 2、4、8、16 四种稀疏步长，作者发布的去噪表含 5 条步长 32 和 1,077 条步长 64 的曲线。复现直接读取[发布文件](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184/LUT_test/LUTs)中的 JSON、NPZ 和 `offset.npy`。

## 8　实验复现

### 8.1　环境与数据

上游[首版源码](https://github.com/Sailor-t/ShiftLUT/commit/6f4bb607538b87239a806285c10fc3f135775977)提交于 2026 年 3 月 3 日。复现实验使用[上游 c5db332](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184)中的预训练表。以下为 Windows PowerShell 命令。实测使用本地 Conda 环境 `yolov11`，Python 3.9.21；在新机器上可以独立建环境。

```powershell
git clone https://github.com/debug-zhuweijian/ShiftLUT.git
cd ShiftLUT
conda create -n shiftlut python=3.9.21 -y
conda activate shiftlut
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==1.26.4 scipy==1.13.1 Pillow==11.1.0 opencv-python==4.10.0.84 requests==2.32.3
python -m pip install cuda-python==12.6.2.post1
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m shiftpack.prepare
python -m shiftpack.build
python -m unittest -v shiftpack.test_codec shiftpack.test_bands
```

GPU 扩展通过 NVIDIA 的 [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 在首次调用时编译 `pullback.cu`，需能加载 CUDA 12 的驱动和 NVRTC 库。普通 PyTorch 复现与文献检索无需加载这个扩展。实测机将 `cuda-python` 单独装在 `results/cuda_deps`，通过当前进程的 `PYTHONPATH` 加载；按上面的命令装入新环境即可直接运行。

[下载脚本](shiftpack/prepare.py)固定三个来源的版本，验证图像可读性、文件长度和数量。共 171 个文件，其中 19 对超分图像各自包含 LR 和 HR 文件。若离线准备，按下列结构放入仓库的 `data/` 目录。

| 来源 | 相对目录与数量 | 处理 |
|---|---|---|
| [FFDNet 测试集](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets) | `Set12/` 12、`BSD68/` 68、`Kodak24/` 24 | 灰度，高斯噪声标准差 15；主实验按作者逐图重置种子 0，复测在各数据集内部连续抽样 |
| [DnCNN LIVE1](https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/LIVE1) | `LIVE1/` 29 张 BMP | 先按指定协议转亮度，再以 QF 10 重编码 |
| [SAN TestCode](https://github.com/daitao/SAN/tree/7c1e61f0d17b58e3400a14e631d9185dde1881b6/TestCode) | `Set5/` 与 `Set14/` 各含 `LR/`、`HR/` | 直接读取配对 ×4 图像，同一对使用相同文件名 |

### 8.2　推理、计时与文献复放

```powershell
python -m shiftpack.evaluate --group dn
python -m shiftpack.evaluate --group jpeg
python -m shiftpack.evaluate --group jpeg_y
python -m shiftpack.evaluate --group sr
python -m shiftpack.evaluate --group repeat
python -m shiftpack.compare
python -m shiftpack.support
python -m shiftpack.profile
python agent/run.py --replay
```

`compare` 输出 `boundary.csv` 和 `distance.csv`。`support` 读取这两张表，再独立运行 48 行预算实验。`profile` 生成 4K 负载及逐次时间表。运行产生的文件在 `results/`，本次实测数据在 [course/](course/)。

离线复放从[结构化回答](agent/response.json)生成模型原稿，校核查询来源后应用[逐项文字校订](agent/copyedits.json)，与提交的 `related_work.md` 比较。重新检索使用 `python agent/run.py`，通过环境变量 `DEEPSEEK_API_KEY` 或隐藏输入提供密钥。具体流程见 [Agent 说明](agent/SKILL.md)。

### 8.3　运行截图

**五个模型的逐值比较。** 表中 flat 为单次截断对照，max exact 是分阶段、整图融合及固定输出带三条路径的最大误差。

![五个模型的边界误差及逐值验证](course/run-pbfull.png)

**48 行预算下的独立核对。** 观测宽度按最远差异点的输入距离加 1 计算。

![传播上界与动态规划分带验证](course/run-pbbound.png)

**单图增量峰值与同步计时。** 计时不含解码、编译和图像质量评价。

![两种图像尺寸与不同缓存预算的 GPU 实测记录](course/run-pbbench.png)

原模型运行记录：[去噪](course/run-dn.png)　[四倍超分](course/run-sr.png)　[JPEG 亮度通道](course/run-jpy.png)　[全范围灰度](course/run-jpeg.png)　[噪声复测](course/run-repeat.png)

## 附录　部署包与运行时缓存

[ShiftPack 编码器](shiftpack/codec.py)将每条曲线的首值改为按输出共享的首值和，保存节点差分。每页最多四层时，采用同样 XZ 预设的逐表可逆对照共 131,518 字节，聚合等价编码为 122,288 字节，减少 7.02%。若将共享首值和置零，Set12 去噪 PSNR 从 32.4258 降到 23.7967 dB。该消融说明首值可以在同组曲线间重新分配，但其和必须保留。文件体积和第 5 节的运行时显存分别计量。

[模型字节](course/storage.csv)　[页边界](course/pages.csv)　[原表多解计数](course/ambiguity.csv)　[计数截图](course/run-count.png)　[消融结果](course/ablation.csv)　[编译截图](course/run-pack.png)　[首值消融截图](course/run-perf.png)

```powershell
python -m shiftpack.ambiguity
python -m shiftpack.benchmark
```
