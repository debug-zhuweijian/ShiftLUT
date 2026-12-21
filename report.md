# ShiftLUT 图像复原复现与聚合等价压缩

**论文**　Xiaolong Zeng, Yitong Yu, Shiyao Xiong, Jinhua Hao, Ming Sun, Chao Zhou, Bin Wang. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html). CVPR 2026, pp. 29959–31968.

[论文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf) · [原始仓库](https://github.com/Sailor-t/ShiftLUT) · [相关工作与创新检索](related_work.md) · [文献 Agent](agent/SKILL.md) · [实验数据](course/)

## 摘要

图像复原查找表通常以单张表为单位压缩。对于先查表、再求和的网络，逐张恢复原表是否必要？本文在 ShiftLUT 发布的五个模型上研究这一问题。我们固定采样节点位置与空间位移，把同一输出下各子表的首值替换为一个整数和，另存曲线的节点差分。解码时在聚合后、除法取整前加回首值和。该表示允许单表发生常数平移，却保持完整层的计算结果。

在每页至多四层、压缩器相同的条件下，五个部署包合计从逐表可逆基线的 **131,518 字节降至 122,288 字节，减少 7.02%**。在 RTX 3080 上，195 组实验直接对照作者推理函数，另有 208 组噪声复测对照原表缓存；最终裁剪前共比较 103,589,512 个通道值，差异为零。相同缓存实现的单图推理中位时延分别为 82.51 和 83.03 ms，收益主要发生在模型存储阶段。

![去噪、JPEG 去伪影和四倍超分辨率的局部复原效果](course/reconstruction.png)

**图 1　复原效果。** 从上到下为 Set12 的 02、LIVE1 的 bikes 和 Set5 的 butterfly。左右两列分别为退化图像与参考图像；中列由解码后的模型计算。标注为全图 PSNR，超分辨率按 Y 通道评测。第二行采用全范围灰度，另一种亮度转换见第 4 节。屋檐处的噪声和车轮处的块效应均减弱，蝶翼细锯齿仍比参考图平滑。

## 1　原论文：查表速度、感受野与存储的矛盾

若一个输入有 256 个取值，用四个像素联合寻址就有 256⁴ 个组合。把二维邻域拆成若干一维表，规模降下来，单次查询却难以描述较远像素之间的关系。ShiftLUT 将三个问题分开处理：[原论文第 3 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=3) 解决如何传递远处信息、怎样给高低位分配计算量，以及哪些表项值得保留。

![ShiftLUT 从两阶段训练、双分支推理到 ShiftPack 编码的流程图](course/pipeline.png)

**图 2　方法流程与贡献位置。** 绿色①–③对应原论文三项贡献，橙色部分为本研究的扩展。DW 表示逐通道空间运算，PW 表示逐点通道混合。推理图画出一次方向的主路径，实际按四个方向分别计算。

### 1.1　可学习空间位移（LSS）

局部特征即使包含多个通道，逐点混合也只接触同一空间位置。作者先让轻量网络根据特征图预测每个通道的一对位移，再把不同位置的信息对齐到同一点。原文式 (1)、(2) 写作：

```math
\{(\Delta x_c,\Delta y_c)\}_{c=1}^{C}=\mathcal{O}(F)\qquad (1)
```

```math
F'_c(x,y)=F_c(x-\Delta x_c,y-\Delta y_c).\qquad (2)
```

第一阶段用双线性采样训练连续偏移；收集样本预测后，按层、通道和坐标分别求均值并取整。第二阶段移除预测器，固定整数偏移继续训练。部署时用复制边界和窗口截取完成平移。源码保存的是**反向采样的地址增量**，先存 dy、再存 dx，输出位置读取原图的 (x+dx, y+dy)。要与式 (2) 对照，需把论文的位移视为物体移动方向，不能直接把其符号套入数组下标。

### 1.2　非对称双分支

输入先减 128 并限制在有符号八位范围。高位取向下整除 4，低位取模 4，因此负输入也满足原值等于高位的四倍加低位。作者观察到对称网络的低位分支在深层产生大量零激活，于是只保留一次 3×3 运算，将低位信息在第一个 DW 后并入高位。主分支继续执行位移与 PW。

在论文第 3.3 节的五组超分基准上，对称和非对称分支的平均 PSNR 均为 28.19 dB，SSIM 从 0.8016 变为 0.8014，作者报告时延从 164 ms 降到 84 ms。本地 Python 推理的测量条件另见第 5 节。

### 1.3　误差有界自适应采样（EAS）

平滑曲线在相邻节点间可近似为直线；曲率大的曲线需要更密的采样。对每张一维表，式 (3) 在二的幂次步长中选满足误差预算的最大者。下式把论文中的均值写成显式求和，查询集合为 0 至 63：

```math
E(s)=\frac{s}{s-1}\frac{1}{64}\sum_{u=0}^{63}|Q_s(u)-T[u]|,\qquad
s^*=\max\bigl(\{1\}\cup\{s\in S:s>1,\ E(s)<\varepsilon\}\bigr).\qquad (3)
```

这里 T 是抽样前的密表，Q 是相邻采样节点的线性插值。步长 1 表示保留密表，单独列出以避开分母为零。代码将权重移到不等式右侧，比较平均绝对误差与 `EPS*(1-1/candidate_step)`。约束作用在**单表的平均插值误差**上，最终图像的 PSNR 仍需独立评测。

### 1.4　论文公式与源码逐项对应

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

**版本差异。** 当前制表脚本在该循环里只试 2、4、8、16，而公开去噪文件含 5 张步长 32 和 1,077 张步长 64 的子表。复现直接读取[公开文件](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184/LUT_test/LUTs)的逐表参数。若按脚本默认值重新制表，比较对象就发生了变化。

## 2　课程扩展：只编码求和器能观察到的量

### 2.1　聚合等价的充要条件

固定一个输出通道。记第 i 张插值表为 $f_i$，它在整数地址 $x_i$ 上被查询，m 为 9 或 16。定义首值、中心化曲线和共享偏置：

```math
a_i=f_i(0),\qquad g_i(x)=f_i(x)-a_i,\qquad B=\sum_{i=1}^{m}a_i.\qquad (4)
```

线性插值的两个权重之和为 1，因此从每个节点减去同一常数，查询值恰好也减去该常数。原层对每个输出先求平均再取整，因而可以改写为：

```math
\mathrm{round}\biggl(\frac{\sum_i f_i(x_i)}{m}\biggr)
=\mathrm{round}\biggl(\frac{B+\sum_i g_i(x_i)}{m}\biggr).\qquad (5)
```

![两个独立地址与共享首值和的数字例子](course/anchor.png)

**图 3　为什么保留首值和就够了？** 读取 A 的第三个节点和 B 的第二个节点，原始和为 10。中心化后的两个值相加为 7，补回首值和 3，结果仍为 10。

**反向证明。** 假设两组表对所有独立地址组合给出相同的取整前和。固定其他输入，只把第 i 个地址从 0 改成任意 x。两次等式相减，得到两组表的第 i 个增量完全相同，故二者只能相差常数。再把所有地址置零，可知常数之和为零。于是，中心化曲线与共享首值和完整刻画了这个等价类。若只观察少数真实图像、只比较取整后结果，或不同地址相互绑定，反向论证的前提会减弱。式 (5) 的正向等价仍适用。

### 2.2　原表有多少种可能？

数出 m−1 个自由方向，尚未考虑有符号八位的界限。设第 i 张中心化表在所有已存节点上的最小值和最大值分别为 $g_i^{\min}$ 与 $g_i^{\max}$。可行首值必须是区间 $[l_i,h_i]$ 内的整数，其中下界为 $-128-g_i^{\min}$，上界为 $127-g_i^{\max}$。固定 B 后，合法原表组的数量为多项式的一个系数：

```math
\Omega=[z^{B-\sum_i l_i}]\prod_i(1+z+\cdots+z^{h_i-l_i}).\qquad (6)
```

每一项选择一个首值与下界之差，乘积中的指数要求这些差的和满足 B。用滑动窗口递推系数，并利用系数对称性缩短计算。[实现](shiftpack/ambiguity.py)使用任意精度整数；[逐组数据](course/ambiguity.csv)保留每个输出的精确计数。

| 模型 | 输出组数 | 可行赋值多于一种的组数 | 各组 log₂ Ω 之和 |
|---|---:|---:|---:|
| 去噪 | 273 | 273 | 18,511.68 |
| JPEG 去伪影 | 273 | 273 | 18,413.95 |
| 超分 S | 64 | 64 | 3,440.99 |
| 超分 M | 96 | 96 | 5,118.12 |
| 超分 L | 288 | 288 | 19,691.38 |

在全部组都合并首值的设定下，994 组均存在多个原表解。以去噪为例，已知所有中心化节点、步长和共享首值和，若还要求能辨别任意一套可能的原始首值，固定长度的附加编号至少要 18,512 bit。这个计数衡量表示的不唯一性，实际能节省的文件字节还取决于压缩器与数据分布。

### 2.3　编码、分页与数值实现

1. **编码节点。** 存每条曲线的步长与相邻节点的一阶差分；二阶方案保留首个增量，再对增量做差。以 −128 作为转义标记，超出 [−127,127] 的差分另存有符号 16 位值。去噪模型的二阶差分绝对值可达 213。逐表基线保留每条曲线的原始首值，聚合方案每个输出只保留一个 16 位整数和。
2. **选择可独立解压的页。** 对每段连续 1–4 层、每种允许的预测器实际压缩一次。令 $C(i,j,p)$ 为第 i 至第 j−1 层采用预测器 p 时的 XZ 字节数。目录每页 6 字节，递推最短路径：

```math
D(0)=0,\qquad D(j)=\min_{i,p}\bigl[D(i)+6+C(i,j,p)\bigr],\qquad 1\le j-i\le4 .\qquad (7)
```

3. **恢复精确整数。** 本次使用的步长为 1、2、4、8、16、32 或 64。将插值结果乘 64 后均为整数。中心化节点的幅值最多 255，故 64 倍值不超过 16,320，可存入 int16。累加使用 int32，补入 $64B$ 后除以 $64m$ 并取整。顺序不可交换，例如按半值取偶，0.5 和 0.5 分别取整再相加为 0，先相加再取整为 1。
4. **逐地址校验。** 对每条曲线穷举全部合法地址，检查新旧差值是否恒定；再逐输出验证这些常数的和正好等于补偿值。位移、步长和边界规则同时保持。单层给出相同结果时，后续层接收相同输入，由此逐层传递。五个模型共核对 12,320 条曲线、745,280 个地址。图像级比较另行检验缓存、移位、残差与重排的实际实现。

| 扩展对应关系 | 实现 |
|---|---|
| 式 (4) 首值与差分编码、还原 | [codec.py:91–146](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/codec.py#L91-L146) |
| 式 (5) Q6 展开、先加再取整 | [codec.py:41–52](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/codec.py#L41-L52)、[runtime.py:14–38](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/runtime.py#L14-L38) |
| 式 (6) 计数 | [ambiguity.py:9–31](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/ambiguity.py#L9-L31) |
| 式 (7) 真实页开销与动态规划 | [codec.py:149–182](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/codec.py#L149-L182) |
| 逐地址校验及单层读取 | [build.py:10–60](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/build.py#L10-L60)、[codec.py:185–207](https://github.com/debug-zhuweijian/ShiftLUT/blob/910c67588d8715513e6f3b3a2921894f17886a7b/shiftpack/codec.py#L185-L207) |

## 3　同一可读范围内，部署包小了多少？

基线与扩展都使用 XZ preset 6。输入是相同的有符号八位节点，逐表步长占 1 字节，偏移按有符号八位保存；所有原始数值均通过可精确转换检查。每个文件含 6 字节文件头、偏移、每页 6 字节目录项及压缩正文。张量形状由五种已知模型的编号唯一确定。以下比较按完整文件长度计量，不利用 NPZ、JSON 或浮点容器的额外开销放大压缩率。

![五个模型的逐表可逆对照与聚合等价编码](course/storage.png)

**图 4　相同页长上限下的配对比较。** 蓝灰色允许在原值、一阶和二阶差分中选最优方案（`row4`），每张表都能单独恢复。绿色多出一阶和二阶的共享首值方案（`best4`）。每一页独立选择，读取目标层至多解压四层。源数据见[模型字节表](course/storage.csv)和[页边界](course/pages.csv)。

| 编码方案 | 最大解压范围 | 五包合计 / 字节 | 回答的问题 |
|---|---|---:|---|
| 规范紧凑布局，未压缩 | 直接访问 | 318,499 | 去掉上游文件容器后，实际需记录多少字节？ |
| 原值 + XZ | 4 层 | 196,260 | 通用压缩器能消除多少冗余？ |
| 逐表可逆，预测器择优 | 4 层 | 131,518 | 保留各自首值时，差分能做到什么程度？ |
| 共享首值，一阶差分 | 4 层 | 135,500 | 与强基线相比，仅合并首值是否足够？ |
| 共享首值，二阶差分 | 4 层 | 122,292 | 固定预测器是否足够？ |
| ShiftPack 混合预测器 | 1 / 2 / 4 层 | 130,050 / 125,686 / **122,288** | 放宽访问范围能省多少字节？ |
| 逐表 / 共享首值，均用二阶差分 | 整个模型 | 128,020 / 118,592 | 去掉分层访问约束后，结论是否保留？ |

**如何归因。** 固定二阶预测并把每个模型打成一页，合并首值仍能节省 9,428 字节（7.36%）。在四层上限内，混合预测器比固定二阶共享方案只省 4 字节，来自去噪模型的首个低位层。相反，固定一阶共享方案比逐表择优方案还大 3,982 字节。因而，首值合并的收益应在相同预测阶数下考察。若设备总是整包加载，可直接选整模型二阶方案；四层分页为按需解压多付 3,696 字节。

## 4　GPU 复现与误差追踪

### 4.1　实验对象与比较规则

固定作者发布的五套 EAS 表，无训练、微调或按测试图调参。直接基准通过 [upstream](shiftpack/runtime.py#L90-L101) 导入各任务原始 `LUT` 类与 `inference` 函数。对同一张图，先比较两条路径在最终 [0,255] 截断**之前**的所有输出；若有任何差异，程序立刻停止。随后只需对其中一条相同输出计算质量指标。原代码内部的分层限幅和四向融合均保留。

质量采用 [common/utils.py](common/utils.py) 的 PSNR、SSIM 与 PSNR-B，按图算分，再对数据集取等权均值。超分任务的 PSNR 对 Y 通道裁去四周各 4 像素，SSIM 按原脚本在未裁边 Y 通道上用 11×11 高斯窗计算。去噪和去伪影不裁边。PSNR-B 在均方误差之外计入块效应，不能和普通 PSNR 混用。

| 任务、模型与数据集 | 图数 | 输入 PSNR | 复原 PSNR | 复原 SSIM | 论文同项 PSNR |
|---|---:|---:|---:|---:|---:|
| 去噪，Set12 | 12 | 24.7036 | **32.4258** | 0.8912 | 32.43 |
| 去噪，BSD68 | 68 | 24.8142 | **31.3210** | 0.8740 | 31.32 |
| 超分 S，Set5 | 5 | 28.4290 | 30.4943 | 0.8608 | 30.50 |
| 超分 S，Set14 | 14 | 26.0851 | 27.5357 | 0.7522 | 27.54 |
| 超分 M，Set5 | 5 | 28.4290 | 30.7689 | 0.8682 | 30.77 |
| 超分 M，Set14 | 14 | 26.0851 | 27.7350 | 0.7581 | 27.74 |
| 超分 L，Set5 | 5 | 28.4290 | **31.3229** | 0.8799 | 31.33 |
| 超分 L，Set14 | 14 | 26.0851 | **28.1001** | 0.7689 | 28.11 |

PSNR 单位为 dB。去噪输入分数以截断后的噪声图计算，模型接收取整后尚未截断的输入。超分输入分数来自 Pillow 双三次放大，实际模型接收配对的低分辨率图。与[原论文表 1、2](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=6) 对比，两组去噪结果保留两位小数后相同；六组超分 PSNR 与论文印刷值的绝对差均小于 0.01 dB。作者函数和解码模型在本地配对图像上的输出完全相同，故该差异在编码之前已存在。[去噪明细](course/dn.csv) · [超分明细](course/sr.csv)

### 4.2　为什么同一个 JPEG 模型会相差 0.93 dB？

[原评测加载器](LUT_test/deblocking/data_ddp_deblocking.py#L142-L177) 要求预先准备二维亮度图，下载的 LIVE1 却是 RGB 图像。先按 Pillow 的 `L` 模式转为全范围灰度，得到的 PSNR-B 比论文表 3 低约 0.92 dB。我们注意到[同一文件的训练路径](LUT_test/deblocking/data_ddp_deblocking.py#L95-L103)使用 `rgb2ycbcr`，因此在相同 29 张原图上只替换亮度转换，重新执行 JPEG 编码、解码、推理和评分。两组均用 OpenCV、质量因子 10，同一组内输入与参考图采用相同亮度定义。

| 亮度协议 | 输入 PSNR-B | 复原 PSNR-B | 复原 PSNR | 复原 SSIM |
|---|---:|---:|---:|---:|
| [Pillow 全范围灰度](course/jpeg.csv) | 24.5669 | 28.0352 | 28.2341 | 0.8050 |
| [作者函数 Y 通道，名义范围 16–235](course/jpeg_y.csv) | 25.3293 | **28.9608** | 29.1528 | 0.8084 |

![LIVE1 逐图比较亮度协议引起的 PSNR-B 差值](course/luminance.png)

**图 5　29 个差值均为正，均值 0.9256 dB。** 最小值出现在 monarch（0.525 dB），最大值出现在 plane（1.868 dB）。采用作者的亮度函数后结果与论文表 3 的 28.96 dB 对齐。两组使用相同的 255 峰值，而亮度动态范围、JPEG 量化前的信号和评分参考图都发生变化。这里测到的是协议敏感性，不是模型精度提升。

### 4.3　压力测试与失效对照

| 比较对象 | 图像–模型–条件组合 | 检查的通道值 | 最大绝对差 / 不同值数 |
|---|---:|---:|---:|
| 公开推理函数 vs. 解码模型 | 195 | 67,052,032 | 0 / 0 |
| 原始节点缓存 vs. 解码模型，新增噪声 | 208 | 36,537,480 | 0 / 0 |
| 合计 | **403** | **103,589,512** | **0 / 0** |

六套数据共 152 张参考图。第一行由 80 组去噪、29×2 组 JPEG 和 19×3 组超分组成。第二行在 Set12、BSD68、Kodak24 中各用种子 1 和 2 重采样噪声，以相同张量化运行时隔离编码误差。两次复测的 PSNR 分别为 32.4257 / 32.4211、31.3126 / 31.3129、32.3077 / 32.3037 dB。[复测逐图结果](course/repeat.csv) 中重复使用的参考图按运行条件区分。

**消融：去掉共享偏置会怎样？** 在相同的去噪压缩包中，将解码得到的共享首值和置零，其他步骤保持不变。Set12 的 12 张图 PSNR 全部下降，均值由 32.4258 降至 23.7967 dB，1,769,472 个输出中有 1,724,023 个发生变化（97.43%）。单表常数可以在组内重新分配，组内总和却必须保留。[消融明细](course/ablation.csv)

## 5　文件变小以后，运行成本如何变化？

使用同一幅 256×256 的 Set12/01 灰度噪声图，批量为 1。所有模型和输入预先放在 GPU 上，每条路径预热两次，轮换执行顺序。计时前后同步 CUDA，峰值为单次调用期间相对于调用前的 PyTorch 已分配显存增量。下表不含文件读取、缓存建立、图像编解码和评分。

| 路径 | 次数 | P25 / 中位数 / P75（ms） | 增量峰值（MiB） |
|---|---:|---:|---:|
| 作者 PyTorch 逐表查询 | 9 | 2599.71 / 2694.34 / 2809.29 | 62.19 |
| 直接从原表展开 Q6 缓存 | 30 | 80.08 / 82.51 / 84.62 | 171.00 |
| 从 ShiftPack 展开相同缓存 | 30 | 81.08 / 83.03 / 84.14 | 171.00 |

[逐次计时](course/timing.csv)显示后两组四分位区间高度重叠。相对作者逐表循环的加速来自查询批量化与预计算，代价是更大的中间张量；原论文第 3.4 节也已提出插值缓存。单独测量从内存解码去噪包的 11 次 CPU 耗时，中位数为 38.48 ms，不含构建 GPU 缓存。28,246 字节的去噪文件展开后，缓存张量共 421,700 字节。部署到内存受限设备时，还需选择分块执行或逐页加载。当前运行时支持单页解码，GPU 评测使用整模预展开。

## 6　复现环境、数据与命令

### 6.1　安装与模型

实测环境为 Windows 11、Conda `yolov11`、Python 3.9.21、PyTorch 2.6.0+cu126、GeForce RTX 3080。下列命令在 PowerShell 中建立独立环境；已具备相同依赖时，从进入仓库后直接运行第 6.2 节即可。

```powershell
git clone https://github.com/debug-zhuweijian/ShiftLUT.git
cd ShiftLUT
conda create -n shiftlut python=3.9.21 -y
conda activate shiftlut
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==1.26.4 scipy==1.13.1 Pillow==11.1.0 opencv-python==4.10.0.84 requests==2.32.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

[作者于 2026-03-03 提交首版源码](https://github.com/Sailor-t/ShiftLUT/commit/6f4bb607538b87239a806285c10fc3f135775977)，本实验基于[上游 c5db332](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184)。克隆后直接使用 `LUT_test/LUTs/` 中的五套 NPZ、JSON 和 `offset.npy`，对应关系见 [SPECS](shiftpack/codec.py#L10-L15)。这是发布模型的推理复现与编解码实验，无需重新训练 CNN 或运行 `net2LUT.py`。多卡训练入口保留在[作者说明](readme.md)中。

### 6.2　准备六套测试数据

```powershell
python -m shiftpack.prepare
python -m shiftpack.build
python -m shiftpack.ambiguity
python -m unittest -v shiftpack.test_codec
```

[下载脚本](shiftpack/prepare.py)固定三个来源的版本，验证图像可读性、文件长度和数量。共 171 个文件，其中 19 对超分图像各自包含 LR 和 HR 文件。若离线准备，按下列结构放入仓库的 `data/` 目录。

| 来源 | 相对目录与数量 | 处理 |
|---|---|---|
| [FFDNet 测试集](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets) | `Set12/` 12、`BSD68/` 68、`Kodak24/` 24 | 灰度，高斯噪声标准差 15；主实验按作者逐图重置种子 0，复测在各数据集内部连续抽样 |
| [DnCNN LIVE1](https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/LIVE1) | `LIVE1/` 29 张 BMP | 先按指定协议转亮度，再以 QF 10 重编码 |
| [SAN TestCode](https://github.com/daitao/SAN/tree/7c1e61f0d17b58e3400a14e631d9185dde1881b6/TestCode) | `Set5/` 与 `Set14/` 各含 `LR/`、`HR/` | 直接读取配对 ×4 图像，同一对使用相同文件名 |

### 6.3　运行单卡评测与文献 Agent

```powershell
python -m shiftpack.evaluate --group dn
python -m shiftpack.evaluate --group jpeg
python -m shiftpack.evaluate --group jpeg_y
python -m shiftpack.evaluate --group sr
python -m shiftpack.evaluate --group repeat
python -m shiftpack.benchmark
python agent/run.py --replay
```

编译器将五个 `.slp` 文件写入 `results/`。各任务输出同名 CSV，`ref` 是比较路径，`values` 是通道值数量，`different` 是最终裁剪前的不同值数量；部分输入、复原结果和参考图保存在 `results/images/`。本次提交的数字表与终端截图位于 [course](course/)。

文献 Agent 的离线模式从已记录的模型回答重建 `results/agent/replay.md`。要重新检索，运行 `python agent/run.py`，由程序读取 `DEEPSEEK_API_KEY` 或在终端隐藏输入。在线模式调用 DeepSeek Flash 和 OpenAlex；两轮补查如何引出逐表基线与等价计数，详见[相关工作](related_work.md)及[原始回答](agent/response.json)。

## 7　运行现场

以下是同一 Conda 环境中的实际终端截图。GPU 评测保留命令、设备、样本数与逐值比较结果。

**模型编译和逐地址校验**

![完整部署包字节及逐层读取检查](course/run-pack.png)

**去噪：原始推理函数与解码模型**

![Set12 和 BSD68 的 80 组逐值比较](course/run-dn.png)

**四倍超分辨率：三种模型规模**

![Set5 和 Set14 的 57 组逐值比较](course/run-sr.png)

**JPEG 去伪影：Y 通道与全范围灰度**

![LIVE1 作者亮度转换与 PSNR-B](course/run-jpy.png)

![LIVE1 全范围灰度实验](course/run-jpeg.png)

**噪声复测、时延与失效对照**

![两个新种子、三个数据集的 208 组比较](course/run-repeat.png)

![同一输入上的同步计时、显存峰值与移除首值和的结果](course/run-perf.png)

[附：逐组整数计数的运行截图](course/run-count.png)

## 8　结论

在 ShiftLUT 的求和层内，中心化曲线与首值总和已经足以复现每一次聚合。五个发布模型在相同分页限制下均比逐表可逆基线更小，节省幅度为 4.08%–8.75%。对于需要继续逐表编辑或还原原始参数的场景，应保留上游文件；对于只需分发和执行既有模型的场景，可以采用聚合等价编码。下一步应在真实分层加载的实现上测量解压等待和峰值缓存，判断这 9,230 字节的节省何时值得额外的解码开销。
