# ShiftLUT：基于空间位移增强查找表的高效图像复原

**人工智能开源软件开发与管理 · 论文复现与改进**

[原论文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf)　[作者仓库](https://github.com/Sailor-t/ShiftLUT)　[相关工作综述](related_work.md)　[文献检索 Agent](agent/SKILL.md)　[实验数据](course/)

## 1　原论文总结

### 1.1　论文信息

Xiaolong Zeng、Yitong Yu、Shiyao Xiong、Jinhua Hao、Ming Sun、Chao Zhou、Bin Wang. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html). CVPR 2026，29959–29968 页。

作者于 2026 年 3 月 3 日提交[首版代码](https://github.com/Sailor-t/ShiftLUT/commit/6f4bb607538b87239a806285c10fc3f135775977)。本次复现使用作者发布的五套查找表，评测图像去噪、JPEG 去压缩伪影和四倍超分辨率。

### 1.2　现有方法遇到的困难

查找表（LUT）把模型对不同输入的响应预先存起来，推理时用像素值查表。难点在于：**怎样让一个输出像素利用更大范围的图像信息，而不让查找表和计算量随之膨胀？** 例如，将四个 8 位像素联合编址，需要 $256^4$ 种地址组合。拆成四张一维表只需 $4\times256$ 个表项，却失去了在一次查询中描述四个像素相互作用的能力。

已有方法通过堆叠更多层或分解大卷积核扩大感受野，代价是增加计算与存储。另一处浪费来自对称双分支。它将像素拆成高位和低位，分别送入两个同样深的网络。低位分支越深，激活值中零所占的比例越高，却仍执行与高位分支同样多的运算。

### 1.3　ShiftLUT 如何解决这一问题

作者让不同通道从不同位置取值，再在同一位置混合这些通道。这样，每张表仍然只接收一维索引，混合后的特征却包含了更大邻域的信息。网络将主要计算留给高位分支，并根据每张子表对采样误差的敏感程度决定保留多少节点。

### 1.4　原论文的三项贡献（Contributions）

[原文第 2 页](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=2)将贡献归纳为三项：

1. **可学习空间位移（LSS）。** 通过逐通道空间位移显著扩大感受野，缓解扩大感受野与控制计算、存储成本之间的矛盾。
2. **非对称双分支架构。** 减少传统对称结构中低位分支的冗余计算，把更多计算资源分配给信息更丰富的高位分支。
3. **误差有界自适应采样（EAS）。** 为各子表自动选择采样步长，在尽量保持复原质量和推理速度的同时减少存储开销。

## 2　原论文方法与实现

### 2.1　网络结构与方法流程

![ShiftLUT 的非对称双分支、可学习空间位移和误差有界自适应采样](course/pipeline.png)

**图 1　ShiftLUT 的三个创新点及其作用位置。** 蓝色标出输入端的非对称双分支，橙色标出主干中的 LSS 及其训练过程，绿色标出 EAS 在制表和推理时的操作。据[原论文图 2 和第 3 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=3)重绘，省略残差支路和旋转集成。

两路输入分别经过标准 3 × 3 卷积，浅层特征相加后进入主干。每个 Shift-Block 依次执行空间位移（LSS）、逐点通道混合（PW）和 3 × 3 逐通道卷积（DW）。超分辨率的 S、M、L 模型分别堆叠 0、1、7 个这样的模块，最后通过像素重排放大图像。

### 2.2　可学习空间位移

令 $F$ 为输入特征， $C$ 为通道数。第一阶段，偏移预测网络为每个通道生成一对连续位移，通过双线性采样联合训练位移预测器和主干网络。原论文式 (1)、(2) 分别给出位移预测和特征平移：

```math
\{(\Delta x_c,\Delta y_c)\}_{c=1}^{C}=\mathcal{O}(F)\qquad (1)
```

```math
F'_c(x,y)=F_c(x-\Delta x_c,y-\Delta y_c).\qquad (2)
```

第一阶段结束后，对每层每个通道的预测位移求样本均值，再取整。第二阶段移除预测器，以固定的整数位移继续训练。部署时，模型只需按保存的位移读取特征。

### 2.3　非对称双分支架构

以像素值 173 为例，高 6 位为 43，低 2 位为 1，即 $173=4\times43+1$。公开代码先减去 128，再对 4 做向下整除和取余，因此送入两条分支的值分别为 11 和 1。低位特征经过一次空间运算后即并入高位主干。

原论文第 3.3 节的消融实验中，对称与非对称网络在五套超分数据上的平均 PSNR 均为 28.19 dB，SSIM 分别为 0.8016 和 0.8014。简化低位分支后，作者测得的推理时延从 164 ms 降到 84 ms。

### 2.4　误差有界自适应采样

**离线制表。** 设 $T$ 为密表， $I$ 为查询地址集合， $Q_s(i)$ 为以步长 $s$ 采样后在地址 $i$ 的线性插值。按原论文式 (3)，对大于 1 的候选步长计算加权平均绝对误差：

```math
E(s)=\frac{s}{s-1}\,\mathbb{E}_{i\in I}\left|Q_s(i)-T[i]\right|.\qquad (3)
```

在满足 $E(s)<\varepsilon$ 的候选中取最大步长。如果没有稀疏步长满足条件时，保留密表。响应接近线性的子表可以少存一些节点，变化剧烈的子表则保留更多节点。

**在线推理。** 原论文图 2(c) 所示的方法先把稀疏节点之间的插值结果写入共享缓存，随后各像素直接查缓存。公开 Python 版的 `Query` 则在查询时读取相邻节点并插值。两者使用同一插值关系，执行时机不同。

## 3　原论文公式与源代码对照

### 3.1　公式、文件名及行号

去噪分支展示三项任务共用的结构，超分辨率的输出头单列。下表链接固定到[添加公式注释的提交](https://github.com/debug-zhuweijian/ShiftLUT/commit/be7cf362ff58627caa4da6f467922abd69846fb0)。

| 原文位置 | 文件及行号 | 变量或计算 |
|---|---|---|
| 式 (1) 生成位移 | [Net_train/denoising/model_1.py:198–230](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L198-L230) | `conv_mlp` 输出 2C 个值，`accum` 按样本收集 |
| 式 (2) 连续平移 | [model_1.py:231–249](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L231-L249) | 将偏移按图像宽高归一化，使用 `grid_sample` 双线性采样 |
| 式 (1) → 式 (2) 的固化 | [eval_offset.py:89–92](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/eval_offset.py#L89-L92)、[model_2.py:217–222](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L217-L222) | 保存样本轴、求均值、取整并写入固定参数 |
| 式 (2) 整数平移 | [model_2.py:205–215](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L205-L215)、[LUT_test/denoising/model_LUT.py:144–155](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L144-L155) | 第二阶段的固定平移与部署查表都采用复制边界 |
| 式 (3) 计算误差 | [net2LUT.py:101–118](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L101-L118) | `Query` 读取密表两端节点，`cal` 对 64 个地址求均值 |
| 式 (3) 选择步长 | [net2LUT.py:120–161](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L120-L161) | 每对输入、输出独立遍历候选步长，保存节点和 JSON 元数据 |
| 式 (3) 的插值函数 | [model_LUT.py:15–31](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L15-L31) | 稀疏文件中两端节点已经相邻，取余得到插值权重 |
| 图 2(a) DW 与 PW | [model_LUT.py:49–76](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L49-L76)、[96–103](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L96-L103) | 先分别累加 9 个空间位置或 16 个通道的查询结果，再求平均取整 |
| 图 2(a) 双分支与输出 | [model_LUT.py:137–142](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L137-L142)、[157–202](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L157-L202)、[sr/model_LUT.py:171–193](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/sr/model_LUT.py#L171-L193) | 低位只在首层汇入；四路逆旋转后求和；超分辨率另做残差相加与像素重排 |

### 3.2　读代码时的三个关键细节

- **式 (1) 的通道次序。** `conv_mlp` 输出形状为 `[N, 2C, 1, 1]`，前 C 项是纵向位移，后 C 项是横向位移。固定偏移时只沿样本轴取均值。
- **式 (2) 的符号。** 论文描述特征向哪里移动，程序记录输出点去哪里取样。`grid_sample` 使用反向采样坐标，因此源码中的 `(dx, dy)` 与公式中的正向位移异号。
- **式 (3) 的判定条件。** `cal` 在 0 至 63 的地址上计算平均绝对误差。`save_LUT` 把系数移到阈值一侧，按 `cal(data, 1, s) < EPS * (1 - 1/s)` 判断是否接受该步长。

**版本差异。** 当前 `net2LUT.py` 只枚举 2、4、8、16 四种稀疏步长，作者发布的去噪表含 5 条步长 32 和 1,077 条步长 64 的曲线。复现直接读取[发布文件](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184/LUT_test/LUTs)中的 JSON、NPZ 和 `offset.npy`。

## 4　项目安装与运行

### 4.1　实验环境与依赖

实验环境为 Windows 11、GeForce RTX 3080、Python 3.9.21 和 PyTorch 2.6.0+cu126，批量为 1。以下命令在 PowerShell 中执行。第 5 节使用已发布的预训练表进行推理，无需重新训练网络。

```powershell
git clone https://github.com/debug-zhuweijian/ShiftLUT.git
cd ShiftLUT
conda create -n shiftlut python=3.9.21 -y
conda activate shiftlut
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==1.26.4 scipy==1.13.1 Pillow==11.1.0 opencv-python==4.10.0.84 requests==2.32.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 4.2　数据集与模型准备

[下载脚本](shiftpack/prepare.py)固定三个来源的版本，验证图像可读性、文件长度和数量。共 171 个文件，其中 19 对超分图像各自包含 LR 和 HR 文件。若离线准备，按下列结构放入仓库的 `data/` 目录。

| 来源 | 相对目录与数量 | 处理 |
|---|---|---|
| [FFDNet 测试集](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets) | `Set12/` 12、`BSD68/` 68、`Kodak24/` 24 | 灰度，高斯噪声标准差 15；主实验按作者逐图重置种子 0，复测在各数据集内部连续抽样 |
| [DnCNN LIVE1](https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/LIVE1) | `LIVE1/` 29 张 BMP | 先按指定协议转亮度，再以 QF 10 重编码 |
| [SAN TestCode](https://github.com/daitao/SAN/tree/7c1e61f0d17b58e3400a14e631d9185dde1881b6/TestCode) | `Set5/` 与 `Set14/` 各含 `LR/`、`HR/` | 直接读取配对 ×4 图像，同一对使用相同文件名 |

```powershell
python -m shiftpack.prepare
python -m shiftpack.build
python -m unittest -v shiftpack.test_codec shiftpack.test_bands
```

`prepare` 下载数据，`build` 从 `LUT_test/LUTs/` 中读取五套预训练表和位移，生成 `results/*.slp` 并核对各地址的聚合结果。单元测试检查整数编码、边界区间和小规模穷举下的分带最优性。

### 4.3　原论文复现命令

```powershell
python -m shiftpack.evaluate --group dn
python -m shiftpack.evaluate --group jpeg
python -m shiftpack.evaluate --group jpeg_y
python -m shiftpack.evaluate --group sr
```

`dn` 复现灰度去噪，`jpeg` 和 `jpeg_y` 分别采用两种亮度协议，`sr` 依次运行三档超分模型。逐图输出写入 `results/`，本次实验的记录保存在 [course/](course/)。

### 4.4　文献检索与改进实验命令

复放第 6 节的检索与综述生成过程：

```powershell
python agent/run.py --replay
```

离线复放读取已保存的查询、模型回答与校订记录，不调用在线接口。重新检索的方法见 [Agent 说明](agent/SKILL.md)。

第 7 节的 CUDA 内核在首次运行时由 [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 编译。需安装兼容 CUDA 12 的 NVIDIA 驱动，并确保系统能加载 NVRTC。以下命令按顺序执行：

```powershell
python -m pip install cuda-python==12.6.2.post1
python -m shiftpack.evaluate --group repeat
python -m shiftpack.compare
python -m shiftpack.support
python -m shiftpack.profile
```

`repeat` 增加两组噪声种子，`compare` 逐值比对并生成 `boundary.csv` 和 `distance.csv`。`support` 读取这两张表，检查误差范围及 48 行缓存下的分带结果。`profile` 对固定负载测量时延和显存。

## 5　原论文复现与结果分析

实验通过[评测接口](shiftpack/runtime.py#L90-L101)直接调用作者的 `inference` 函数，先在裁剪到 0–255 之前逐值比较其输出和本地缓存查表输出，再用[原仓库指标函数](common/utils.py)计算每张图的复原质量，最后取算术平均。截图中的 `max|diff|` 和 `mismatches` 分别表示两条推理路径的最大绝对差与不相等的通道值个数。

### 5.1　灰度图像去噪

给灰度图添加标准差为 15 的高斯噪声。在 Set12 和 BSD68 上，复原峰值信噪比（PSNR）保留两位小数后均与原论文表 2 一致。两个数据集共 80 张图，推理结果在裁剪前逐值一致。

**表 1　灰度去噪结果。** PSNR 单位为 dB，SSIM 为结构相似性指数。[逐图数据](course/dn.csv)

| 数据集 | 图数 | 输入 PSNR | 复原 PSNR | 复原 SSIM | 论文同项 PSNR |
|---|---:|---:|---:|---:|---:|
| Set12 | 12 | 24.7036 | 32.4258 | 0.8912 | 32.43 |
| BSD68 | 68 | 24.8142 | 31.3210 | 0.8740 | 31.32 |

![灰度去噪实测截图：80 张图的输入、复原质量与逐值差异](course/run-dn.png)

### 5.2　JPEG 去压缩伪影

在 LIVE1 的 29 张图上，以质量因子 10 重新进行 JPEG 编解码。原论文表 3 采用考虑块效应的 PSNR-B。用 Pillow 直接转灰度时，实测结果低于论文值。检查[数据加载器](LUT_test/deblocking/data_ddp_deblocking.py#L142-L177)发现，评测入口接收二维图像，而公开数据为 RGB。改用[作者的亮度转换函数](LUT_test/deblocking/data_ddp_deblocking.py#L95-L103)提取 Y 通道后，PSNR-B 为 **28.9608 dB**，与论文的 28.96 dB 对齐。

**表 2　同一批图像采用不同亮度转换的结果。** 各列单位均为 dB。

| 转换方式 | 输入 PSNR-B | 复原 PSNR-B | 复原 PSNR |
|---|---:|---:|---:|
| [Pillow 全范围灰度](course/jpeg.csv) | 24.5669 | 28.0352 | 28.2341 |
| [作者的 Y 通道](course/jpeg_y.csv) | 25.3293 | 28.9608 | 29.1528 |

两次运行使用同一模型。亮度转换同时改变了编码输入与参考图，0.9256 dB 的差异来自评测条件的变化。[全范围灰度运行记录](course/run-jpeg.png)

![LIVE1 亮度通道复现实测截图：PSNR-B 从 25.3293 dB 提高到 28.9608 dB](course/run-jpy.png)

### 5.3　四倍超分辨率

使用 Set5 和 Set14 的低分辨率输入及配对高清参考图，在 Y 通道评价。输入基准为双三次插值放大图。PSNR 在四周各裁去 4 个像素后计算，SSIM 按作者脚本在未裁边图像上使用 11 × 11 高斯窗。

**表 3　四倍超分辨率结果。** PSNR 单位为 dB，末列取自原论文表 1。[逐图数据](course/sr.csv)

| 模型与数据集 | 图数 | 输入 PSNR | 复原 PSNR | 复原 SSIM | 论文同项 PSNR |
|---|---:|---:|---:|---:|---:|
| S，Set5 | 5 | 28.4290 | 30.4943 | 0.8608 | 30.50 |
| S，Set14 | 14 | 26.0851 | 27.5357 | 0.7522 | 27.54 |
| M，Set5 | 5 | 28.4290 | 30.7689 | 0.8682 | 30.77 |
| M，Set14 | 14 | 26.0851 | 27.7350 | 0.7581 | 27.74 |
| L，Set5 | 5 | 28.4290 | 31.3229 | 0.8799 | 31.33 |
| L，Set14 | 14 | 26.0851 | 28.1001 | 0.7689 | 28.11 |

六组 PSNR 与论文表中数值的绝对差均小于 0.01 dB。从 S 增至 L，Set5 的平均 PSNR 提高 0.83 dB，Set14 提高 0.56 dB。图 2 的蝶翼局部仍可见细纹被平滑的现象。

![超分辨率实测截图：sr0、sr1、sr7 分别对应 S、M、L](course/run-sr.png)

### 5.4　复原效果对比

![三类图像的局部复原结果](course/reconstruction.png)

**图 2　相同空间区域的输入、复原与参考图。** 第一行为 Set12/02，第二行为 LIVE1/bikes，第三行为 Set5/butterfly。超分输入为双三次放大图，复原结果为 L 模型。图中裁切用于观察细节，评价使用整图协议。

## 6　文献检索 Agent 与改进思路

### 6.1　Agent 如何根据检索结果调整查询

[李宏毅 2026 春季机器学习 HW2 第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28)用 [AIDE](https://arxiv.org/abs/2502.13138) 方案树生成、执行和改进候选程序。本项目把树中的节点换成一组文献查询。DeepSeek Flash 生成检索词，[检索器](agent/search.py)向 OpenAlex 请求题录和摘要，[搜索程序](agent/run.py#L103-L141)根据新增候选篇数及覆盖主题选择下一条分支。

![检索树及逐节点新增文献数](course/agent-tree.png)

**图 3　实际检索过程。** N4 未找到新候选，N5 改写查询后补入了 ShiftLIC。8 个节点共发出 27 次请求，去重后有 82 条题录，30 条通过初筛。Agent 根据摘要生成初稿，核对来源并校订后，最终[综述](related_work.md)引用 8 篇论文。各节点及其查询词见[检索记录](agent/trace.json)。

### 6.2　从检索结果确定实验问题

最初的设想是把通道位移并入查表地址，减少中间特征的写回。我将这一[候选方案](agent/run.py#L18-L21)交给 Agent 检索相近工作。检索结果表明，位移、算子融合和重叠分块都有先例。于是我把实验重点放在这三种操作结合时的两个问题上：**图像边界处该读哪个像素？缓存受限时，每层至少需要哪些行？**

| 相关工作 | 已有方法 | 本项目据此设置的对照 |
|---|---|---|
| Wu 等的 Shift [2] | 先平移各通道，再做逐点卷积 | 固定位移和查找表，只改变位移中心与邻域的边界处理次序 |
| Qararyah 等的 GPU 内核融合 [3] | 融合逐通道和逐点卷积，减少中间读写 | 固定数据类型和表项，比较分阶段 CUDA 与整图融合 |
| Zhuang 等、Majurski 和 Bajcsy 的分块推理 [4, 5] | 利用感受野确定重叠范围，保留有效输出 | 在同一缓存上限下，比较对称扩展与有向回推的计算行数及输出一致性 |

## 7　个人改进与实验验证

### 7.1　中间特征的显存开销

查找表的大小与图像分辨率无关，但逐层生成的特征图随像素数增加。在同一张 256 × 256 去噪图上，[张量化 PyTorch 查表、分阶段 CUDA 和融合 CUDA](course/execution.csv) 的增量峰值显存分别为 171.00、2.25、2.25 MiB，中位时延分别为 54.475、1.959、1.635 ms。分阶段实现已使用八位中间特征，并避免展开完整索引矩阵。继续融合能缩短时延，但要再压低峰值显存，还需缩小同时保留的特征范围。

### 7.2　融合时保留两次边界限制

设一维信号长度为 H，以 $C_H(t)=\min(H-1,\max(0,t))$ 表示复制边界。为简洁起见，下文省略下标 H。设 p 为输出位置，d 为代码中的反向采样位移，u 为逐通道卷积核的邻域偏移。在查表代码中，前一个模块的空间运算与下一个模块的位移相邻。先完成空间运算再移动特征图时，该通道在位置 p 读取的原始地址为

```math
a(p,d,u)=C\bigl(C(p+d)+u\bigr).\qquad (4)
```

若将两个偏移直接相加，地址变为 $C(p+d+u)$。当位移后的中心仍在图内时，两式相等。差别出现在中心越界、邻居又向图内移动的情形。

![两种地址计算在左边界的取值](course/boundary-rule.png)

**图 4　最小反例。** p = 0、d = −1、u = 1 时，先将中心限制到位置 0，再向右读取位置 1；直接合并偏移则读取位置 0。邻域值不同就可能改变后续层的输入。

二维情形对两个坐标分别使用式 (4)。在融合内核中，每个 CUDA 半线程束处理一个像素的 16 个通道。各线程读取本通道的九个邻居，完成逐通道查表、残差相加与限幅，再在线程间交换通道值，执行逐点查表。该实现省去向全局显存写出完整的中间 DW 图。

**四路旋转与整数聚合。** 四路推理原本将输入旋转 0°、90°、180° 和 270°，再分别逆旋转结果。融合内核在原图坐标系内计算各路响应。例如，逆时针旋转 90° 的路上，位移 (dy, dx) 映射为 (dx, −dy)。3 × 3 邻域的表号按同一方向重排。对四倍超分，还需重排 4 × 4 子像素相位；否则灰度去噪可能完全正确，超分图像的像素位置却会错位。

发布模型的采样步长均为 2 的整数次幂，最大为 64。将插值结果乘以 64 即可用整数精确表示。若第 i 条曲线的首值为 $a_i$，将中心化后的整数查询值记作 $g_i(x)=64(f_i(x)-a_i)$，则聚合结果为

```math
y=\mathrm{round}\biggl(\frac{\sum_i g_i(x_i)+64\sum_i a_i}{64m}\biggr),\quad m\in\{9,16\}.\qquad (5)
```

其中 m 是参与平均的查询数。首值补偿在取整前完成，累加使用 32 位整数，遇到半整数时取最近的偶数。该处理使融合内核和分阶段计算保留相同的查表与取整次序。

**边界误差的传播范围。** 考虑左侧边界，记第 k 个空间模块所有通道的最小横向采样位移为 $d_k^-$，用 $w_k$ 表示从图像左边界起可能发生差异的列数。两条路径共用相同输入，故 $w_0=0$。一次 3 × 3 空间运算最多把已有差异向内扩展一列。如果前一层没有差异，则新增差异只可能来自本层越界的中心。故可取如下保守上界：

```math
w_k=\max\bigl(0,w_{k-1}+\mathbf{1}_{w_{k-1}>0}-d_k^-\bigr).\qquad (6)
```

右侧边界将位移取反，上下边界使用纵向分量。逐点混合不会扩大空间范围。取四个方向的最大值即可覆盖四路合成输出。该界只依赖网络偏移，不需要读取图像。取整、限幅与不同路径间的抵消会使实际误差范围更窄。

### 7.3　固定缓存上限下的分带算法

将整幅图像沿高度切成互不重叠的输出行带。设某层只需计算半开区间 $[a,b)$，该层纵向偏移的最小和最大值分别为 $d^-$ 和 $d^+$。式 (4) 对中心坐标单调，3 × 3 邻域的半径为 1，因此前一层必须提供的连续行区间为

```math
\bigl[\max(0,C(a+d^-)-1),\ \min(H,C(b-1+d^+)+2)\bigr).\qquad (7)
```

右端点加 2 同时包含一个邻域半径和半开区间的端点转换。从输出层递推到输入层，所有截断均以**整幅图像**为边界。相邻行带之间虽有重复计算，但不会在内部接缝处复制像素。

![不同边带规则下的实际逐层行范围](course/intervals.png)

**图 5　去噪模型一个旋转方向上的依赖区间。** 目标输出为第 1080 至 1099 行。统一半径需要在第一层保留 104 行；逐层按最大绝对位移对称扩展需要 58 行；使用有符号极值只需 52 行。区间坐标来自[公开偏移与回推结果](course/intervals.csv)。

记 $D(j)$ 为计算前 j 行输出所需的最少隐藏层总行数。对最后一条输出带 $[i,j)$，令第 k 层待计算区间为 $[L_k(i),U_k(j))$。设每个工作缓冲区最多容纳 B 行，各层均需满足 $U_k(j)-L_k(i)\le B$。原始输入常驻显存，不计入隐藏层行数。在所有通道共同保留一个连续行区间、各带独立求值的条件下，以计算的隐藏层总行数为目标：

```math
D(0)=0,\qquad D(j)=\min_{0\le i\le j-1}\biggl[D(i)+\sum_k\bigl(U_k(j)-L_k(i)\bigr)\biggr].\qquad (8)
```

最小值只在满足行数上限的起点中选取。由于左右端点都单调，随 j 增加，超过行数限制的起点构成一个只向前移动的前缀。把仅由终点 j 决定的上端点之和移到最小值之外，剩余候选的排序键即 $D(i)-\sum_k L_k(i)$。若较晚起点的值更小，它失效的时间也更晚，较早的候选便可删除。

用单调队列维护候选起点。每个起点至多入队、出队各一次，K 层、高 H 的图像在每个方向的规划复杂度为 $O(KH)$。总行数相同时，优先采用行带数较少的切分。[单元测试](shiftpack/test_bands.py)在小图上枚举全部切分，核对最少行数和带数。最少计算行数与最短运行时间是两个目标，后者还受 CUDA 内核启动次数影响。

**个人改进的代码位置。** 式 (4)–(8) 为本项目的推导，编号接续原论文的三条公式。

| 本节公式 | 文件及行号 | 实现要点 |
|---|---|---|
| 式 (4) 与四路相位 | [pullback.cu:21–83](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.cu#L21-L83)、[pullback.py:50–57](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.py#L50-L57) | 位移中心与邻域分别截断，重排方向及子像素输出 |
| 式 (5) 整数聚合 | [codec.py:41–52](shiftpack/codec.py#L41-L52)、[pullback.cu:3–17](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.cu#L3-L17) | 插值结果放大 64 倍，补偿首值后求平均并取整 |
| 式 (6) 误差上界 | [support.py:9–15](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/support.py#L9-L15) | 从各方向偏移极值递推边带宽度 |
| 式 (7) 区间回推 | [bands.py:5–20](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/bands.py#L5-L20) | 从输出端计算每个模块的上下边界 |
| 式 (8) 最少计算行数 | [bands.py:23–53](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/bands.py#L23-L53)、[pullback.py:79–131](https://github.com/debug-zhuweijian/ShiftLUT/blob/f96937f82dc4f95031e4f4e3e228de8ce45cca8b/shiftpack/pullback.py#L79-L131) | 单调队列选择分带，两个缓冲区交替读写 |

### 7.4　边界误差与逐值验证

直接与作者 `inference` 函数比较的 195 组实验包括 80 组去噪、两种亮度协议下的 58 组去伪影和三档模型的 57 组超分。另用种子 1、2 在 Set12、BSD68、Kodak24 复测 208 组去噪，以[原始查找表的缓存实现](shiftpack/runtime.py#L52-L87)为参考。各路径共用相同输入，在最终裁剪到 [0,255] 之前逐通道比较。重复输入和不同模型分别计为实验条件。

**表 4　直接合并偏移的误差及传播范围。** 误差宽度从图像最外圈起算，以输入像素为单位。超分输出按放大倍数折回输入尺度。理论上界来自式 (6)，末列为 48 行预算下双重截断分带输出相对分阶段 CUDA 的最大绝对误差。

| 模型 | 组数 | 单次截断差异率 | 最大绝对差 | 理论宽度 | 观测宽度 | 分带最大误差 |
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

![403 组逐值比较：flat 为单次截断，max exact 为三条保留边界次序的路径中最大绝对差](course/run-pbfull.png)

[48 行预算下的独立验证截图](course/run-pbbound.png)　[两组额外噪声种子的运行截图](course/run-repeat.png)　[复测逐图数据](course/repeat.csv)

### 7.5　4K 去噪的显存与时延

为检验高分辨率下的工作区开销，按文件名顺序循环取 Kodak24 的 500 × 500 图像拼成 5 行 8 列，截取左上角 3840 × 2160 区域，加标准差 15 的高斯噪声，种子为 123。这张拼接图仅用于测量性能。

三种分带规则共用同一 CUDA 内核和式 (8) 的规划器。**统一半径**在同一方向的所有层共用一个最大绝对位移；**逐层对称**按该层的最大绝对位移向两侧扩展；**方向回推**直接使用该层的正负极值。每条路径先预热两次，再轮换执行顺序，计时前后同步 CUDA。表中为 14 次测量的中位数和四分位区间。峰值为单次推理相对调用前的 PyTorch 已分配显存增量，包含输出张量；输入、常驻表、首次编译与可复用的调度计划均在测量前准备。

**表 5　3840 × 2160 灰度去噪的同机对照。** 行带数和特征行数为四个旋转方向之和。整图路径一次处理一个方向。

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

**相同缓存下的重算量。** 每个缓冲区限存 64 行时，两条路径的增量峰值均为 39.14 MiB。方向回推比逐层对称少算 24,884 行（18.80%），14 次配对测量均更快，按未取整的中位数计算，时延降低 **18.84%**。上限放宽到 160 行后，中位时延降幅缩小至 3.35%。行带变高时，重复计算的边带所占比例随之减小。

**显存与时延的权衡。** 整图融合耗时最短。改用 160 行方向回推后，峰值从 285.64 MiB 降到 50.39 MiB，降幅 82.36%，中位时延增加 14.87%。单张灰度图需要两个八位、16 通道的特征缓冲区和一个浮点输出，主要开销为 $32BW+4HW$ 字节。即使继续压低行数 B，完整的 4K 输出仍占 31.64 MiB。

![RTX 3080 上的实测记录：256 × 256 和 3840 × 2160 去噪时延、峰值显存与输出误差](course/run-pbbench.png)

## 8　总结

用作者发布的查找表复现三类图像复原任务时，去噪结果与原论文保留两位小数的 PSNR 一致，四倍超分辨率的差距小于 0.01 dB。JPEG 去压缩伪影的复现表明，亮度转换方式会同时改变输入和参考图，比较 PSNR-B 前需要统一这一条件。

在复现基础上，我将位移并入查表地址，并保留先限制中心、再限制邻域的次序。403 组实验中，融合输出与各自参考路径逐值一致。对本机的 4K 灰度去噪负载，显存充足时整图融合最快；缓存受限时，按各层的实际位移方向划分行带，可以在相同的空间内减少重复计算。

## 参考文献

1. Zeng X., Yu Y., Xiong S., et al. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf). CVPR, 2026, 29959–29968.
2. Wu B., Wan A., Yue X., et al. [Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions](https://doi.org/10.1109/CVPR.2018.00951). CVPR, 2018.
3. Qararyah F., Azhar M. W., Maleki M. A., Trancoso P. [Fusing Depthwise and Pointwise Convolutions for Efficient Inference on GPUs](https://doi.org/10.1145/3677333.3678153). 2024.
4. Zhuang W., Hascoet T., Chen X., et al. [Convolutional Neural Networks Inference Memory Optimization with Receptive Field-Based Input Tiling](https://doi.org/10.1561/116.00000015). APSIPA Transactions on Signal and Information Processing, 2023, 12(1).
5. Majurski M. P., Bajcsy P. [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). Journal of Research of the National Institute of Standards and Technology, 2021, 126.
