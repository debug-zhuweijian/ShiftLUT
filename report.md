# ShiftLUT：基于空间位移增强查找表的高效图像复原

**人工智能开源软件开发与管理 · 论文复现与改进**

[原论文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf)　[作者仓库](https://github.com/Sailor-t/ShiftLUT)　[相关工作综述](related_work.md)　[实验数据](course/)

## 1　原论文总结

### 1.1　论文信息

Xiaolong Zeng、Yitong Yu、Shiyao Xiong、Jinhua Hao、Ming Sun、Chao Zhou、Bin Wang，[ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html)，CVPR 2026 主会，第 29959–29968 页 [1]。

作者于 2026 年 3 月 3 日提交[首版代码](https://github.com/Sailor-t/ShiftLUT/commit/6f4bb607538b87239a806285c10fc3f135775977)。本次复现使用作者发布的五套查找表，评测图像去噪、JPEG 去压缩伪影和四倍超分辨率。

### 1.2　现有方法遇到的困难

查找表（LUT）方法通过增加表项或堆叠更多层扩大感受野，代价是更大的存储或计算开销。例如，四个 8 位像素联合索引一张表需要 $256^4$ 种地址组合；拆成四张一维表只需 $4\times256$ 个表项，却难以直接描述像素间的相互作用。

### 1.3　ShiftLUT 的解决思路

ShiftLUT 让不同通道从不同空间位置读取特征，再将其混合。这样，每张表仍以单个数值为索引，输出却能利用更大邻域的信息。

### 1.4　原论文贡献（Contributions）

[原论文引言](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=2)列出了三项贡献：

1. **可学习空间位移（LSS）。** 通过逐通道空间位移显著扩大感受野，无需为更大的邻域增加查找表维度。
2. **非对称双分支架构。** 减少传统对称结构中低位分支的冗余计算，把更多计算资源分配给信息更丰富的高位分支。
3. **误差有界自适应采样（EAS）。** 为各子表自动选择采样步长，在尽量保持复原质量和推理速度的同时减少存储开销。

## 2　原论文方法与实现

### 2.1　网络结构与方法流程

![ShiftLUT 的非对称双分支、可学习空间位移和误差有界自适应采样](course/pipeline.png)

**图 1　ShiftLUT 网络结构与三项创新。** 图中编号对应第 1.4 节。（a）以 Set5 的 *butterfly* 四倍超分辨率为例；（b）箭头从输出位置指向各通道的采样位置；（c）稀疏节点预插值后写入缓存。位拆分、位移与表值用于说明计算过程。据[原论文图 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf#page=3)重绘，省略残差支路与旋转集成。

两路输入分别经过标准 3 × 3 卷积，浅层特征相加后进入主干。每个 Shift-Block 依次执行空间位移（LSS）、逐点通道混合（PW）和 3 × 3 逐通道卷积（DW）。超分辨率的 S、M、L 模型分别堆叠 0、1、7 个这样的模块，最后通过像素重排放大图像。

### 2.2　可学习空间位移：通道如何取得邻域信息

普通逐点卷积只能混合同一位置的通道值。设输入特征为 $F$，通道数为 $C$。ShiftLUT 的预测网络 $\mathcal{O}$ 在第一阶段训练时为每个通道生成一对连续位移，再按位移平移特征。原论文式 (1)、(2) 分别定义位移预测和特征平移：

```math
\{(\Delta x_c,\Delta y_c)\}_{c=1}^{C}=\mathcal{O}(F)\qquad (1)
```

```math
F'_c(x,y)=F_c(x-\Delta x_c,y-\Delta y_c).\qquad (2)
```

第一阶段通过双线性采样联合训练预测器和主干。随后逐层、逐通道计算位移的样本均值并取整。第二阶段移除预测器，用固定整数位移继续训练主干，推理时直接按索引取值。

以图 1(b) 为例，通道 1 的位移取整后为 (2, 1)，通道 2 为 (−1, 2)。同一输出位置 $(x,y)$ 分别从 $(x-2,y-1)$ 和 $(x+1,y-2)$ 读取特征。随后的逐点卷积就能混合这两个位置的信息。

### 2.3　非对称双分支：低位分支为何只保留一层

原论文图 4 显示，在两条分支等深的网络中，低位分支的深层激活大多为零。因此作者只让低 2 位通过一次空间卷积，随后将其与高 6 位的浅层特征相加。后续主干处理融合结果。

图 1(a) 中的示例像素为 173，二进制高 6 位对应 43，低 2 位对应 1。公开程序先把像素减去 128，再对 4 做向下整除和取余，得到高位特征 11 和低位特征 1。减去的 128 恰好是 4 的倍数，所以低位不变。

原论文第 3.3 节的消融实验中，对称与非对称网络在五套超分数据上的平均 PSNR 均为 28.19 dB，SSIM 分别为 0.8016 和 0.8014。简化低位分支后，作者测得的推理时延从 164 ms 降到 84 ms。

### 2.4　误差有界自适应采样：不同子表需要多少节点

**离线制表。** 枚举卷积模块的输入，记录每对输入、输出通道之间的映射。设密表为 $T$，合法地址集合为 $I$，步长 $s$ 下的线性插值为 $Q_s(i)$。原论文第 3.4 节从不超过输入范围的 2 的整数次幂中，逐表选出满足误差阈值 $\varepsilon$ 的最大步长：

```math
\begin{aligned}
&S=\{2^k\mid k=0,1,\ldots,K_{\max}\},\\
&\max_{s\in S}\;s \quad \text{s.t.}\quad E(s)<\varepsilon,\\
&E(s)=\frac{s}{s-1}\,\mathbb{E}_{i\sim I}\!\left[\left|Q_s(i)-T[i]\right|\right],\quad s>1.
\end{aligned}\qquad (3)
```

步长 1 表示保留密表，插值误差为零。程序将其作为初值，只对更大的步长计算加权误差。图 1(c) 中，地址 2 和 4 的表值分别为 7 和 3。步长为 2 时，地址 3 的插值为 5，与密表值 6 相差 1。能否采用该步长取决于全部合法地址上的平均误差。

**在线推理。** 原论文图 2(c) 所示的方法先把稀疏节点之间的插值结果写入共享缓存，随后各像素直接查缓存。公开 Python 版的 `Query` 则在查询时读取相邻节点并插值。两者使用同一插值关系，执行时机不同。

## 3　原论文公式与源代码对照

### 3.1　公式、文件名及行号

下表以去噪分支说明三项任务的共用结构，单列超分辨率输出头。行号对应[添加公式注释的提交](https://github.com/debug-zhuweijian/ShiftLUT/commit/be7cf362ff58627caa4da6f467922abd69846fb0)。

| 原文位置 | 文件及行号 | 变量或计算 |
|---|---|---|
| 式 (1) 生成位移 | [Net_train/denoising/model_1.py:198–230](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L198-L230) | `conv_mlp` 输出 2C 个值，`accum` 按样本收集 |
| 式 (2) 连续平移 | [model_1.py:231–249](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_1.py#L231-L249) | 将偏移按图像宽高归一化，使用 `grid_sample` 双线性采样 |
| 式 (1) → 式 (2) 的固化 | [eval_offset.py:89–92](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/eval_offset.py#L89-L92)、[model_2.py:217–222](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L217-L222) | 保存逐样本位移，沿样本轴取均值并取整 |
| 式 (2) 整数平移 | [model_2.py:205–215](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/Net_train/denoising/model_2.py#L205-L215)、[LUT_test/denoising/model_LUT.py:144–155](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L144-L155) | 第二阶段的固定平移与部署查表都采用复制边界 |
| 式 (3) 计算误差 | [net2LUT.py:101–118](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L101-L118) | `Query` 读取相邻采样节点，`cal` 对 64 个地址的绝对误差求均值 |
| 式 (3) 选择步长 | [net2LUT.py:120–161](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/net2LUT.py#L120-L161) | 按输入、输出通道对分别选择步长，保存节点和 JSON 元数据 |
| 式 (3) 的插值函数 | [model_LUT.py:15–31](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L15-L31) | 稀疏文件中两端节点已经相邻，取余得到插值权重 |
| 图 2(a) DW 与 PW | [model_LUT.py:49–76](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L49-L76)、[96–103](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L96-L103) | 先分别累加 9 个空间位置或 16 个通道的查询结果，再求平均取整 |
| 图 2(a) 双分支与输出 | [model_LUT.py:137–142](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L137-L142)、[157–202](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/denoising/model_LUT.py#L157-L202)、[sr/model_LUT.py:171–193](https://github.com/debug-zhuweijian/ShiftLUT/blob/be7cf362ff58627caa4da6f467922abd69846fb0/LUT_test/sr/model_LUT.py#L171-L193) | 低位只在首层汇入；四路逆旋转后求和；超分辨率另做残差相加与像素重排 |

### 3.2　从公式到程序的三个细节

- **式 (1) 的通道次序。** `conv_mlp` 输出形状为 `[N, 2C, 1, 1]`，前 C 项是纵向位移，后 C 项是横向位移。例如 16 个通道对应 32 个预测值。
- **式 (2) 的符号。** 论文描述特征向哪里移动，程序记录输出点去哪里取样。向右平移 2 个像素时，输出列 x 读取输入列 x−2，因此 `grid_sample` 的横向采样增量为负。
- **式 (3) 的判定条件。** `cal` 在 0 至 63 的地址上计算平均绝对误差。`save_LUT` 把系数移到阈值一侧，按 `cal(data, 1, s) < EPS * (1 - 1/s)` 判断是否接受该步长。

## 4　项目安装与运行

### 4.1　实验环境与依赖

复现环境为 Windows 11、GeForce RTX 3080、Python 3.9.21 和 PyTorch 2.6.0+cu126，批量为 1。以下命令在 PowerShell 中依次执行。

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

[下载脚本](shiftpack/prepare.py)从三个固定版本的仓库获取 152 张参考图和 19 张配对低分辨率图，并检查文件长度、数量与可读性。离线准备时，按下表放入仓库的 `data/` 目录。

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

**模型版本。** `net2LUT.py` 对 6 位输入仅测试 2、4、8、16 四种稀疏步长，而作者发布的去噪表还含有 5 条步长 32 和 1,077 条步长 64 的曲线。因此复现直接读取[发布文件](https://github.com/Sailor-t/ShiftLUT/tree/c5db332fa168386296a1b05fd443a70d0ccae184/LUT_test/LUTs)中的 JSON、NPZ 和 `offset.npy`。`build` 将五套表转换为本地推理程序使用的 `results/*.slp` 文件，并核对查询结果。单元测试覆盖整数编码、边界取值和行带划分。

### 4.3　原论文复现命令

```powershell
python -m shiftpack.evaluate --group dn
python -m shiftpack.evaluate --group jpeg
python -m shiftpack.evaluate --group jpeg_y
python -m shiftpack.evaluate --group sr
```

`dn` 复现灰度去噪，`jpeg` 和 `jpeg_y` 分别采用两种亮度协议，`sr` 依次运行三档超分模型。逐图输出写入 `results/`，本次实验的记录保存在 [course/](course/)。

### 4.4　个人改进的运行命令

第 6 节的 CUDA 内核在首次运行时由 [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 编译。需安装兼容 CUDA 12 的 NVIDIA 驱动，并确保系统能加载 NVRTC。

```powershell
python -m pip install cuda-python==12.6.2.post1
python -m shiftpack.evaluate --group repeat
python -m shiftpack.compare
python -m shiftpack.support
python -m shiftpack.profile
```

`repeat` 追加种子 1、2 的去噪复测。`compare` 生成逐值比较和分距离统计，`support` 据此检验误差范围，并在每个缓冲区限存 48 行时核对输出。`profile` 测量时延和显存。

## 5　原论文复现与结果分析

[评测程序](shiftpack/evaluate.py#L73-L127)对同一输入分别调用[作者的推理函数](shiftpack/runtime.py#L90-L101)和本地缓存查表实现。三项任务的输出在最终裁剪到 0–255 之前均逐值一致。图像质量指标由[原仓库函数](common/utils.py)逐图计算后取算术平均。

### 5.1　灰度图像去噪

在 Set12 和 BSD68 上添加标准差为 15 的高斯噪声。模型接收取整后的带噪像素，残差与未裁剪的输入相加。计算表 1 中的带噪图像的峰值信噪比（PSNR）时，先把带噪像素裁剪到 0–255。两套数据的复原 PSNR 保留两位小数后均与原论文表 2 一致。

**表 1　灰度去噪结果。** PSNR 单位为 dB，SSIM 为结构相似性指数。[逐图数据](course/dn.csv)

| 数据集 | 图数 | 裁剪后输入 PSNR | 复原 PSNR | 复原 SSIM | 论文 PSNR |
|---|---:|---:|---:|---:|---:|
| Set12 | 12 | 24.7036 | 32.4258 | 0.8912 | 32.43 |
| BSD68 | 68 | 24.8142 | 31.3210 | 0.8740 | 31.32 |

![灰度去噪实测截图：80 张图的输入、复原质量与逐值差异](course/run-dn.png)

### 5.2　JPEG 去压缩伪影

LIVE1 提供 RGB 图像，而[作者的评测加载器](LUT_test/deblocking/data_ddp_deblocking.py#L162-L176)接收二维图像。为确定亮度转换对复现结果的影响，我用两种方式生成灰度图，再以质量因子 10 进行 JPEG 编解码。两组实验使用相同模型和 OpenCV 编解码器。

**表 2　同一批图像采用不同亮度转换的结果。** 各列单位均为 dB。

| 转换方式 | 输入 PSNR-B | 复原 PSNR-B | 复原 PSNR |
|---|---:|---:|---:|
| [Pillow 全范围灰度](course/jpeg.csv) | 24.5669 | 28.0352 | 28.2341 |
| [作者函数转换的 Y（16–235）](course/jpeg_y.csv) | 25.3293 | 28.9608 | 29.1528 |

原论文表 3 采用考虑块效应的 PSNR-B。按[作者提供的转换函数](common/utils.py#L99-L120)提取 Y 通道后，复原 PSNR-B 为 **28.9608 dB**，与论文的 28.96 dB 一致。两组结果相差 0.9256 dB，原因是亮度转换同时改变了编码输入和参考图。[全范围灰度运行截图](course/run-jpeg.png)

![LIVE1 亮度通道复现实测截图：PSNR-B 从 25.3293 dB 提高到 28.9608 dB](course/run-jpy.png)

### 5.3　四倍超分辨率

使用 Set5 和 Set14 的低分辨率输入及配对高清参考图，在 Y 通道评价。输入基准为双三次插值放大图。PSNR 在四周各裁去 4 个像素后计算，SSIM 按作者脚本在未裁边图像上使用 11 × 11 高斯窗。

**表 3　四倍超分辨率结果。** PSNR 单位为 dB，末列取自原论文表 1。[逐图数据](course/sr.csv)

| 模型与数据集 | 图数 | 输入 PSNR | 复原 PSNR | 复原 SSIM | 论文 PSNR |
|---|---:|---:|---:|---:|---:|
| S，Set5 | 5 | 28.4290 | 30.4943 | 0.8608 | 30.50 |
| S，Set14 | 14 | 26.0851 | 27.5357 | 0.7522 | 27.54 |
| M，Set5 | 5 | 28.4290 | 30.7689 | 0.8682 | 30.77 |
| M，Set14 | 14 | 26.0851 | 27.7350 | 0.7581 | 27.74 |
| L，Set5 | 5 | 28.4290 | 31.3229 | 0.8799 | 31.33 |
| L，Set14 | 14 | 26.0851 | 28.1001 | 0.7689 | 28.11 |

三档模型在两套数据上的 PSNR 与原论文表 1 的绝对差均小于 0.01 dB。从 S 换为 L，平均 PSNR 在 Set5 上提高 0.83 dB，在 Set14 上提高 0.56 dB。图 2(c) 可见，L 模型恢复了蝶翼斑纹的轮廓，但部分细纹仍较参考图平滑。

![超分辨率实测截图：sr0、sr1、sr7 分别对应 S、M、L](course/run-sr.png)

### 5.4　复原效果对比

![去噪、JPEG 去压缩伪影与四倍超分辨率的局部细节和单图指标](course/reconstruction.png)

**图 2　三类任务的输入、复原结果与参考图。** 橙框标出相同位置，右下角为 3 倍放大图。各行分别比较屋檐边缘的噪声、头盔编号附近的块效应和蝶翼纹理。图中数值按各任务的整图评测规则计算。超分辨率的输入列为双三次插值结果，复原列采用 ShiftLUT-L。

## 6　个人改进：保持输出一致的显存受限推理

保持预训练查找表和位移不变，我针对两个问题改写了 ShiftLUT 的推理程序：融合算子时怎样保持图像外缘的取值，分带计算时怎样减少相邻行带的重复工作。

### 6.1　融合查表时的边界处理

Shift [2] 指出，后续的逐点卷积可以直接按移位后的地址取值。Qararyah 等 [3] 将逐通道卷积与逐点卷积合并成一个内核，减少了中间结果的写回。我把位移并入**前一层**的 3 × 3 邻域查表，省去单独生成移位特征图的步骤。

采样中心和邻点都可能越界。设输出位置为 $p$，反向采样位移为 $d$，邻域偏移为 $u$，用 $C$ 将坐标限制在图像范围内。直接合并偏移会读取 $C(p+d+u)$。[融合内核](shiftpack/pullback.cu#L21-L63)保留复制边界的原始次序，先限制中心，再限制邻点，读取 $C(C(p+d)+u)$。

![两种地址计算在左边界的取值](course/boundary-rule.png)

**图 3　左边界上的反例。** 中心向左越界一格、邻点向右偏移一格时，单次截断读位置 0，双重截断读位置 1。

### 6.2　按位移方向反推行带范围

分块推理 [4, 5] 用重叠边带保留接缝处所需的上下文，代价是重复计算。Occam [6] 从一行输出反推各层依赖，再划分网络层以减少片外传输。程然等 [7] 用动态规划选择满足存储约束的分块子图组合。这里固定网络层次，选择的是**输出图像的行切点**。

我将输出划为互不重叠的行带，分别为[四个旋转方向](shiftpack/pullback.py#L50-L94)规划计算。逐层对称扩展用最大绝对位移确定上下两侧的边带，方向回推则用各层有符号纵向位移的最小值和最大值分别确定上下界。两种方法都先限制采样中心，再向两侧各扩展一个邻点。

[分带程序](shiftpack/bands.py#L5-L53)要求每个特征缓冲区最多容纳 $B$ 行。在各带独立计算、各通道共用连续行区间的条件下，用动态规划选择切分位置，使各带计算的隐藏层总行数最少。

![不同边带规则下的实际逐层行范围](course/intervals.png)

**图 4　同一输出带的三种边带规则。** 以去噪模型的一个旋转方向为例，虚线之间为目标输出区间 [1080, 1100)。第一层采用全局统一半径时需 104 行，逐层对称时需 58 行，按方向回推只需 52 行。[逐层区间](course/intervals.csv)

### 6.3　输出一致性与运行代价

**边界误差。** [逐值比较](course/boundary.csv)中，第 5 节的 195 组实验以作者代码为参照（去噪 80 组、两种 JPEG 亮度处理共 58 组、三档超分模型共 57 组）。另用两个噪声种子[复测 208 组](course/repeat.csv)，以[原表缓存](shiftpack/runtime.py#L60-L87)为参照。共比较 103,589,512 个通道值，单次截断有 6,048,250 个值与参照不同。保留两次截断后，整图融合与固定带高分带推理均与参照逐值一致。

![单次和双重截断的绝对误差图及五个模型的分距离差异率](course/edge-profile.png)

**图 5　边界误差分布。** （a）ShiftLUT-L 对 *butterfly* 做四倍超分辨率时，每个像素取三个通道的最大绝对误差。两图共用平方根色标。（b）按距边界的输入像素数分组，曲线画至差异率首次降为零。[逐距离统计](course/distance.csv) · [逐值比较截图](course/run-pbfull.png)

**缓存与时延。** 上述分带按输入分辨率每 64 行切分一次。下面改为限制每个缓冲区的特征行数，由程序决定各带高度。在 48 行预算下，403 组分带输出均与分阶段 CUDA 逐值一致。[逐模型结果](course/support.csv) · [验证截图](course/run-pbbound.png)

时延测试使用 RTX 3080，对由 Kodak24 拼接的 3840 × 2160 灰度图去噪。各分带策略共用同一内核，预热两次后轮换测量 14 次，计时前后同步 CUDA。增量峰值显存包含输出，不含输入和常驻表。

![缓存行数对重算量及两种分带策略推理时延的影响](course/schedule.png)

**图 6　行数上限与推理开销。** （a）横轴采用对数刻度，纵轴为各空间模块输出行数之和相对整图的倍数；仅绘制可行配置。（b）标记为时延中位数，横线为四分位区间。[规划结果](course/budgets.csv) · [逐次计时](course/execution.csv) · [实测截图](course/run-pbbench.png)

每个缓冲区限存 64 行时，方向回推比逐层对称少算 **18.80%** 的特征行，中位时延从 398.52 ms 降至 323.46 ms，按未取整中位数计算降幅为 **18.84%**。两者增量峰值显存均为 39.14 MiB。上限放宽到 160 行后，时延降幅缩小至 3.35%。显存充足时，整图融合最快（200.39 ms），增量峰值为 285.64 MiB。

## 7　总结

使用作者发布的查找表，去噪和四倍超分辨率的 PSNR 与论文值相差均小于 0.01 dB。LIVE1 的对照实验说明，复现 JPEG 去压缩伪影的 PSNR-B 还需要统一亮度转换方式。推理优化中，保留中心和邻点的取值次序可以消除融合引入的边界误差；利用固定位移分别计算上下边带，则能在缓存受限时减少重复计算。

## 参考文献

1. X. Zeng, Y. Yu, S. Xiong, et al. [ShiftLUT: Spatial Shift Enhanced Look-Up Tables for Efficient Image Restoration](https://openaccess.thecvf.com/content/CVPR2026/papers/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.pdf). *CVPR*, 2026, 29959–29968.
2. B. Wu, A. Wan, X. Yue, et al. [Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions](https://doi.org/10.1109/CVPR.2018.00951). *CVPR*, 2018, 9127–9135.
3. F. Qararyah, M. W. Azhar, M. A. Maleki, et al. [Fusing Depthwise and Pointwise Convolutions for Efficient Inference on GPUs](https://doi.org/10.1145/3677333.3678153). *ICPP Workshops*, 2024, 58–67.
4. W. Zhuang, T. Hascoet, X. Chen, et al. [Convolutional Neural Networks Inference Memory Optimization with Receptive Field-Based Input Tiling](https://doi.org/10.1561/116.00000015). *APSIPA Trans. Signal Inf. Process.*, 2023, 12: e3.
5. M. Majurski, P. Bajcsy. [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). *J. Res. Natl. Inst. Stand. Technol.*, 2021, 126: 126009.
6. A. Gondimalla, J. Liu, M. Thottethodi, et al. [Occam: Optimal Data Reuse for Convolutional Neural Networks](https://doi.org/10.1145/3566052). *ACM Transactions on Architecture and Code Optimization*, 2023, 20(1): 1–25.
7. 程然, 王君鹏, 葛梦柯, 陈松. [基于分块子图的CNN推理任务划分与存储调度算法](https://mc.spacejournal.cn/article/doi/10.19304/J.ISSN1000-7180.2024.0220?viewType=HTML). 微电子学与计算机, 2025, 42(7): 21–29.
