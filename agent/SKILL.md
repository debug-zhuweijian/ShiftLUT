---
name: shiftlut-literature
description: 用 DeepSeek 和 Crossref 检索 ShiftLUT 的相关工作，比较算子融合的边界取值与分带推理的重算代价。
---

# ShiftLUT 文献检索

## 复放已发布的综述

在仓库根目录执行：

```powershell
python -m pip install requests
python agent/run.py --replay
```

程序按[检索树](trace.json)中的种子与命中记录复算选点和得分，检查[定稿](response.json)的引用，再生成 `results/agent/replay.md`，与[综述](../related_work.md)逐字比较。此命令不联网。核查一条引用时，可从定稿中的 `refs` 找到检索树的 `sources` 条目，按 DOI 回查 `queries`，按 `read` 打开原文。

## 重新检索

```powershell
python -m pip install requests PyMuPDF
python agent/run.py
```

使用 Python 3.9 或更高版本。配置环境变量 `DEEPSEEK_API_KEY` 或在终端按隐藏提示输入。在线运行消耗 API 额度。DeepSeek 接收研究问题、公开检索词、论文片段、报告中对应的方法和审读意见，Crossref 接收题名或 DOI。

新一轮的题录与原文片段、检索树、初稿、定稿和综述保存在 `results/agent/`，会替换上次运行的同名文件。只重做写作时，给命令加 `--synthesize`；复核本轮初稿用 `--revise`；按补充意见校订定稿用 `--feedback 文件路径`，文件须为可公开的 UTF-8 文本。

## 选点规则

[2026 春机器学习 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28) 的 [Colab 示例](https://colab.research.google.com/drive/1hAT97f4GmBQFpWKHiRymIDJiXEsPlXS1?usp=sharing)搜索图像分类方案。这里把节点换成检索方案，保留起草、执行、评价、改进和修复的循环。

- [Agent](run.py) 共执行八步。前四步各起草一个独立方案。此后每步以 0.5 的概率尝试修复一个随机失败叶节点；若不修复，从全部有效节点中选最高分继续改进。没有有效节点时重新起草。
- [执行器](search.py) 只解析 `title` 和 `web` 调用。前者用 Crossref 核对题录，后者用 DeepSeek 搜索。另用 DeepSeek 抓取论文页面，并读取指定 PDF 页。
- 评价器按主题筛选题录。若本步命中 `h` 篇，新增相关题录 `n` 篇，覆盖 `k` 个主题，得分为 `4k + min(n, 3) + round(3n / max(h, 1))`。没有新增题录的节点进入修复候选。
- [综述生成器](review.py) 只使用有摘要或原文片段的记录。选点得分决定后续检索方向，写作时也可引用已有原文的背景论文。
