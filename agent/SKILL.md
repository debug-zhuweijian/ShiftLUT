---
name: shiftlut-literature
description: 用 OpenAlex 与 DeepSeek Flash 检索图像复原查找表、空间位移、算子融合与分块推理研究，追踪每条引用的查询来源。
---

# 文献检索、反馈与复放

## 离线复放

在仓库根目录执行 `python agent/run.py --replay`。需要 Python 和 `requests`，无需 API 密钥。

1. 程序用[检索记录](trace.json)核对扩展次序、评分和题录来源，检查[模型原稿](response.json)中的引用编号，并排版为 `results/agent/raw.md`。
2. 按[技术校订记录](copyedits.json)逐项替换，生成 `results/agent/replay.md`，再与[提交稿](../related_work.md)逐字比较。

追溯来源时，在 `sources` 中按 P 编号取 DOI，再在 `tree[].new` 找到首次命中的节点。查看 `searches` 中 `reason` 为该节点且 `ids` 包含该 DOI 的查询。例如，N6 的查询 `spatial shift convolution indexing` 找到了 P63。该文[第 2.1 节](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wu_Shift_A_Zero_CVPR_2018_paper.pdf#page=3)提出由逐点卷积直接读取移位后的地址。

## 在线检索

运行 `python agent/run.py` 重新检索 ShiftLUT。要调整检索问题，可修改 [run.py](run.py) 中的 `TOPIC` 和主题词。在线命令会消耗 DeepSeek API 额度。可在当前进程配置 `DEEPSEEK_API_KEY`，或在终端按隐藏提示输入。OpenAlex 接收检索词，DeepSeek 接收研究问题、公开题录、摘要片段及反馈。

[search.py](search.py) 每条查询先取至多 6 条题名匹配结果；若均无摘要，再扩大检索范围。按 DOI 或 OpenAlex 作品编号去重后，有 DOI、摘要且命中主题词的记录进入候选集。

程序将本轮题录和摘要、检索树、初稿、复核稿和排版结果依次保存为 `results/agent/` 下的 `evidence.json`、`trace.json`、`draft.json`、`response.json` 和 `related_work.md`。重新联网检索会覆盖这些文件。基于本轮结果继续复核时可选：

- `python agent/run.py --revise`：根据候选摘要重新复核初稿。
- `python agent/run.py --feedback agent/review.txt`：按[审读意见](review.txt)校勘复核稿。传入的 UTF-8 文件会发给模型，只写可公开的内容。

## 检索树如何选择下一步

[李宏毅《机器学习》2026 春 HW2，第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28) 采用 [AIDE](https://arxiv.org/abs/2502.13138) 的方案树。原作业让模型生成、执行和改进图像分类程序。这里保留方案树、评价器、搜索策略和反馈，节点改为检索方案，执行器只接受查询词并调用 OpenAlex。

- **生成与执行**：N0 定位目标论文。N1–N3 各执行一条固定对照查询和模型提出的查询。后续方案依据父节点、当前检索树和已有题名生成。
- **评分与扩展**：若该节点新增的 n 条候选共覆盖 k 个主题，得分为 `2k + min(n, 4)`。在尚未扩展的叶节点中选最高分，同分选较早建立者。零新增的非修复节点优先获得一次改写查询的机会。
- **生成综述**：四轮扩展后，模型依据题名和摘要起草、复核综述。可在 `calls` 中查看各轮调用及按审读意见校勘的记录。
