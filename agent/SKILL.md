---
name: shiftlut-literature
description: 用 OpenAlex 与 DeepSeek Flash 检索图像复原查找表、空间位移、算子融合与分块推理研究，追踪每条引用的查询来源。
---

# 文献检索、反馈与复放

在仓库根目录执行 `python agent/run.py --replay`。离线模式用[模型回答](response.json)和[本次检索记录](trace.json)生成 `results/agent/raw.md`，再应用[文字校订](copyedits.json)生成 `results/agent/replay.md`。程序检查父节点选择、题录来源、评分和引用编号，最后将复放结果与[提交稿](../related_work.md)逐字比较。

## 在线检索

1. 在 [run.py](run.py) 修改 `TOPIC` 和检索主题词，运行 `python agent/run.py`。在当前进程配置 `DEEPSEEK_API_KEY` 或按隐藏提示输入。在线运行消耗调用者的 API 额度。OpenAlex 接收检索词，DeepSeek 接收研究问题及公开题录与摘要片段。
2. [search.py](search.py) 每次取前六项，优先匹配题名，缺少摘要时才扩大检索范围。以 DOI 或 OpenAlex 作品编号合并。只有具备摘要和 DOI 且命中主题词的论文进入候选集。每个 P 编号对应一条候选的题名、年份、DOI 和 OpenAlex 链接。
3. `results/agent/` 保存完整公开检索证据 `evidence.json`、检索树 `trace.json`、初稿 `draft.json`、复核稿 `response.json` 和程序排版的 `related_work.md`。新的联网检索会刷新这个目录；定稿与上次记录保存在仓库中。
4. 再次对照本次已下载的摘要时，可运行 `python agent/run.py --revise`。对具体疑点做校勘时，执行 `python agent/run.py --feedback agent/review.txt`。传入的 UTF-8 文件将发送给模型，只写可以公开的技术意见。

## 检索树如何选择下一步

[李宏毅《机器学习》2026 春 HW2，第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf#page=28) 采用 [AIDE](https://arxiv.org/abs/2502.13138) 的方案树。原作业让模型生成、执行和改进图像分类程序。这里保留方案树、评价器、搜索策略和反馈，节点改为检索方案，执行器只接受查询词并调用 OpenAlex。

| 操作 | 本次执行 |
|---|---|
| draft | N0 定位论文。N1–N3 各执行一条对照查询和模型给出的查询，覆盖查表复原、位移融合、分块三条线。 |
| evaluate | 仅对未见过的候选计分。若新增 n 篇论文覆盖 k 个主题，得分为 2k + min(n,4)。词项匹配用于安排检索顺序，不评价论文质量。 |
| improve | 在尚未扩展的叶节点中选择最高分，同分选较早者。把父节点、当前树和候选题名交给模型，生成下一组检索词。 |
| debug | 除修复节点外，零新增叶节点优先获得一次查询改写。N4 的两条查询没有带来新候选，N5 改写查询后检出 P53（ShiftLIC）。 |
| summarize | 四轮扩展结束后，模型根据候选摘要起草综述。对模型初稿的来源复核和技术校勘分别记在 `calls` 中。 |

可沿 `trace.json` 的 `tree → hits → sources` 查看某篇论文来自哪一分支，再按 `searches[].reason` 找到该节点各条请求返回的 DOI。N6 找到的 P63 说明位移接逐点卷积已有先例；N2 找到的 P15 讨论了 GPU 融合。由此，实验将位移次序、融合执行和行预算分别设为可变因素。
