"""Write Chinese review prose from retrieved records. Layout and references are deterministic."""

import re
from urllib.parse import quote

from search import CHENG

# The names and pagination of the proceedings version sometimes differ from Crossref.
# These overrides are applied only to retrieved and cited bibliographic records.
EDITIONS = {
    "10.1109/cvpr54509.2026.02795": "CVPR, 2026, 29959–29968",
    "10.52202/079017-2709": "NeurIPS, 2024, 37: 85340–85359",
    "10.1109/cvpr.2018.00951": "CVPR, 2018, 9127–9135",
    "10.1145/3677333.3678153": "ICPP Workshops, 2024, 58–67",
    "10.6028/jres.126.009": "J. Res. Natl. Inst. Stand. Technol., 2021, 126: 126009",
    "10.1561/116.00000015": "APSIPA Trans. Signal Inf. Process., 2023, 12: e3",
    "10.1145/3566052": "ACM Transactions on Architecture and Code Optimization, 2023, 20(1): 1–25",
    CHENG: "微电子学与计算机, 2025, 42(7): 21–29",
}


def bibliography(w):
    doi = w["doi"]
    title = " ".join(re.sub("<[^>]+>", "", w["title"]).split())
    title = title.replace("[", "［").replace("]", "］")
    authors = list(w["authors"])
    if doi != CHENG:
        for i, name in enumerate(authors):
            *given, last = name.split()
            authors[i] = " ".join([g[0] + "." for g in given] + [last])
    author = ", ".join(authors) + (", et al." if w["more"] else ".")
    venue = EDITIONS.get(doi, w["venue"] + ", " + str(w["year"]))
    url = (
        "https://mc.spacejournal.cn/article/doi/10.19304/J.ISSN1000-7180.2024.0220?viewType=HTML"
        if doi == CHENG
        else "https://doi.org/" + quote(doi, safe="/")
    )
    return {"title": title, "author": author, "venue": venue, "link": url}


def evidence_cards(record, evidence):
    # First rank for expanding queries; then reconsider full-text matches as context.
    best = record["best"]
    ranked = sorted(record["nodes"], key=lambda n: (n["step"] == best, n["metric"]), reverse=True)
    relevant = dict.fromkeys(d for n in ranked for d in n["selected"])
    readings = evidence["readings"]
    cards = {}
    for doi in dict.fromkeys([*relevant, *readings]):
        paper = evidence["papers"][doi]
        pages = readings.get(doi, {})
        if not paper["abstract"] and not pages:
            continue  # titles alone are not evidence for a technical claim
        paragraphs = [paper["abstract"]]
        for kind, page in pages.items():
            body = page["text"]
            if kind == "fetch" and "Abstract" in body:
                body = body[body.index("Abstract") :][:1850]
            paragraphs.append(body)
        cards[f"P{len(cards) + 1}"] = dict(
            bibliography(paper),
            doi=doi,
            evidence=" ".join(" ".join(paragraphs).split())[:5600],
            role="topic" if doi in relevant else "background",
        )
    return cards


TASK = """用中文撰写一篇独立的相关研究进展综述，题为《基于查找表的图像复原与显存受限推理研究进展》。
读者熟悉卷积，重视数据流与数值语义。根据 evidence 中的原始研究比较机制：
1. 从图像复原中查找表容量与临时工作区的区别切入。对比 TinyLUT 和 ShiftLUT 的做法。
2. 区分通道位移与后继逐点卷积直接按移位地址读取、GPU 逐通道与逐点卷积内核融合；
解释把位移进一步前推到前一层邻域查表时原图外缘的难点。
3. 比较感受野分块与精确拼接，说明采样对齐条件及重叠重算。区分块间接缝和复制填充边界。
4. 对比按行依赖回推、动态规划切分网络层、选择分块子图组合，与固定网络内按输出行切分的区别。
引用实际读到的 Occam 和中文期刊工作。论述各自优化的对象与代价，不能把子图切分误作空间分带。
首段限100字。以固定模型处理大图为例，说明模型表项数不变，而整图推理的中间特征占用随像素数增加。
每节分两小段，每段各引一篇相关工作。用作者或方法作主语，先写实际做法，再写与前文的联系。
不要根据摘要声称作者缺少某项研究。第四节分别讲清两篇工作的动态规划选择什么；只有程然等写了子图输入分块。
第三节引用 Majurski 与 Bajcsy 的 U-Net 特例，写明为何将92像素边带向上取整为96。
只在末节讨论项目方法。表格前用独立的一小段推论说明两个差别：位移并入前一层邻域取样与后续逐点寻址的区别；
固定网络按输出行切分与网络分组的区别。只在所引文献范围内作比较。
末尾用两行表格列出项目的两个研究问题、具体区别和验证方法。按项目第6.1节、第6.2节排序，问题是简短问句，不写章节号。
一行比较复制边界的两次限制与合并截断。另一行解释分别为四个旋转方向按层取有符号纵向位移极值，
在每个缓冲区的行数上限下用动态规划按输出行切分，最小化隐藏层总计算行数，与逐层对称扩展对照，另行实测时延。不要重复实验数据。
文献只支持已披露的方法，不能把本项目的做法归给其他作者。不要介绍工具、过程或作业。
正文约 700–950 个汉字。给出具体可核对的细节，省去背景套话和无关跑分。节名无编号。
输出 JSON：{"intro":"开篇问题","sections":[{"title":"节名","paragraphs":[{"text":"学术论述","refs":["P1"]}]}],
"contrast":"推论与差别","comparison":[{"question":"研究问题","method":"本项目的做法","test":"对照与指标"}]}。四节。表格每格不超过45字。
refs 每项用1至2篇来源，使用 evidence 的短编号，如 P1 或 P2。其余文字不含引用序号、Markdown、换行或网址。
题目和文献表由程序排版。"""


def check(answer, sources):
    if len(answer["sections"]) != 4 or len(answer["comparison"]) != 2:
        raise ValueError("需四节和两行项目对照")
    prose = [answer["intro"], answer["contrast"]]
    refs = set()
    for sec in answer["sections"]:
        prose.append(sec["title"])
        if not 1 <= len(sec["paragraphs"]) <= 2:
            raise ValueError("每节需 1 至 2 个段落")
        for p in sec["paragraphs"]:
            prose.append(p["text"])
            if not 1 <= len(p["refs"]) <= 2:
                raise ValueError("每段需 1 到 2 个证据编号")
            refs.update(p["refs"])
    for row in answer["comparison"]:
        prose.extend(row[k] for k in ("question", "method", "test"))
    for s in prose:
        if not s.strip() or re.search(
            r"https?://|[\n|<>]|\]\(|Agent|DeepSeek|检索过程|专利|首次提出|无人研究", s, re.I
        ):
            raise ValueError("只输出与技术相关的纯文本，不加过程说明或绝对化断言")
    if not refs <= set(sources):
        raise ValueError("无效的来源键：" + str(refs - set(sources)))
    if len(refs) < 6 or not any("ShiftLUT" in sources[r]["title"] for r in refs):
        raise ValueError("请覆盖原论文和相关比较工作")
    return refs


def render(answer, sources):
    check(answer, sources)
    used = {}

    def cite(row):
        return (
            "〔"
            + "，".join(
                "[{}]({})".format(used.setdefault(d, len(used) + 1), sources[d]["link"])
                for d in dict.fromkeys(row["refs"])
            )
            + "〕"
        )

    lines = ["# 基于查找表的图像复原与显存受限推理研究进展", "", answer["intro"], ""]
    for j, s in enumerate(answer["sections"], 1):
        title = re.sub(r"^(?:[一二三四]|[1-4])[、.．\s]+", "", s["title"])
        lines.extend([f"## {j}　{title}", ""])
        for p in s["paragraphs"]:
            lines.extend([p["text"].rstrip("。") + cite(p) + "。", ""])
    lines.extend(
        [
            "## 5　ShiftLUT 推理中的两个问题",
            "",
            answer["contrast"],
            "",
            "| 研究问题 | 本项目的做法 | 对照与指标 |",
            "|---|---|---|",
        ]
    )
    anchors = ("61融合查表时的边界处理", "62按位移方向反推行带范围")
    for j, row in enumerate(answer["comparison"], 1):
        link = f"[报告 §6.{j}](report.md#{anchors[j - 1]})"
        lines.append(f"| {link}　{row['question']} | {row['method']} | {row['test']} |")
    lines.extend(["", "## 参考文献", ""])
    for d, num in used.items():
        w = sources[d]
        lines.append(f"{num}. {w['author']} [{w['title']}]({w['link']}). {w['venue']}.")
    return "\n".join(lines) + "\n"
