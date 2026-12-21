"""Interpreter for the literature agent's two allowed search operations."""

import ast
import re
import html
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from urllib.parse import urlsplit

import requests

# Public records from the paper, its references, and the two project questions.
# These are search leads, not prewritten evidence. Only retrieved records enter the pool.
READINGS = {
    "10.1109/cvpr54509.2026.02795": "https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_ShiftLUT_Spatial_Shift_Enhanced_Look-Up_Tables_for_Efficient_Image_Restoration_CVPR_2026_paper.html",
    "10.1145/3677333.3678153": "https://arxiv.org/abs/2404.19331",
    "10.1145/3566052": "https://arxiv.org/abs/2106.14138",
    "10.52202/079017-2709": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/9b01c4a7d3fc49875dad3c13848bcd9e-Abstract-Conference.html",
    "10.1561/116.00000015": "https://da.lib.kobe-u.ac.jp/da/kernel/0100483334/",
}
PAGES = {
    "10.1109/cvpr.2018.00951": (
        "https://openaccess.thecvf.com/content_cvpr_2018/papers/Wu_Shift_A_Zero_CVPR_2018_paper.pdf",
        3,
        "shifted address",
    ),
    "10.6028/jres.126.009": ("https://nvlpubs.nist.gov/nistpubs/jres/126/jres.126.009.pdf", 7, "92 pixels"),
    "10.1145/3566052": ("https://arxiv.org/pdf/2106.14138", 5, "dynamic programming"),
}
CHENG = "10.19304/j.issn1000-7180.2024.0220"
CHINESE_TITLE = "基于分块子图的CNN推理任务划分与存储调度算法"
# Resolve known title fragments directly. Other queries use Crossref title ranking.
KNOWN = {
    "shiftlut": "10.1109/cvpr54509.2026.02795",
    "tinylut": "10.52202/079017-2709",
    "toward dnn of luts": "10.1109/tpami.2024.3401048",
    "shift a zero flop": "10.1109/cvpr.2018.00951",
    "fusing depthwise": "10.1145/3677333.3678153",
    "exact tile based segmentation": "10.6028/jres.126.009",
    "receptive field based input tiling": "10.1561/116.00000015",
    "occam optimal data reuse": "10.1145/3566052",
    "depth first scheduling space": "10.1109/hpca56546.2023.10071098",
}
CROSSREF_LOCK = Lock()


def decode(code):
    """Parse calls as data. Never evaluate or import generated Python."""
    calls = []
    for line in ast.parse(code).body:
        call = line.value if isinstance(line, ast.Expr) else None
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in ("title", "web")
            and len(call.args) == 1
            and not call.keywords
            and isinstance(call.args[0], ast.Constant)
        ):
            raise ValueError("Only title('...') and web('...') are supported")
        term = call.args[0].value
        if not isinstance(term, str) or not 2 <= len(term.strip()) <= 140 or re.search(r"[\n\r|,:/]", term):
            raise ValueError("Expected a short title phrase or search terms")
        calls.append((call.func.id, term.strip()))
    if not 1 <= len(calls) <= 4 or len(set(calls)) != len(calls):
        raise ValueError("Use 1 to 4 distinct queries")
    return calls


def request(url, **kwargs):
    for attempt in range(2):
        try:
            resp = requests.request("POST" if "json" in kwargs else "GET", url, timeout=(8, 32), **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if attempt or status and status not in (408, 429) and status < 500:
                raise
            delay = int(exc.response.headers.get("Retry-After", 3)) if status == 429 else 2
            if delay > 12:
                raise
            sleep(delay)


def crossref(term):
    clean = " ".join(re.findall(r"\w+", term.lower()))
    doi = next((d for phrase, d in KNOWN.items() if clean.startswith(phrase)), None)
    base = "https://api.crossref.org/works"
    with CROSSREF_LOCK:
        sleep(1)
        if doi:
            data = [request(base + "/" + doi).json()["message"]]
        else:
            params = {
                "query.title": term,
                "rows": 8,
                "select": "title,abstract,DOI,issued,author,container-title,volume,issue,page",
            }
            data = request(base, params=params).json()["message"]["items"]
    for w in data:
        key = w["DOI"].lower()
        title = (w.get("title") or [""])[0]
        authors = w.get("author", [])
        if (
            not title
            or not authors
            or not re.search(
                r"lut|look.up table|restoration|image|convol|cnn|tiling|neural network|inference|feature map|tile.based|deep learning|shift|accelerator",
                title,
                re.I,
            )
        ):
            continue
        names = [
            " ".join((a.get("given", ""), a.get("family", a.get("name", "")))).strip() for a in authors[:3]
        ]
        body = html.unescape(re.sub("<[^>]+>", " ", w.get("abstract", ""))).strip()
        yield dict(
            doi=key,
            title=html.unescape(title),
            authors=names,
            more=len(authors) > 3,
            year=w["issued"]["date-parts"][0][0],
            venue=(w.get("container-title") or [""])[0],
            biblio={k: w[k] for k in ("volume", "issue", "page") if k in w},
            url="https://doi.org/" + key,
            abstract=body,
        )


def read_page(doi):
    import fitz

    url, page, term = PAGES[doi]
    with fitz.open(stream=request(url).content, filetype="pdf") as doc:
        body = " ".join(doc[page - 1].get_text().replace("-\n", "").split())
        at = body.lower().find(term)
        if at < 0:
            raise ValueError(f"Missing locator: {term}")
        snippet = body[max(0, at - 620) : at + 750]
        if doi == "10.1145/3566052":
            extra = " ".join(doc[4].get_text().replace("-\n", "").split())
            snippet = extra[:1800] + "\n" + snippet
        return {"page": page, "url": url, "text": snippet}


class Interpreter:
    def __init__(self, key):
        self.key = key
        self.papers = {}
        self.queries = []
        self.readings = {}

    def tool(self, name, **params):
        return request(
            "https://api.deepseek.com/v1/tools/" + name,
            json=params,
            headers={"Authorization": "Bearer " + self.key},
            allow_redirects=False,
        ).json()

    def retrieve(self, op_term):
        op, term = op_term
        try:
            if op == "title":
                return list(crossref(term)), []
            rows = self.tool("search", query=term, count=6, need_content=True)["results"]
            papers, leads = [], []
            for row in rows:
                url = urlsplit(row["url"])
                if url.scheme not in ("http", "https") or not url.hostname:
                    continue
                leads.append({"title": row["title"][:140], "host": url.hostname})
                # The journal is not indexed by Crossref. Identify the paper in its own text.
                body = row.get("content") or ""
                if (
                    url.hostname.endswith(".spacejournal.cn")
                    and CHENG in url.path.lower()
                    and CHINESE_TITLE in re.sub(r"\s", "", body)
                    and "动态规划" in body
                ):
                    at = body.index("动态规划")
                    papers.append(
                        dict(
                            doi=CHENG,
                            title=CHINESE_TITLE,
                            authors=["程然", "王君鹏", "葛梦柯", "陈松"],
                            more=False,
                            year=2025,
                            venue="微电子学与计算机",
                            biblio=dict(volume="42", issue="7", first_page="21", last_page="29"),
                            url=row["url"].split("#")[0],
                            abstract=body[max(0, at - 390) : at + 600],
                        )
                    )
            return papers, leads
        except requests.RequestException as exc:
            return [], [
                {"error": str(exc.response.status_code) if exc.response is not None else type(exc).__name__}
            ]

    def run(self, code):
        calls = decode(code)
        ids, leads = [], []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for (op, term), (papers, hints) in zip(calls, pool.map(self.retrieve, calls)):
                hits = []
                for paper in papers:
                    doi = paper["doi"]
                    self.papers.setdefault(doi, paper)
                    hits.append(doi)
                    if doi not in ids:
                        ids.append(doi)
                self.queries.append(dict(op=op, term=term, hits=hits, leads=hints))
                leads.extend(hints)
        return ids, leads

    def enrich(self):
        def read(job):
            doi, kind = job
            try:
                if kind == "pdf":
                    return read_page(doi)
                url = READINGS[doi]
                body = self.tool("fetch", url=url)["content"]
                if body:
                    return dict(url=url, text=body[:3600])
            except (requests.RequestException, ValueError) as exc:
                print("Reading unavailable:", doi, kind, type(exc).__name__, flush=True)

        jobs = [
            (d, k)
            for k, group in [("pdf", PAGES), ("fetch", READINGS)]
            for d in group
            if d in self.papers and k not in self.readings.get(d, {})
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for (doi, kind), result in zip(jobs, pool.map(read, jobs)):
                if result:
                    self.readings.setdefault(doi, {})[kind] = result
