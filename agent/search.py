"""Fetch ranked OpenAlex candidates. Keep stable IDs and reconstruct indexed abstracts."""
from time import sleep

import requests


def abstract(index):
    positions = [(pos, word) for word, indices in (index or {}).items() for pos in indices]
    return " ".join(word for _, word in sorted(positions))


def collect(state, term, reason):
    for mode in ("title", "fulltext"):
        params = {"select": "id,title,publication_year,doi,abstract_inverted_index",
                  "per_page": 6}
        if mode == "title":
            params["filter"] = "title.search:" + term
        else:
            params["search"] = term
        record = {"term": term, "mode": mode, "reason": reason}
        state["queries"].append(record)
        for attempt in range(3):
            try:
                response = requests.get("https://api.openalex.org/works", params=params, timeout=20)
                response.raise_for_status()
                hits = response.json()["results"]
                break
            except requests.RequestException as exc:
                if attempt == 2:
                    record["error"] = type(exc).__name__
                    print(f"FAILED: {term}: {type(exc).__name__}")
                    return
                sleep(2 ** attempt)
        record["ids"] = []
        readable = 0
        for item in hits:
            doi = (item["doi"] or "").lower()
            key = doi or item["id"]
            summary = abstract(item["abstract_inverted_index"])
            readable += bool(summary)
            record["ids"].append(key)
            if key not in state["papers"] or summary:
                state["papers"][key] = dict(title=item["title"], year=item["publication_year"],
                                            url=item["id"], abstract=summary)
        print(f"{mode:8} | {len(hits)} hits, {readable} abstracts | {term}")
        if readable:
            break
