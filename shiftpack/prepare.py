"""Download the evaluation sets at fixed upstream revisions; never overwrite local edits."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
from time import sleep
from urllib.parse import quote

from PIL import Image
import requests

from .codec import ROOT

SOURCES = [
    ('cszn/FFDNet', 'e787f46df2f374ff3591186706229cb9a0591fea', ('Set12', 'BSD68', 'Kodak24')),
    ('cszn/DnCNN', 'e93b27812d3ff523a3a79d19e5e50d233d7a8d0a', ('LIVE1',)),
    ('daitao/SAN', '7c1e61f0d17b58e3400a14e631d9185dde1881b6', ('Set5', 'Set14')),
]


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(attempt + 1)


def files():
    for repo, rev, sets in SOURCES:
        tree = get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1').json()
        for item in tree['tree']:
            src = item['path']
            m = re.fullmatch(r'testsets/(\w+)/([\w -]+\.(?:png|bmp))', src, re.I)
            pair = re.fullmatch(r'TestCode/(HR|LR/LRBI)/(Set5|Set14)/x4/([\w -]+)_(?:HR|LRBI)_x4.png', src)
            if m and m[1] in sets:
                path = f'{m[1]}/{m[2]}'
            elif pair and pair[2] in sets:
                path = f'{pair[2]}/{"HR" if pair[1] == "HR" else "LR"}/{pair[3]}.png'
            else:
                continue
            yield path, f'https://raw.githubusercontent.com/{repo}/{rev}/{quote(src)}', item['size']


def fetch(job):
    name, url, size = job
    dest = ROOT / 'data' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if dest.stat().st_size != size:
            raise FileExistsError(f'Local file differs; move it before retrying: {dest}')
        with Image.open(dest) as image:
            image.verify()
        return
    content = get(url).content
    if len(content) != size:
        raise IOError(f'Partial response: {name}')
    with Image.open(BytesIO(content)) as image:
        image.verify()
    with dest.open('xb') as f:
        f.write(content)


if __name__ == '__main__':
    items = list(files())
    counts = Counter(x[0].split('/')[0] for x in items)
    if counts != {'Set12': 12, 'BSD68': 68, 'Kodak24': 24, 'LIVE1': 29, 'Set5': 10, 'Set14': 28}:
        raise RuntimeError(f'Unexpected file counts: {counts}')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, items))
    print(f'{len(items)} verified images (LR and HR counted separately): {dict(counts)}')
