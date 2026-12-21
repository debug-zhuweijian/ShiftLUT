"""Build exact ShiftLUT packages, verify every address, and measure the storage tradeoff."""
import csv

import numpy as np

from .codec import (MODES, SPECS, ROOT, HEADER, blocks, load_source,
                    partition, read_archive, serialize)


def verify(before, after):
    """For every curve, verify a constant shift and the exact cancellation at its reducer."""
    if len(before) != len(after):
        raise ValueError("Layer count changed")
    checked = 0
    for a, b in zip(before, after):
        if a.name != b.name or not np.array_equal(a.steps, b.steps):
            raise ValueError("Routing changed")
        u = a.expanded().astype(np.int32) - b.expanded()
        if not np.all(u == u[:, :, :1]):
            raise ValueError(f"{a.name}: address-dependent difference")
        if not np.array_equal(u[:, :, 0].sum(0), 64 * (b.bias.astype(np.int32)-a.bias)):
            raise ValueError(f"{a.name}: DC sum changed")
        checked += u.size
    return checked


def pack(key, out, stats, routes):
    offsets, layers = load_source(key)
    n = len(layers)
    knots = sum(len(v) for a in layers for v in a.curves)
    curves = sum(a.steps.size for a in layers)
    headers = HEADER.size + offsets.nbytes
    cache = blocks(layers, limit=4)
    # One step byte per sub-table, integer knots and int8 offsets. No ZIP/JSON overhead.
    storage = {'canonical': headers + curves + knots}
    for m, name in enumerate(MODES):
        storage[name + '_xz'] = len(serialize(key, offsets, cache, [(0, n, m)]))
    candidates = {
        'raw4': (4, [0]), 'row4': (4, [0, 1, 2]), 'pool1_4': (4, [3]),
        'pool2_4': (4, [4]), 'best1': (1, range(5)), 'best2': (2, range(5)),
        'best4': (4, range(5))
    }
    for name, (limit, allowed) in candidates.items():
        path = partition(cache, n, limit, allowed)
        blob = serialize(key, offsets, cache, path)
        storage[name] = len(blob)
        target, restored, decoded = read_archive(blob)
        if target != key or not np.array_equal(restored, offsets):
            raise ValueError("Wrong model or offsets")
        count = verify(layers, decoded)
        if name == 'best4':
            (out / (key + '.slp')).write_bytes(blob)
            for i in range(n):
                verify([layers[i]], read_archive(blob, only=i)[2])
            for i, j, m in path:
                routes.writerow([key, i, j-1, MODES[m], len(cache[i, j, m])])
    row = dict(model=key, layers=n, curves=curves, knots=knots, addresses=count, **storage)
    if not stats.tell():
        csv.writer(stats).writerow(row.keys())
    csv.writer(stats).writerow(row.values())
    print(f"{key:5} {n:3} {curves:7} {count:9}  " +
          '  '.join(f"{storage[k]:6d}" for k in ('canonical', 'raw_xz', 'row4', 'best4')) +
          f"  {100*(1-storage['best4']/storage['row4']):6.2f}%")


def main():
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    print("ShiftPack | Q6 integer equivalence | page limit: 4 layers | XZ preset 6")
    print("model   L  curves addresses   bytes   rawXZ    row4   best4  vs row4")
    with (out/'storage.csv').open('w', newline='') as f, (out/'pages.csv').open('w', newline='') as g:
        routes = csv.writer(g)
        routes.writerow(['model', 'start_layer', 'last_layer', 'mode', 'payload_bytes'])
        for key in SPECS:
            pack(key, out, f, routes)
    print("PASS: all addresses, output sums, offsets and individual layer seeks.")


if __name__ == '__main__':
    main()
