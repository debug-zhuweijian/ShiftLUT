"""Separate amortized CUDA inference from decoding, table memory, and an ablation."""
import csv
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .codec import read_archive
from .evaluate import OUT, samples, scores
from .runtime import Runtime, upstream


def measure(fn, x):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t = perf_counter()
    y = fn(x)
    torch.cuda.synchronize()
    elapsed = 1000 * (perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() - before
    return y, elapsed, peak


def main():
    print(f'{torch.cuda.get_device_name()} | torch {torch.__version__} | batch 1 | gray 256 x 256')
    blob = (OUT/'dn.slp').read_bytes()
    read_archive(blob)
    timings = []
    for _ in range(11):
        t = perf_counter()
        read_archive(blob)
        timings.append(1000 * (perf_counter() - t))
    print(f'Host decode from RAM, no cache build (11 trials): median {median(timings):.2f} ms')
    _, _, x, _ = next(samples('dn', 'Set12', 0))
    assert x.shape == (1, 1, 256, 256)
    archive = Runtime.archive(OUT/'dn.slp')
    models = {'author': upstream('dn'), 'native_cache': Runtime.original('dn'), 'slp_cache': archive}
    resident = sum(t.numel() * t.element_size() for t in
                   [archive.offsets] + [t for a in archive.layers for t in (a.table, a.index, a.dc)])
    print(f'Decoded cache tensors: {resident:,} bytes (tables, indices, offsets and DC)')
    expected = models['author'](x)
    for fn in models.values():
        for _ in range(2):
            assert torch.equal(fn(x), expected)
    data = {name: [] for name in models}
    names = list(models)
    with (OUT/'timing.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'trial', 'ms', 'extra_peak_bytes'])
        for i, elapsed in enumerate(timings):
            writer.writerow(['host_decode', i, elapsed, ''])
        for i in range(30):
            for name in names[i % 3:] + names[:i % 3]:
                if name == 'author' and i >= 9:
                    continue
                pred, elapsed, peak = measure(models[name], x)
                assert torch.equal(pred, expected)
                writer.writerow([name, i, elapsed, peak])
                data[name].append((elapsed, peak))
    print('inference     trials       p25 ms     median ms      p75 ms   extra peak MiB')
    for name, values in data.items():
        q1, med, q3 = np.percentile(np.array(values)[:, 0], [25, 50, 75])
        peak = max(v[1] for v in values) / 2**20
        print(f'{name:13} {len(values):6} {q1:12.3f} {med:13.3f} {q3:11.3f} {peak:16.2f}')
    # Counterfactual: center all selected curves but forget the pooled DC.
    broken = Runtime.archive(OUT/'dn.slp')
    for layer in broken.layers:
        layer.dc.zero_()
    with (OUT/'ablation.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'psnr', 'no_dc_psnr', 'different_before_clip', 'values'])
        rows = []
        for name, gt, inp, _ in samples('dn', 'Set12', 0):
            y, z = archive(inp), broken(inp)
            good, bad = (scores('dn', image[0, 0].clamp(0, 255).byte().cpu().numpy(), gt)[0]
                         for image in (y, z))
            rows.append([good, bad, int((y != z).sum()), y.numel()])
            writer.writerow([name, *rows[-1]])
    a, b, count, total = np.sum(rows, 0)
    print(f'Set12: with DC {a/len(rows):.4f} dB, omit DC {b/len(rows):.4f} dB, '
          f'changed {count/total:.2%} of values')
    print('Timing equality checks passed. See results/timing.csv and results/ablation.csv')


if __name__ == '__main__':
    main()
