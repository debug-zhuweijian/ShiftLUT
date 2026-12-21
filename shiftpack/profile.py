"""Controlled workspace and timing experiments for the released denoiser on CUDA."""
import csv

import numpy as np
import torch
from PIL import Image

from .benchmark import measure
from .evaluate import OUT, ROOT, samples
from .pullback import Engine
from .runtime import Runtime


def workload():
    # Deterministic 2160p load from public images, without resampling. Not a quality benchmark.
    paths = sorted((ROOT/'data/Kodak24').glob('*.png'))
    if len(paths) != 24:
        raise ValueError("Run python -m shiftpack.prepare first")
    tiles = [np.array(Image.open(p).convert('L')) for p in paths]
    mosaic = np.block([[tiles[(r*8+c) % 24] for c in range(8)] for r in range(5)])
    gt = mosaic[:2160, :3840].astype(np.float32)
    signal = gt + np.random.RandomState(123).normal(0, 15, gt.shape)
    return torch.from_numpy(np.rint(signal)).float().cuda()[None, None]


def schedules(model, h):
    with (OUT/'budgets.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['limit', 'rule', 'feasible', 'bands', 'peak_rows', 'hidden_rows'])
        for limit in (32, 36, 40, 48, 64, 96, 128, 160, 224, 320, 512):
            for rule in ('uniform', 'symmetric', 'pullback'):
                try:
                    plan, peak, rows = model.plan(h, h, rule, limit)
                except ValueError as ex:
                    if 'too small' not in str(ex):
                        raise
                    out.writerow([limit, rule, 0, '', '', ''])
                    continue
                assert peak <= limit
                out.writerow([limit, rule, 1, len(plan), peak, rows])


def profile(model, image, name, candidates, repetitions, save):
    h = image.shape[-2]
    baseline = model(image, 'staged')
    cache = Runtime.archive(OUT/'dn.slp') if 'cache' in candidates else None
    tests = {}
    for label in candidates:
        if label == 'cache':
            fn = cache
        else:
            mode, _, size = label.partition(':')
            limit = int(size) if size else None

            def fn(x, m=mode, b=limit):
                return model(x, m, budget=b)

        for _ in range(2):
            assert torch.equal(fn(image), baseline), label
        tests[label] = fn
    timings = {k: [] for k in tests}
    for i in range(repetitions):
        order = candidates[i % len(tests):] + candidates[:i % len(tests)]
        for label in order:
            output, ms, mem = measure(tests[label], image)
            if not torch.equal(output, baseline):
                raise ValueError(f'Output changed for {label}')
            save.writerow([name, h, image.shape[-1], label, i, ms, mem])
            timings[label].append((ms, mem))
            del output
    for label, runs in timings.items():
        q1, mid, q3 = np.percentile(np.array(runs)[:,0], [25,50,75])
        mb = max(v[1] for v in runs) / 2**20
        print(f'{name:10} {label:17} {len(runs):3} {q1:10.3f} {mid:10.3f} {q3:10.3f} {mb:11.2f}    0')


def main():
    engine = Engine('dn')
    print(f'{torch.cuda.get_device_name()} | torch {torch.__version__} | synchronized wall time, batch 1')
    print('DN, sigma 15 | increment includes output | same CUDA tables, initial compilation excluded')
    print('workload   execution           N    p25(ms)    med(ms)    p75(ms)   peak(MiB)  maxErr')
    _, _, patch, _ = next(samples('dn', 'Set12', 0))
    scale = workload()
    with (OUT/'execution.csv').open('w', newline='') as file:
        save = csv.writer(file)
        save.writerow(['input', 'height', 'width', 'path', 'trial', 'wall_ms', 'peak_bytes'])
        profile(engine, patch, 'Set12-01', ['cache', 'staged', 'pullback'], 30, save)
        profile(engine, scale, '3840x2160', ['staged', 'pullback', 'uniform:160',
                'symmetric:160', 'pullback:160', 'symmetric:64', 'pullback:64'], 14, save)
    schedules(engine, 2160)
    print('limit=160 rows   rule          bands   peak rows   hidden rows')
    for rule in ('uniform', 'symmetric', 'pullback'):
        plan, peak, work = engine.plan(2160, 2160, rule, 160)
        print(f'                {rule:12} {len(plan):6} {peak:11} {work:13}')
    print('All measured outputs equal staged CUDA.  results/execution.csv, results/budgets.csv')


if __name__ == '__main__':
    main()
