"""Test the propagation bound and the row-budget planner against the paired sweep."""
import csv
from collections import defaultdict

from .evaluate import OUT, jobs, samples
from .pullback import Engine


def width(extrema):
    """Left/top extent of errors if only the final read address is clamped."""
    u = 0
    for lo, _ in extrema:
        u = max(0, u + int(u > 0) - lo)
    return u


def main():
    with (OUT/'distance.csv').open() as file:
        hist = list(csv.DictReader(file))
    with (OUT/'boundary.csv').open() as file:
        errors = list(csv.DictReader(file))
    print('ShiftLUT | error support in LR pixels | DP limit: 48 hidden rows per buffer')
    print('model   bound   observed    outside    adaptive cases    compared values    max error')
    stats = defaultdict(lambda: [0, 0, 0, 0])
    current = None
    for group in ('dn', 'jpeg', 'jpeg_y', 'sr', 'repeat'):
        for key, ds, seed in jobs(group):
            if key != current:
                model = Engine(key)
                current = key
            for _, _, x, _ in samples(key, ds, seed, group == 'jpeg_y'):
                expected = model(x, 'staged')
                trial = model(x, budget=48)
                diff = float((expected-trial).abs().max())
                if diff != 0:
                    raise ValueError((key, ds, seed, diff))
                stats[key][0] = max(width(ext) for ext, _ in model.routes)
                stats[key][1] += 1
                stats[key][2] += expected.numel()
                stats[key][3] = max(stats[key][3], diff)
    with (OUT/'support.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['model','width_bound','observed_width','errors_outside','cases',
                      'values','dp48_max','flat_changed','flat_max'])
        for key, (bound, cases, count, worst) in stats.items():
            by_dist = [r for r in hist if r['model'] == key and int(r['flat_changed'])]
            rows = [r for r in errors if r['model'] == key]
            actual = 1 + max((int(r['distance_lr_cap64']) for r in by_dist), default=-1)
            outside = sum(int(r['flat_changed']) for r in by_dist if int(r['distance_lr_cap64']) >= bound)
            changed = sum(int(r['flat_changed']) for r in rows)
            assert bound < 64 and not outside
            assert count == sum(int(r['values']) for r in rows) and cases == len(rows)
            assert changed == sum(int(r['flat_changed']) for r in by_dist)
            print(f'{key:6} {bound:6} {actual:10} {outside:10} {cases:17} {count:18,} {worst:12.0f}')
            out.writerow([key, bound, actual, outside, cases, count, worst, changed,
                          max(int(r['flat_max']) for r in rows)])
    print('Reference: staged CUDA. Predictions compared before final clipping.')


if __name__ == '__main__':
    main()
