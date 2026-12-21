"""Paired GPU evaluations of index composition, edge errors and stripe scheduling."""
import csv
from time import perf_counter

import numpy as np
import torch

from .evaluate import OUT, jobs, samples
from .pullback import Engine
from .runtime import Runtime, upstream


def compare():
    print(f'{torch.cuda.get_device_name()}  | torch {torch.__version__} | CUDA {torch.version.cuda}')
    print('Exact checks before image clipping: staged, pullback, stripes (64 rows) vs reference')
    print('Flat = one clamp only | errors count scalar outputs, not images')
    print('ref     model  dataset   seed    n     values      flat errors     max flat    max exact')
    start = perf_counter()
    n = changed = count = 0
    profiles = {}
    with (OUT/'boundary.csv').open('w', newline='') as file:
        save = csv.writer(file)
        save.writerow(['ref','model','dataset','seed','id','values','staged_max','pullback_max',
                       'band64_max','flat_max','flat_changed','flat_changed_interior','flat_mae'])
        previous = None
        for group in ('dn', 'jpeg', 'jpeg_y', 'sr', 'repeat'):
            ref = 'author' if group != 'repeat' else 'cache'
            for key, ds, seed in jobs(group):
                if previous != (ref, key):
                    official = upstream(key) if ref == 'author' else Runtime.original(key)
                    engine = Engine(key)
                    previous = (ref, key)
                name = ds + ('_Y' if group == 'jpeg_y' else '')
                rows = []
                for sid, gt, x, _ in samples(key, ds, seed, group == 'jpeg_y'):
                    expected = official(x)
                    exact = engine(x)
                    errors = [float((y-expected).abs().max()) for y in
                              (engine(x, 'staged'), exact, engine(x, band=64))]
                    if any(errors):
                        raise ValueError(f'{key}/{name}/{sid}: {errors}')
                    wrong = engine(x, 'flat')
                    diff = (wrong - expected).abs()
                    h, w = diff.shape[-2:]
                    iy, ix = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
                    edge = torch.minimum(torch.minimum(iy, h-1-iy)[:, None], torch.minimum(ix, w-1-ix)[None])
                    idx = (edge // engine.scale).clamp_max(64).cpu().numpy().ravel()
                    mask = (diff != 0).sum((0,1)).cpu().numpy().ravel()
                    bad = np.bincount(idx, weights=mask, minlength=65).astype(np.int64)
                    totals = np.bincount(idx, minlength=65) * diff.shape[1]
                    profile = profiles.setdefault((key, name), np.zeros((2, 65), dtype=np.int64))
                    profile[0] += totals
                    profile[1] += bad
                    outside = bad[1:].sum()
                    entries, invalid = diff.numel(), int(bad.sum())
                    rows.append([entries, invalid, float(diff.max()), max(errors)])
                    save.writerow([ref, key, name, seed, sid, entries, *errors, int(diff.max()),
                                   invalid, outside, float(diff.mean())])
                    file.flush()
                    if ref == 'author' and ((key, sid) in [('dn', '02'), ('sr7', 'butterfly')]):
                        np.savez(OUT/f'edge_{key}.npz', original=expected.cpu().numpy(),
                                 exact=exact.cpu().numpy(), flat=wrong.cpu().numpy())
                a = np.asarray(rows)
                print(f'{ref:7} {key:6} {name:9} {str(seed if seed is not None else "-"):>3} '
                      f'{len(rows):4} {a[:,0].sum():11.0f} {a[:,1].sum():15.0f} '
                      f'{a[:,2].max():12.0f} {a[:,3].max():12.0f}', flush=True)
                count += int(a[:,0].sum())
                changed += int(a[:,1].sum())
                n += len(rows)
    with (OUT/'distance.csv').open('w', newline='') as file:
        save = csv.writer(file)
        save.writerow(['model','dataset','distance_lr_cap64','values','flat_changed'])
        for (key, name), profile in profiles.items():
            for i, (total, bad) in enumerate(profile.T):
                if total:
                    save.writerow([key, name, i, total, bad])
    print(f'{n} paired cases | {count:,} values per path | flat changed: {changed:,}')
    print(f'Max error (all exact paths) = 0 | {perf_counter()-start:.1f} s | results/boundary.csv')


if __name__ == '__main__':
    compare()
