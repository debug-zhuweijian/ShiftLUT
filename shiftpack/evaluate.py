"""Paired comparisons: decoded archive vs. author code (primary) or native EAS cache."""
import argparse
import csv
import time

import cv2
import numpy as np
import torch
from PIL import Image

from common.utils import PSNR, bPSNR, cal_ssim, _rgb2ycbcr, rgb2ycbcr
from .runtime import ROOT, Runtime, upstream

OUT = ROOT / 'results'
N = {'Set12': 12, 'BSD68': 68, 'Kodak24': 24, 'LIVE1': 29, 'Set5': 5, 'Set14': 14}


def jobs(group):
    if group == 'dn':
        for dataset in ('Set12', 'BSD68'):
            yield 'dn', dataset, 0
    elif group == 'repeat':
        for seed in (1, 2):
            for dataset in ('Set12', 'BSD68', 'Kodak24'):
                yield 'dn', dataset, seed
    elif group in ('jpeg', 'jpeg_y'):
        yield 'jpeg', 'LIVE1', None
    else:
        for key in ('sr0', 'sr1', 'sr7'):
            for dataset in ('Set5', 'Set14'):
                yield key, dataset, None


def samples(key, dataset, seed, studio_y=False):
    folder = ROOT / 'data' / dataset
    sr = key.startswith('sr')
    files = sorted((folder/'HR').glob('*.png') if sr else folder.glob(
        '*.bmp' if key == 'jpeg' else '*.png'))
    if len(files) != N[dataset]:
        raise ValueError(f'{dataset}: expected {N[dataset]} files, got {len(files)}')
    rng = np.random.RandomState(seed)
    for f in files:
        gt = np.array(Image.open(f).convert('RGB' if sr else 'L'))
        if sr:
            lr = Image.open(folder/'LR'/f.name).convert('RGB')
            degraded = np.array(lr)
            assert gt.shape[:2] == (lr.height * 4, lr.width * 4)
            inp = torch.from_numpy(degraded).permute(2, 0, 1).contiguous().float().cuda()
            baseline = np.array(lr.resize((gt.shape[1], gt.shape[0]), Image.Resampling.BICUBIC))
        elif key == 'jpeg':
            if studio_y:
                gt = rgb2ycbcr(np.array(Image.open(f).convert('RGB')))
            ok, buf = cv2.imencode('.jpg', gt, [cv2.IMWRITE_JPEG_QUALITY, 10])
            if not ok:
                raise RuntimeError(f'JPEG encoder failed: {f.name}')
            baseline = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            inp = torch.from_numpy(baseline)[None].float().cuda()
        else:
            # The authors reset seed 0 per image; extra trials use a fresh stream per set.
            if seed == 0:
                rng.seed(0)
            noisy = (gt / 255. + rng.normal(0, 15 / 255., gt.shape)).astype(np.float32)
            inp = (torch.from_numpy(noisy)[None].cuda() * 255).round()
            baseline = inp[0].clamp(0, 255).byte().cpu().numpy()
        yield f.stem, gt, inp[None], baseline


def scores(key, image, gt):
    if key.startswith('sr'):
        a, b = (_rgb2ycbcr(v)[:, :, 0] for v in (image, gt))
        return PSNR(b, a, 4), cal_ssim(b, a), None
    psnrb = bPSNR(image[..., None], gt[..., None], 0) if key == 'jpeg' else None
    return PSNR(gt, image, 0), cal_ssim(gt, image), psnrb


def run(group):
    print(f'{torch.cuda.get_device_name()} | torch {torch.__version__} | CUDA {torch.version.cuda}')
    native = group != 'repeat'
    refname = 'author.inference' if native else 'native-EAS cache'
    print(f'Reference: {refname}  vs  ShiftPack (<=4 layers/page) | compare BEFORE clipping')
    print('model  dataset  seed    n    input dB   output dB    SSIM     max|diff|    mismatches')
    start = time.perf_counter()
    pixels = cases = 0
    with (OUT / f'{group}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('model', 'dataset', 'seed', 'id', 'ref', 'values', 'max_error', 'different',
                         'input_psnr', 'input_ssim', 'input_psnrb', 'psnr', 'ssim', 'psnrb'))
        current = None
        for key, ds, seed in jobs(group):
            if current != key:
                ref = upstream(key) if native else Runtime.original(key)
                packed = Runtime.archive(OUT / f'{key}.slp')
                current = key
            rows = []
            for name, gt, x, baseline in samples(key, ds, seed, group == 'jpeg_y'):
                original = ref(x)
                restored = packed(x)
                assert original.shape == restored.shape
                diff = (original - restored).abs()
                error, count = float(diff.max()), int(diff.count_nonzero())
                if count or error != 0:
                    raise ValueError(f'{key}/{ds}/{name}: {count} unequal, max {error}')
                pixels += diff.numel()
                cases += 1
                image = restored[0].clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy().squeeze()
                assert image.shape == gt.shape
                a, b = scores(key, baseline, gt), scores(key, image, gt)
                writer.writerow([key, ds + ('_Y' if group == 'jpeg_y' else ''), seed, name, refname, diff.numel(), error, count, *a, *b])
                f.flush()
                rows.append([a[0], b[0], b[1], error, count])
                if native and name in ('02', '05', 'bikes', 'butterfly', 'monarch', 'test010'):
                    folder = OUT / 'images' / ((group if group == 'jpeg_y' else key) + '_' + name)
                    folder.mkdir(parents=True, exist_ok=True)
                    for label, data in [('input', baseline), ('output', image), ('target', gt)]:
                        Image.fromarray(data).save(folder / (label + '.png'))
            vals = np.array(rows)
            p0, p1, s = vals.mean(0)[:3]
            if group == 'jpeg_y':
                print('LIVE1: author rgb2ycbcr (Y 16..235) before OpenCV JPEG, quality factor 10')
                with (OUT / f'{group}.csv').open() as saved:
                    rows_y = list(csv.DictReader(saved))
                y0, y1 = (np.mean([float(r[k]) for r in rows_y]) for k in ('input_psnrb', 'psnrb'))
                print(f'PSNR-B input {y0:.4f} dB -> restored {y1:.4f} dB')
            print(f'{key:6} {ds:8} {str(seed if seed is not None else "-"):>4} {len(rows):4}   '
                  f'{p0:9.4f}   {p1:9.4f}  {s:.5f}   {vals[:, 3].max():9.1f} {vals[:, 4].sum():12.0f}')
    print(f'PASS | {cases} cases | {pixels:,} channel values | {time.perf_counter()-start:.1f} s')
    print(f'Per-image metrics: results/{group}.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=['dn', 'jpeg', 'jpeg_y', 'sr', 'repeat'])
    run(parser.parse_args().group)
