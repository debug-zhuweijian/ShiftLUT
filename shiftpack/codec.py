"""Seekable, aggregation-equivalent archives for the five published ShiftLUT models."""
from dataclasses import dataclass
from pathlib import Path
import json
import lzma
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    'dn': ('ShiftLUT_ultra_sigma=15_int', 7, 1, 'denoising'),
    'jpeg': ('ShiftLUT_ultra_qf=10_dncnn_v3_int4', 7, 1, 'deblocking'),
    **{f'sr{k}': (f'ShiftLUT_sr_s{k}_int', k, 4, 'sr') for k in (0, 1, 7)}
}
MODES = ('raw', 'row1', 'row2', 'pool1', 'pool2')
HEADER = struct.Struct('<4sBB')
ENTRY = struct.Struct('<BBI')  # end layer (exclusive), predictor, end byte (relative)


def layout(key):
    _, stacks, scale, _ = SPECS[key]
    yield 'DW0_LSB', 9, 16
    for i in range(stacks + 1):
        yield f'DW{i}_MSB', 9, 16
        yield f'PW{i}_MSB', 16, 16
    yield 'UP_MSB', 16, scale * scale


@dataclass
class Layer:
    name: str
    steps: np.ndarray  # [inputs, outputs], same order as curves
    curves: list
    bias: np.ndarray   # sum of removed anchors, one entry per output

    @property
    def levels(self):
        return 4 if self.name == 'DW0_LSB' else 64

    def expanded(self):
        """All legal queries, scaled by 64. No rounding of interpolated values."""
        tables = []
        for knots, step in zip(self.curves, self.steps.flat):
            i, rem = np.divmod(np.arange(self.levels), int(step))
            y = knots[i].astype(np.int32) * 64
            if step > 1:
                y += (knots[i + 1].astype(np.int32) - knots[i]) * rem * (64 // int(step))
            if y.min() < -16320 or y.max() > 16320:
                raise ValueError('Expanded entries exceed the range of centered signed bytes')
            tables.append(y.astype(np.int16))
        return np.stack(tables).reshape(*self.steps.shape, self.levels)


def load_source(key):
    folder = ROOT / 'LUT_test/LUTs' / SPECS[key][0]
    offsets = np.load(folder / 'offset.npy', allow_pickle=False)
    if offsets.shape != (SPECS[key][1] + 1, 2, 16) or not np.array_equal(offsets, offsets.astype('i1')):
        raise ValueError('Unexpected LSS offsets')
    layers = []
    for name, ni, no in layout(key):
        meta = json.loads((folder / (name + '.json')).read_text())
        steps = np.zeros((ni, no), dtype=np.uint8)
        for item in meta['LUTs']:
            step = item['step']
            if step not in (1, 2, 4, 8, 16, 32, 64):
                raise ValueError(f'{name}: non-dyadic step')
            steps[item['in'], item['out']] = step
        curves = []
        with np.load(folder / (name + '.npz'), allow_pickle=False) as z:
            for (i, j), step in np.ndenumerate(steps):
                v = z[f'i{i}o{j}']
                # Several DW files store integer knots in float32 containers.
                if not np.array_equal(v, v.astype('i1')) or v.shape != (length(name, step),):
                    raise ValueError(f'Invalid knots in {name} [{i},{j}]')
                curves.append(v.astype(np.int16))
        layers.append(Layer(name, steps, curves, np.zeros(no, dtype=np.int16)))
    return offsets.astype('i1'), layers


def length(name, step):
    if name == 'DW0_LSB':
        if step != 1:
            raise ValueError('Invalid low-bit stride')
        return 4
    if step not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError('Invalid stride')
    return 64 if step == 1 else 64 // int(step) + 1


def encode_layer(layer, mode):
    steps = layer.steps.tobytes()
    if mode == 'raw':
        return steps + np.concatenate(layer.curves).astype('i1').tobytes()
    starts = np.array([c[0] for c in layer.curves], dtype=np.int16).reshape(layer.steps.shape)
    # Linear interpolation commutes with constant translation. Only the sum is observable.
    dc = (starts.sum(axis=0).astype('<i2') if mode.startswith('pool') else starts.astype('i1'))
    slopes = [np.diff(c) for c in layer.curves]
    if mode.endswith('2'):
        slopes = [np.diff(d, prepend=np.int16(0)) for d in slopes]
    code = np.concatenate(slopes)
    # A jump from -128 to +127 is +255, not -1. Reserve -128 for an exact escape.
    escaped = (code < -127) | (code > 127)
    body = np.where(escaped, -128, code).astype('i1')
    return steps + dc.tobytes() + body.tobytes() + code[escaped].astype('<i2').tobytes()


def decode_page(payload, specs, mode):
    raw = lzma.decompress(payload)
    pos = 0

    def take(dtype, count):
        nonlocal pos
        values = np.frombuffer(raw, dtype, count, pos)
        pos += values.nbytes
        return values

    result = []
    for name, ni, no in specs:
        steps = take('u1', ni * no).reshape(ni, no)
        sizes = [length(name, s) for s in steps.flat]
        bias = np.zeros(no, dtype=np.int16)
        if mode == 'raw':
            values = take('i1', sum(sizes)).astype(np.int16)
            curves = np.split(values, np.cumsum(sizes)[:-1])
        else:
            if mode.startswith('pool'):
                bias = take('<i2', no)
                starts = np.zeros(ni * no, dtype=np.int16)
            else:
                starts = take('i1', ni * no)
            values = take('i1', sum(sizes) - len(sizes)).astype(np.int16)
            escaped = values == -128
            values[escaped] = take('<i2', int(escaped.sum()))
            curves = []
            cursor = 0
            for start, n in zip(starts, sizes):
                d = values[cursor:cursor+n-1]
                cursor += n - 1
                if mode.endswith('2'):
                    d = d.cumsum()
                curves.append(np.r_[start, start + d.cumsum()].astype(np.int16))
        result.append(Layer(name, steps, curves, bias))
    if pos != len(raw):
        raise ValueError('Unused bytes in page')
    return result


def blocks(layers, limit=4):
    """Measure actual encoded payloads once. Whole-stream baselines use the same XZ codec."""
    n = len(layers)
    cache = {}
    for m, mode in enumerate(MODES):
        items = [encode_layer(layer, mode) for layer in layers]
        for end in range(1, n+1):
            for start in range(max(0, end-limit), end):
                cache[start, end, m] = lzma.compress(b''.join(items[start:end]), preset=6)
        cache[0, n, m] = lzma.compress(b''.join(items), preset=6)
    return cache


def partition(cache, n, limit, modes):
    """Shortest path in the layer DAG, including the byte cost of the page directory."""
    best = [(0, [])]
    for end in range(1, n + 1):
        candidates = []
        for start in range(max(0, end - limit), end):
            for m in modes:
                edge = (start, end, m)
                size = best[start][0] + ENTRY.size + len(cache[edge])
                candidates.append((size, best[start][1] + [edge]))
        best.append(min(candidates))
    return best[n][1]


def serialize(key, offsets, cache, path):
    header = HEADER.pack(b'SLP1', list(SPECS).index(key), len(path)) + offsets.tobytes()
    directory, stream = bytearray(), bytearray()
    for edge in path:
        stream.extend(cache[edge])
        directory.extend(ENTRY.pack(edge[1], edge[2], len(stream)))
    return header + directory + stream


def read_archive(blob, only=None):
    """Decode all layers, or just the one independently compressed page containing 'only'."""
    magic, idx, count = HEADER.unpack_from(blob)
    if magic != b'SLP1' or idx >= len(SPECS):
        raise ValueError('Not a ShiftPack v1 archive')
    key = list(SPECS)[idx]
    specs = list(layout(key))
    offsets = np.frombuffer(blob, 'i1', (SPECS[key][1]+1)*32, HEADER.size).reshape(-1, 2, 16)
    index = HEADER.size + offsets.nbytes
    data = index + count * ENTRY.size
    start = lo = 0
    layers = []
    for page in range(count):
        end, m, hi = ENTRY.unpack_from(blob, index + page * ENTRY.size)
        if not (start < end <= len(specs) and lo < hi <= len(blob)-data and m < len(MODES)):
            raise ValueError('Invalid page directory')
        if only is None or start <= only < end:
            decoded = decode_page(blob[data+lo:data+hi], specs[start:end], MODES[m])
            layers.extend(decoded if only is None else [decoded[only-start]])
        start, lo = end, hi
    if start != len(specs) or data+lo != len(blob) or not layers:
        raise ValueError('Incomplete archive or invalid layer index')
    return key, offsets, layers
