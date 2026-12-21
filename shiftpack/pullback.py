"""Boundary-exact ShiftLUT kernels. Requires cuda-python 12.6.2.post1 and CUDA PyTorch."""
from ctypes import c_int, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from cuda import cuda, nvrtc

from .codec import ROOT, SPECS, read_archive
from .runtime import Cache
from .bands import intervals, partition


def checked(result):
    status, *args = result
    if int(status):
        raise RuntimeError(str(status))
    return args[0] if args else None


@lru_cache(None)
def compile_kernels(device):
    """Compile repository code for the current CUDA context; no external compiler."""
    source = Path(__file__).with_name('pullback.cu').read_bytes()
    prog = checked(nvrtc.nvrtcCreateProgram(source, b'pullback.cu', 0, [], []))
    arch = '%d%d' % torch.cuda.get_device_capability(device)
    options = [('--gpu-architecture=compute_' + arch).encode(), b'--std=c++14']
    try:
        err, = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(err):
            log = b' ' * checked(nvrtc.nvrtcGetProgramLogSize(prog))
            checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode())
        ptx = b' ' * checked(nvrtc.nvrtcGetPTXSize(prog))
        checked(nvrtc.nvrtcGetPTX(prog, ptx))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(prog))
    mod = checked(cuda.cuModuleLoadData(np.frombuffer(ptx, np.uint8)))
    return tuple(checked(cuda.cuModuleGetFunction(mod, name)) for name in (b'block_lut', b'head_lut'))


def launch(kernel, n, tensors, ints, stream):
    values = tuple(t.data_ptr() for t in tensors) + tuple(int(x) for x in ints)
    types = (c_void_p,) * len(tensors) + (c_int,) * len(ints)
    checked(cuda.cuLaunchKernel(kernel, (n + 127)//128, 1, 1, 128, 1, 1,
                                0, stream, (values, types), 0))


def rotation_routes(offsets):
    """Map original coordinates into the table's rotated frame, including subpixels."""
    d = offsets.astype(np.int32)
    for k in range(4):
        stencil = np.rot90(np.arange(9).reshape(3, 3), -k).flatten()
        phase = np.rot90(np.arange(16).reshape(4, 4), -k).flatten()
        yield np.stack([np.r_[a.ravel(), stencil, phase] for a in d]).astype('int32')
        d = np.stack([d[:, 1], -d[:, 0]], axis=1)


class Engine:
    """Run one of the five fixed models on integer-valued NCHW float32 input."""

    def __init__(self, key):
        identity, offsets, layers = read_archive((ROOT/'results'/f'{key}.slp').read_bytes())
        if identity != key:
            raise ValueError('Mismatched model')
        self.scale = SPECS[key][2]
        self.device = torch.cuda.current_device()
        packed = [Cache(layer, self.device) for layer in layers]
        self.tables = [(c.table, c.dc) for c in packed]
        self.routes = []
        for route in rotation_routes(offsets):
            extrema = [(int(a.min()), int(a.max())) for a in route[:, :16]]
            index = torch.as_tensor(route, device=self.device)
            self.routes.append((extrema, list(index.unbind())))
        self.block, self.head = compile_kernels(self.device)

    @lru_cache(maxsize=24)
    def plan(self, height, band, schedule, budget=None):
        plans = []
        for k, (extrema, _) in enumerate(self.routes):
            if budget is not None:
                plans.extend((k, v) for v in partition(height, budget, extrema, schedule))
                continue
            for start in range(0, height, band):
                if band == height:
                    bounds = [(0, height)] * (len(extrema) + 1)
                else:
                    bounds = intervals(height, start, min(start+band, height), extrema, schedule)
                plans.append((k, bounds))
        # Raw input resides in the original image. Only hidden outputs require workspaces.
        peak = max(b-a for _, bounds in plans for a, b in bounds[1:])
        work = sum(b-a for _, bounds in plans for a, b in bounds[1:])
        return plans, peak, work

    @torch.inference_mode()
    def __call__(self, image, path='pullback', band=None, budget=None):
        if (image.dtype != torch.float32 or image.device.index != self.device or
                not image.is_cuda or not image.is_contiguous() or image.ndim != 4):
            raise ValueError('Expected contiguous CUDA float32 NCHW input on the model device')
        if path not in ('staged', 'flat', 'pullback', 'uniform', 'symmetric'):
            raise ValueError('Unknown execution path')
        if budget is not None and (band is not None or path in ('flat', 'staged')):
            raise ValueError('Use either a budget or a fixed band with a supported schedule')
        n, c, h, w = image.shape
        if band is not None and (band <= 0 or path in ('flat', 'staged')):
            raise ValueError('Band execution needs a positive size and exact pullback')
        batch = n * c
        s = self.scale
        plans, peak, _ = self.plan(h, band or h, path, budget)
        a, b = torch.empty((2, batch, peak, w, 16), dtype=torch.int8, device=self.device).unbind()
        y = image.new_empty((n, c, h*s, w*s))
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        for k, bounds in plans:
            routes = self.routes[k][1]
            for i, route in enumerate(routes):
                u, v = bounds[i]
                lo, hi = bounds[i + 1]
                args = (h, w, batch, u, v-u, lo, hi-lo, int(i == 0))
                params = (*self.tables[2*i + 1], *self.tables[2*i + 2], *self.tables[0], route)
                size = batch * (hi-lo) * w * 16
                if path == 'staged':
                    launch(self.block, size, (image, a, b, *params), (*args, 0), stream)
                    launch(self.block, size, (image, b, a, *params), (*args, 1), stream)
                else:
                    mode = 2 if path == 'flat' else 3
                    launch(self.block, size, (image, a, b, *params), (*args, mode), stream)
                    a, b = b, a
            launch(self.head, batch * (hi-lo) * w * s*s, (image, a, y, *self.tables[-1], routes[0]),
                   (h, w, batch, lo, hi-lo, s, k), stream)
        return y
