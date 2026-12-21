"""A tensorized single-device runtime for native EAS or ShiftPack .slp models."""
import importlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .codec import ROOT, SPECS, load_source, read_archive


class Cache:
    """Interpolate once per integer address, accumulate exact Q6 values in int32."""

    def __init__(self, layer, device):
        self.dw = layer.name.startswith('DW')
        table = torch.from_numpy(layer.expanded()).to(device)
        ni, no, levels = table.shape
        self.divisor = ni * 64
        self.dc = torch.tensor(layer.bias.astype('int32') * 64, device=device)
        if self.dw:
            # A single (output, kernel position, address) lookup for all DW filters.
            self.table = table.transpose(0, 1).contiguous().view(-1)
            self.index = torch.arange(ni * no, device=device, dtype=torch.int32).view(1, no, ni, 1) * levels
        else:
            self.table = table.permute(0, 2, 1).contiguous().view(-1, no)
            self.index = torch.arange(ni, device=device, dtype=torch.int32).view(1, ni, 1, 1) * levels

    def __call__(self, x):
        n, c, h, w = x.shape
        if self.dw:
            patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3)
            keys = patches.view(n, c, 9, -1).int() + self.index
            total = self.table[keys].sum(2, dtype=torch.int32).view(n, 16, h, w)
        else:
            keys = (x.int() + self.index).permute(0, 2, 3, 1)
            total = self.table[keys].sum(3, dtype=torch.int32).permute(0, 3, 1, 2)
        # One bias addition BEFORE the original mean and ties-to-even rounding.
        return torch.round((total + self.dc[None, :, None, None]) / self.divisor)


def spatial_shift(x, offsets):
    """Offset order in the published arrays is dy, dx; boundaries are replicated."""
    _, c, h, w = x.shape
    dy, dx = offsets.view(2, 1, c, 1, 1)
    iy = torch.arange(h, device=x.device).view(1, 1, h, 1) + dy
    ix = torch.arange(w, device=x.device).view(1, 1, 1, w) + dx
    x = x.gather(2, iy.clamp(0, h-1).expand_as(x))
    return x.gather(3, ix.clamp(0, w-1).expand_as(x))


class Runtime:
    def __init__(self, key, offsets, layers, device='cuda'):
        self.scale = SPECS[key][2]
        self.offsets = torch.tensor(offsets.astype('int64'), device=device)
        self.layers = [Cache(layer, device) for layer in layers]

    @classmethod
    def archive(cls, path, device='cuda'):
        return cls(*read_archive(Path(path).read_bytes()), device=device)

    @classmethod
    def original(cls, key, device='cuda'):
        return cls(key, *load_source(key), device=device)

    def forward(self, x):
        low = x.remainder(4)
        high = torch.div(x, 4, rounding_mode='floor')
        for i, offset in enumerate(self.offsets):
            dw, pw = self.layers[1+2*i:3+2*i]
            high = high + dw(high + 32)
            if i == 0:
                high = high + (low + self.layers[0](low)).clamp(0, 3)
            high = spatial_shift(high.clamp(-32, 31), offset)
            high = (high + pw(high + 32)).clamp(-32, 31)
        out = self.layers[-1](high + 32)
        if self.scale == 4:
            out = F.pixel_shuffle((out + high).clamp(-128, 127), 4)
        return out.clamp(-128, 127)

    @torch.inference_mode()
    def __call__(self, image):
        n, channels, h, w = image.shape
        x = (image.float() - 128).clamp(-128, 127).view(n*channels, 1, h, w)
        result = sum(torch.rot90(self.forward(torch.rot90(x, k, (2, 3))), -k, (2, 3))
                     for k in range(4))
        result = result.view(n, channels, self.scale*h, self.scale*w)
        return result + (image if self.scale == 1 else 128)


def upstream(key, device='cuda'):
    """Call the public model and inference functions, not our vectorized implementation."""
    folder, stacks, scale, task = SPECS[key]
    module = importlib.import_module('LUT_test.' + task + '.model_LUT')
    model = module.LUT(str(ROOT / 'LUT_test/LUTs' / folder), stacks, scale).to(device).eval()

    @torch.inference_mode()
    def predict(image):
        y = module.inference(model, image.float() - 128)
        return y + image if scale == 1 else y

    return predict
