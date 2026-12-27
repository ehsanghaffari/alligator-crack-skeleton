"""OpenCrack nnU-Net: network and prediction steps of nnU-Net v2, written in plain PyTorch.

No nnU-Net installation is needed. Layer names follow PlainConvUNet, and
prediction follows nnUNetPredictor with its default settings: z-score per channel,
zero padding to 256 x 256, half-overlapping tiles with Gaussian weights, and mirroring on both axes.
"""
import pickle

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d

WIDTHS, PATCH = (32, 64, 128, 256, 512, 512, 512), 256


class Unit(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.conv = nn.Conv2d(a, b, 3, stride, 1, bias=True)
        self.norm = nn.InstanceNorm2d(b, eps=1e-5, affine=True)
        self.nonlin = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        return self.nonlin(self.norm(self.conv(x)))


class Stack(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.convs = nn.Sequential(Unit(a, b, stride), Unit(b, b, 1))

    def forward(self, x):
        return self.convs(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        w = (3,) + WIDTHS
        self.stages = nn.Sequential(*[nn.Sequential(Stack(w[i], w[i + 1], 1 if i == 0 else 2)) for i in range(7)])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        w = WIDTHS[::-1]
        self.transpconvs = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i + 1], 2, 2, bias=True) for i in range(6)])
        self.stages = nn.ModuleList([Stack(2 * w[i + 1], w[i + 1]) for i in range(6)])
        self.seg_layers = nn.ModuleList([nn.Conv2d(w[i + 1], 2, 1, bias=True) for i in range(6)])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()

    def forward(self, x):
        skips = []
        for s in self.encoder.stages:
            x = s(x)
            skips.append(x)
        for i in range(6):
            x = self.decoder.stages[i](torch.cat((self.decoder.transpconvs[i](x), skips[-(i + 2)]), 1))
        return self.decoder.seg_layers[-1](x)


class Ignored:
    """Stands in for every stored object that is not a tensor. It does nothing."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass

    def __setitem__(self, k, v):
        pass

    def append(self, v):
        pass

    def extend(self, v):
        pass


class Safe:
    """Pickle module for torch.load that can build tensors and plain containers only."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            tensor = module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter")
            storage = module == "torch" and name.endswith("Storage") and name.isidentifier()
            if tensor or storage or (module, name) == ("collections", "OrderedDict"):
                return super().find_class(module, name)
            return Ignored


def load(path):
    """Read the weights without running any code stored in the file."""
    ck = torch.load(path, map_location="cpu", pickle_module=Safe, weights_only=False)
    axes = ck.get("inference_allowed_mirroring_axes")
    if axes is None or tuple(axes) != (0, 1):
        raise ValueError(f"unexpected mirroring axes {axes}")
    state = {}
    for k, v in ck["network_weights"].items():
        for prefix in ("module.", "_orig_mod."):
            k = k.removeprefix(prefix)
        # nnU-Net stores each layer up to four times under different names
        if not k.startswith("decoder.encoder.") and ".all_modules." not in k:
            state[k] = v
    net = Net()
    net.load_state_dict(state, strict=True)
    return net.eval()


def starts(n):
    k = int(np.ceil((n - PATCH) / (PATCH / 2))) + 1
    return [0] if k == 1 else [int(np.round((n - PATCH) / (k - 1) * i)) for i in range(k)]


def weights(dev):
    d = np.zeros(PATCH)
    d[PATCH // 2] = 1
    g = gaussian_filter1d(d, PATCH / 8, mode="constant", cval=0)
    g = np.multiply.outer(g, g)
    g = torch.from_numpy(g / (g.max() / 10)).to(dev, torch.half)
    g[g == 0] = g[g > 0].min()
    return g


def predict(net, dev, rgb):
    """Crack mask of an RGB uint8 image at its own size. A pixel is crack when that class scores higher."""
    out = np.zeros(rgb.shape[:2], bool)
    some = rgb.any(2)
    if not some.any():
        return out
    r, c = np.flatnonzero(some.any(1)), np.flatnonzero(some.any(0))
    box = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
    x = np.moveaxis(rgb[box], 2, 0).astype(np.float32)
    for ch in x:
        m, s = ch.mean(), ch.std()
        ch -= m
        ch /= max(s, 1e-8)
    h, w = x.shape[1:]
    H, W = max(h, PATCH), max(w, PATCH)
    top, left = (H - h) // 2, (W - w) // 2
    full = np.zeros((3, H, W), np.float32)
    full[:, top:top + h, left:left + w] = x
    full = torch.from_numpy(full).to(dev)
    total, count, g = torch.zeros((2, H, W), dtype=torch.half, device=dev), torch.zeros((H, W), dtype=torch.half, device=dev), weights(dev)
    with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
        for i in starts(H):
            for j in starts(W):
                t = full[None, :, i:i + PATCH, j:j + PATCH]
                p = net(t)
                for ax in ((2,), (3,), (2, 3)):
                    p += torch.flip(net(torch.flip(t, ax)), ax)
                total[:, i:i + PATCH, j:j + PATCH] += (p / 4)[0] * g
                count[i:i + PATCH, j:j + PATCH] += g
    total /= count
    if not torch.isfinite(total).all():
        raise ValueError("the model returned invalid values")
    out[box] = (total[1] > total[0])[top:top + h, left:left + w].cpu().numpy()
    return out
