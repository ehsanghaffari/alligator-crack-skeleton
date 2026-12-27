"""U-Net trained on Crack500, and the input handling used to train it."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    def __init__(self, cin=3, base=64):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.e1, self.e2, self.e3, self.e4 = Block(cin, c[0]), Block(c[0], c[1]), Block(c[1], c[2]), Block(c[2], c[3])
        self.b = Block(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.u4 = nn.ConvTranspose2d(c[4], c[3], 2, 2); self.d4 = Block(c[4], c[3])
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, 2); self.d3 = Block(c[3], c[2])
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2); self.d2 = Block(c[2], c[1])
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2); self.d1 = Block(c[1], c[0])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)


def resize(arr, h, w):
    im = Image.fromarray((arr * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.asarray(im).astype(np.float32) / 255.0


def preprocess(img01, size):
    """Keep the aspect ratio, make the longer side equal to size, pad with black, then normalize."""
    H, W = img01.shape[:2]
    scale = size / max(H, W)
    nh, nw = max(1, round(H * scale)), max(1, round(W * scale))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.zeros((size, size, 3), np.float32)
    out[top:top + nh, left:left + nw] = resize(img01, nh, nw)
    out = (out - MEAN) / STD
    return np.ascontiguousarray(out.transpose(2, 0, 1)).astype(np.float32), (top, left, nh, nw)


def restore(prob, box, h, w):
    top, left, nh, nw = box
    return resize(prob[top:top + nh, left:left + nw], h, w)
