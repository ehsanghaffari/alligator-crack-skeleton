"""Crack mask to features.

f0 enclosed regions          f3 crack coverage     f6 components
f1 enclosure ratio           f4 junctions          f7 largest component share
f2 enclosure density         f5 endpoints          f8 junctions per 1,000 skeleton pixels

Mask geometry uses f0 to f3. Mask geometry + skeleton uses f0 to f8.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize as thin

F = [f"f{i}" for i in range(9)]
G = F + ["close" + k for k in F] + ["gap_change"]  # with features of the closed mask
M = G + ["up" + k for k in F]  # with features of the mask predicted at twofold size
EIGHT = np.ones((3, 3))


def clean(mask):
    """Two-dimensional, contiguous boolean copy of a mask."""
    a = np.asarray(mask)
    if a.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {a.shape}")
    if a.dtype == np.bool_:
        a = a.view(np.uint8)
    out = np.empty(a.shape, dtype=np.bool_, order="C")
    np.not_equal(a, 0, out=out)
    return out


def skeletonize(m):
    return thin(clean(m))


def tight(m, pad=5):
    """Crop the mask to its foreground with a small margin."""
    y, x = np.where(m)
    return np.ascontiguousarray(m[max(0, y.min() - pad) : y.max() + pad + 1, max(0, x.min() - pad) : x.max() + pad + 1])


def enclosed_areas(m):
    lab, n = ndi.label(ndi.binary_fill_holes(m) & ~m)
    return np.bincount(lab.ravel())[1:] if n else np.array([], int)


def mask_geometry(m):
    """Enclosed regions, enclosure ratio, enclosure density, coverage and median width."""
    fg = int(m.sum())
    width, holes, length, area = 0.0, 0, 0, 0
    if fg >= 30:
        t = tight(m)
        s = skeletonize(t)
        width = float(2 * np.median(ndi.distance_transform_edt(t)[s])) if s.any() else 0.0
        length = int(s.sum())
        areas = enclosed_areas(t)
        holes = len(areas)
        area = int(max(areas)) if holes else 0
    return dict(holes=holes, ratio=float(np.sqrt(area) / max(width, 1)), density=holes / max(1, length), foreground=fg / m.size, width=width)


def features(m):
    """The nine features f0 to f8."""
    m = clean(m)
    s = skeletonize(m)
    n = int(s.sum())
    lab, components = ndi.label(s, EIGHT)
    sizes = np.bincount(lab.ravel())[1:]
    neighbors = ndi.convolve(s.astype("uint8"), np.ones((3, 3), dtype="uint8"), mode="constant", cval=0) - s
    junctions = ndi.label(s & (neighbors >= 3), EIGHT)[1]
    endpoints = int((s & (neighbors == 1)).sum())
    g = mask_geometry(m)
    return [g["holes"], g["ratio"], g["density"], g["foreground"], junctions, endpoints, components, max(sizes, default=0) / max(n, 1), 1000 * junctions / max(n, 1)]


def describe(m):
    """Features of the mask, features of the mask after closing, and the share of changed pixels."""
    m = clean(m)
    # The closing disk has a radius of half the median width, limited to 1 to 5 pixels.
    rad = int(np.clip(round(mask_geometry(m)["width"] / 2), 1, 5))
    y, x = np.ogrid[-rad : rad + 1, -rad : rad + 1]
    v = ndi.binary_closing(np.pad(m, rad), structure=x * x + y * y <= rad * rad)[rad:-rad, rad:-rad]
    return dict(zip(G, features(m) + features(v) + [float(np.mean(m != v))]))


def damaged(m, seed):
    """Foreground deletion: 5 x 5 squares around 1%, 3% and 5% of the skeleton pixels."""
    s = np.argwhere(skeletonize(m))
    order = np.random.default_rng(seed).permutation(len(s))
    for f in (0.01, 0.03, 0.05):
        x = m.copy()
        for i, j in s[order[: int(f * len(s))]]:
            x[max(i - 2, 0) : i + 3, max(j - 2, 0) : j + 3] = False
        yield f, x
