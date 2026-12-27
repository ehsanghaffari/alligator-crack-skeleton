"""Frozen ResNet-50 features for the image classifiers.

"resnet" is the whole crop, resized and padded to 224 x 224 pixels. "center" is the standard
torchvision center crop, a control that the paper does not report.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from .common import crop, hashfile, key, save


def letterbox(im, side=224):
    return ImageOps.pad(im.convert("RGB"), (side, side), method=Image.Resampling.BILINEAR, color=(124, 116, 104))


def cached_embedding(dest, identity, n):
    try:
        meta = json.loads(dest.with_suffix(".json").read_text())
        if meta != dict(identity=identity, sha256=hashfile(dest)):
            return None
        a = np.load(dest, allow_pickle=False)
        if a.shape == (n, 2048) and np.isfinite(a).all():
            return a
    except (OSError, ValueError, EOFError):
        pass
    return None


def store_embedding(dest, v, identity):
    if v.ndim != 2 or v.shape[1] != 2048 or not np.isfinite(v).all():
        raise ValueError("Invalid embeddings")
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, v)
    tmp.replace(dest)
    save(dest.with_suffix(".json"), dict(identity=identity, sha256=hashfile(dest)))


def embed(d, group, out):
    """Embeddings of all crops in d. Batches are cached in out/cache."""
    import torch
    import torchvision
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.transforms.functional import normalize, to_tensor

    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=weights)
    file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if not hashfile(file).startswith("11ad3fa6"):
        raise ValueError(f"ResNet checkpoint failed its checksum: {file}")
    net.fc = torch.nn.Identity()
    net.cuda().eval()
    info = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), sha256=hashfile(file))
    metadata = out / "backbone.json"
    if metadata.exists() and json.loads(metadata.read_text()) != info:
        raise ValueError("ResNet checkpoint or version changed")
    if not metadata.exists():
        save(metadata, info)
    transform = weights.transforms()
    batches = {"resnet": [], "center": []}
    for i in tqdm(range(0, len(d), 32), desc="ResNet-50 features, " + group):
        part = d.iloc[i : i + 32]
        ims = None
        for view in batches:
            dest = out / "cache" / f"embedding_{group}_{view}_{i}.npy"
            identity = key(json.dumps([view, info, part[["id", "sha", "box"]].values.tolist()], sort_keys=True))
            v = cached_embedding(dest, identity, len(part))
            if v is None:
                if ims is None:
                    ims = [crop(r) for r in part.itertuples()]
                data = torch.stack([transform(im) if view == "center" else normalize(to_tensor(letterbox(im)), transform.mean, transform.std) for im in ims])
                with torch.inference_mode():
                    v = net(data.cuda()).cpu().numpy()
                store_embedding(dest, v, identity)
            batches[view].append(v)
    return {view: np.vstack(rows) for view, rows in batches.items()}
