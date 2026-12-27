"""Repeat the comparison with masks of a U-Net trained on Crack500 (Section 3.7 of the paper).

    python -m experiments.run_crack500_study
    python -m experiments.run_crack500_study --crack500-images FOLDER

Needs the images and the checkpoint named in configs/crack500_unet.json. The checkpoint is not public.
Run experiments.run_sam3_study first, because this script uses its crop list. The second form first looks
for the segmenter's training images among the images of this study. Results go to outputs/crack500.
Test crops are segmented only after the thresholds are locked. An interrupted run continues.
"""
import argparse
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crackskel import transfer as T
from crackskel.classifiers import summarize
from crackskel.common import DATASETS, OUTPUTS, ROOT, hashfile, save, table
from crackskel.sampling import descriptor

OUT = OUTPUTS / "crack500"


def config():
    c = json.loads((ROOT / "configs" / "crack500_unet.json").read_text(encoding="utf-8"))
    ck = ROOT / c["checkpoint"]
    if not ck.is_file():
        raise FileNotFoundError(f"{ck} not found. The checkpoint of the paper is not public.")
    if hashfile(ck) != c["checkpoint_sha256"]:
        raise ValueError(f"{ck} is not the checkpoint used in the paper")
    return c


def build(c):
    import torch

    from crackskel.crack500_unet import UNet, preprocess, restore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = UNet(3, c["base_channels"])
    net.load_state_dict(torch.load(ROOT / c["checkpoint"], map_location="cpu", weights_only=True), strict=True)
    net.to(dev).eval()

    def segment(im):
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        x, box = preprocess(a, c["image_size"])
        with torch.inference_mode():
            p = torch.sigmoid(net(torch.from_numpy(x)[None].to(dev)))[0, 0].float().cpu().numpy()
        if not np.isfinite(p).all():
            raise ValueError("The model returned invalid values")
        return restore(p, box, *a.shape[:2]) >= c["probability_threshold"]

    return segment


def overlap(folder, d):
    """Exact and near copies of the segmenter's training images among the study images."""
    frames = d.drop_duplicates("sha")
    known = [descriptor(DATASETS / p) for p in frames.path]
    h, t = np.array([k[0] for k in known]), np.array([k[1] for k in known])
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    exact, near = [], []
    for p in files:
        a, b = descriptor(p)
        if hashfile(p) in set(frames.sha):
            exact.append(p.name)
        elif np.count_nonzero(h != a, axis=1).min() <= 5 or (t @ b).max() >= 0.985:
            near.append(p.name)
    print(f"Screened {len(files)} images: {len(exact)} exact and {len(near)} similar.")
    if exact:
        raise ValueError("Training images of the segmenter are also study images")


def main(images):
    d = T.manifest()
    T.selftest()
    c = config()
    T.check_images(d)
    if images:
        overlap(images, d)
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["numpy", "pandas", "scipy", "scikit-image", "scikit-learn", "torch", "pillow"]
    now = dict(config=c, code={p.name: hashfile(p) for p in sorted((ROOT / "crackskel").glob("*.py"))}, versions={n: md.version(n) for n in names})
    f = OUT / "protocol.json"
    if f.exists() and json.loads(f.read_text(encoding="utf-8")) != now:
        raise RuntimeError(f"Settings changed since this run began. Move {OUT} aside to start a new run.")
    save(f, now)
    src = T.extract(d[d.role != "test"], lambda: build(c), OUT / "masks", "source crops")
    table(src, OUT / "source_features.csv")
    models, t = T.fit(src)
    lock = OUT / "threshold_lock.json"
    if lock.exists() and json.loads(lock.read_text()) != t:
        raise RuntimeError("The source thresholds differ from the locked ones")
    save(lock, t)
    cu = T.apply(models, src[src.role == "cut"])
    table(pd.DataFrame([dict(method=k, **summarize(cu.truth, cu[k], t[k], False)) for k in T.SETS]), OUT / "source_threshold_check.csv")
    print("Source models and thresholds locked. Test crops start now.")
    x = T.apply(models, T.extract(d[d.role == "test"], lambda: build(c), OUT / "masks", "test crops"))
    table(x, OUT / "test_predictions.csv")
    r = T.intervals(x, t)
    table(r, OUT / "intervals.csv")
    table(T.mask_counts(pd.concat([src, x])), OUT / "mask_counts.csv")
    print(r[r.group == "Mean"].round(4).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--crack500-images", type=Path)
    main(a.parse_args().crack500_images)
