"""Draw the training candidates from RDD2022 (China drone, China motorbike and Japan).

    python -m experiments.sample_training_crops

This is our own implementation of the sampling in experiments/g_rdd_gate.py of Dai et al. (2026),
https://github.com/DarkyMay/CUSA, with the same seed. It writes outputs/training_candidates.csv and
compares it with the list used in the paper, inputs/training_candidates.csv.
"""
import random
from collections import Counter

import pandas as pd
from PIL import Image

from crackskel.common import DATASETS, INPUTS, OUTPUTS, hashfile, read, table

REGIONS = ["China_Drone", "China_MotorBike", "Japan"]
SEED, PER_CLASS = 20260728, 150


def index_images(root):
    """Stem to (split, image, label) over the train, val and test folders."""
    index = {}
    for split in ("train", "val", "test"):
        folder = root / split
        if not folder.exists():
            raise FileNotFoundError(folder)
        wanted = lambda p: any(p.stem.startswith(r + "_") for r in REGIONS)
        labs = {p.stem: p for p in folder.rglob("*.txt") if wanted(p)}
        for path in folder.rglob("*.jpg"):
            if not wanted(path):
                continue
            if path.stem in index:
                raise ValueError("Duplicate image name " + path.stem)
            if path.stem not in labs:
                raise FileNotFoundError(f"No label file for {path}")
            index[path.stem] = (split, path, labs.pop(path.stem))
        if labs:
            raise ValueError("Label without image: " + next(iter(labs)))
    return index


def plan(root, per=PER_CLASS):
    rng, index, result = random.Random(SEED), index_images(root), []
    for reg in REGIONS:
        buckets = {1: [], 0: []}
        for stem in sorted(k for k in index if k.startswith(reg + "_")):
            split, path, label = index[stem]
            boxes = []
            for line, t in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                if t.strip():
                    c, *v = t.split()
                    boxes.append((int(c), line, *map(float, v)))
            ids = {b[0] for b in boxes}
            truth = int(2 in ids)
            # Linear crops come only from images without alligator cracks or potholes.
            if not truth and 4 in ids:
                continue
            buckets[truth] += [(split, path, b) for b in boxes if b[0] in ((2,) if truth else (0, 1))]
        for truth in (1, 0):
            bag = buckets[truth]
            if len(bag) < per:
                raise ValueError(f"Only {len(bag)} boxes for {reg}, class {truth}")
            # The size check follows the shuffle, so a box without area keeps its place in the order.
            rng.shuffle(bag)
            for split, path, (c, line, x, y, w, b) in bag[:per]:
                with Image.open(path) as im:
                    W, H = im.size
                x0, y0, x1, y1 = [round(v) for v in ((x - w / 2) * W, (y - b / 2) * H, (x + w / 2) * W, (y + b / 2) * H)]
                dx, dy = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
                edges = [int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(W, x1 + dx)), int(min(H, y1 + dy))]
                short = min(edges[2] - edges[0], edges[3] - edges[1]) if min(w, b) > 0 else 0
                result.append(dict(id=len(result), region=reg, truth=truth, split=split, stem=path.stem, path=path.relative_to(root).as_posix(), sha=hashfile(path), line=line, raw=c, box=str([x0, y0, x1, y1]), edges=str(edges), short=short, keep=int(short >= 96)))
    return pd.DataFrame(result)


def main():
    d = plan(DATASETS / "RDD_SPLIT")
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    table(d, OUTPUTS / "training_candidates.csv")
    k = d[d.keep == 1]
    print(f"{len(d)} candidates, {len(k)} kept:", dict(Counter(zip(k.region, k.truth))))
    same = d.astype(str).equals(read(INPUTS / "training_candidates.csv").astype(str))
    print("Identical to the list used in the paper." if same else "DIFFERENT from the list used in the paper.")


if __name__ == "__main__":
    main()
