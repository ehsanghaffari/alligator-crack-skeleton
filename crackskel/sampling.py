"""Draw the calibration, threshold and test crops.

Expected folders under CRACK_DATASETS:
  RDD_SPLIT/{train,val,test}/{images,labels}         RDD2022 images with YOLO labels, 0 = longitudinal,
                                                     1 = transverse, 2 = alligator, 3 = other, 4 = pothole
  Attain/Attain_SMP_WS_V2.0/{Images,Labels}          Attain images with Pascal VOC labels

RDD2022 images come from train and val only. Images from China and Japan give the calibration and
threshold crops. All other groups are test groups.
"""
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from tqdm import tqdm

from .common import DATASETS, INPUTS, hashfile, key, read, save, table

SEED = 20261220
MARGIN, MIN_SIDE = 0.2, 96
COLUMNS = ["id", "path", "sha", "region", "role", "truth", "box", "short", "aspect", "block", "mixed"]


def labels(p, w, h):
    """Yield (index, 1 for alligator or 0 for linear, box in pixels) for each eligible object."""
    if p.suffix.lower() == ".xml":
        for i, obj in enumerate(ET.parse(p).getroot().findall(".//object")):
            name = obj.findtext("name", "").lower()
            match = re.fullmatch(r"\s*(alligator|linear)\s+crack\s*-\s*(high|low)\s*", name)
            if not match:
                if "linear crack" in name or "alligator crack" in name:
                    raise ValueError(f"Unexpected label in {p}: {name}")
                continue
            yield i, int(match.group(1) == "alligator"), [float(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
    else:
        for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines()):
            if not line.strip():
                continue
            c, x, y, u, v = map(float, line.split())
            if c in [0, 1, 2]:
                yield i, int(c == 2), [(x - u / 2) * w, (y - v / 2) * h, (x + u / 2) * w, (y + v / 2) * h]


def descriptor(p):
    """63-bit perceptual hash and normalized 32 x 32 grayscale thumbnail."""
    with Image.open(p) as im:
        im.draft("L", (96, 96))
        a = np.asarray(im.convert("L").resize((32, 32)), float)
    z = dctn(a, norm="ortho")[:8, :8].ravel()[1:]
    b = a.ravel() - a.mean()
    return z > np.median(z), (b / max(np.linalg.norm(b), 1e-9)).astype("f")


def splitname(p):
    prefix, i = Path(p).stem.rsplit("_", 1)
    return prefix, int(i)


def block(group, number):
    """Blocks of 20 consecutive file numbers."""
    return f"{group}_{number // 20}"


def frame_order(pool, rng):
    """Images in random order, each with one random box per eligible type."""
    frames = defaultdict(lambda: defaultdict(list))
    for row in pool:
        frames[row["path"]][row["truth"]].append(row)
    keys = sorted(frames)
    for i in rng.permutation(len(keys)):
        frame = frames[keys[i]]
        yield {t: rows[rng.integers(len(rows))] for t, rows in sorted(frame.items())}


def choose(frame, accepted, limit, rng):
    """In an image with both types, take the type with fewer accepted crops."""
    available = [y for y in frame if accepted[y] < limit]
    if not available:
        return None
    smallest = min(accepted[y] for y in available)
    available = [y for y in available if accepted[y] == smallest]
    return frame[int(rng.choice(available))]


def calibration_split(cal):
    """Split the source crops by block into calibration and threshold crops. No model score is used."""
    from sklearn.model_selection import GroupShuffleSplit

    best = None
    for i, j in GroupShuffleSplit(n_splits=300, test_size=0.6, random_state=37).split(cal, groups=cal.block):
        left, right = cal.iloc[i], cal.iloc[j]
        if any(t.truth.nunique() != 2 or t.truth.value_counts().min() < 20 for t in (left, right)):
            continue
        if any(set(t.region) != set(cal.region) for t in (left, right)):
            continue
        neg = int((right.truth == 0).sum())
        # Prefer at least 100 linear threshold crops, then similar shares of every group and class.
        loss = sum(abs((right.region.eq(r) & right.truth.eq(y)).sum() - 0.6 * len(g)) for (r, y), g in cal.groupby(["region", "truth"]))
        quality = (min(neg, 100), -loss)
        if best is None or quality > best[0]:
            best = quality, right.index
    if best is None:
        raise ValueError("Both parts need every source group and at least 20 crops of each class.")
    return best[1]


def training_crops(candidates):
    """The kept rows of inputs/training_candidates.csv as manifest rows."""
    c = candidates[candidates.keep == 1]
    box = c.edges.map(json.loads)
    d = pd.DataFrame(dict(id="dev_" + c.id.astype(str), path="RDD_SPLIT/" + c.path, sha=c.sha, region=c.region, role="train", truth=c.truth, box=c.edges, short=c.short))
    d["aspect"] = [min(b[2] - b[0], b[3] - b[1]) / max(b[2] - b[0], b[3] - b[1]) for b in box]
    d["block"] = [block(*splitname(p)) for p in d.path]
    return d


def used_images(inputs):
    """SHA-256 to path for every image used before: training candidates and development images."""
    c, old = read(inputs / "training_candidates.csv"), read(inputs / "development_images.csv")
    return dict(zip(c.sha, "RDD_SPLIT/" + c.path)) | dict(zip(old.sha, old.path))


def prepare(out, datasets=DATASETS, inputs=INPUTS):
    """Write manifest.csv, sampling_summary.csv, counts.json and exclusions.json to out."""
    train = training_crops(read(inputs / "training_candidates.csv"))
    history = used_images(inputs)
    banned = set(history)
    ids = defaultdict(set)
    for p in history.values():
        prefix, num = splitname(p)
        ids[prefix].update(range(num - 2, num + 3))
    counts, reject, selected, pools = Counter(), [], [], defaultdict(list)

    folders = [(datasets / "RDD_SPLIT" / split / "images", "txt") for split in ("val", "train")]
    folders.append((datasets / "Attain" / "Attain_SMP_WS_V2.0" / "Images", "xml"))
    for folder, kind in folders:
        if not folder.exists():
            raise FileNotFoundError(folder)
        base = folder.parent / ("Labels" if kind == "xml" else "labels")
        annotations = {p.stem: p for p in base.rglob("*") if p.suffix.lower() == "." + kind}
        for p in tqdm(sorted(folder.rglob("*")), desc="Inventory " + folder.parent.name):
            if p.suffix.lower() not in (".jpg", ".png", ".jpeg"):
                continue
            prefix, num = splitname(p)
            if num in ids[prefix]:
                counts["old_or_neighbor"] += 1
                continue
            if p.stem not in annotations:
                raise FileNotFoundError(f"No label file for {p}")
            with Image.open(p) as im:
                w, h = im.size
            group = "Attain_V2" if kind == "xml" else prefix
            role = "cal" if prefix in set(train.region) else "test"
            rel = p.relative_to(datasets).as_posix()
            for i, y, (a, b, x, z) in labels(annotations[p.stem], w, h):
                dx, dy = x - a, z - b
                if min(dx, dy) <= 0:
                    counts["invalid"] += 1
                    continue
                box = [max(0, math.floor(a - MARGIN * dx)), max(0, math.floor(b - MARGIN * dy)), min(w, math.ceil(x + MARGIN * dx)), min(h, math.ceil(z + MARGIN * dy))]
                sides = box[2] - box[0], box[3] - box[1]
                if min(sides) < MIN_SIDE:
                    counts["small"] += 1
                    continue
                pools[group].append(dict(id=key(f"{rel}#{i}")[:20], path=rel, region=group, role=role, truth=y, box=json.dumps(box), short=min(sides), aspect=min(sides) / max(sides), block=block(group, num)))

    # Every candidate is compared with all used and all accepted images.
    cap = len(history) + 4000
    hashes, thumbs, source = np.empty((cap, 63), bool), np.empty((cap, 1024), "f"), []

    def add(f, desc):
        hashes[len(source)], thumbs[len(source)] = desc
        source.append(f)

    for digest, p in tqdm(history.items(), desc="Used images"):
        if hashfile(datasets / p) != digest:
            raise ValueError("Changed image " + p)
        add(p, descriptor(datasets / p))
    rng = np.random.default_rng(SEED)
    for region, pool in tqdm(sorted(pools.items()), desc="Selection"):
        accepted = Counter()
        attain = region == "Attain_V2"
        limit = 150 if pool[0]["role"] == "cal" else (850 if attain else 160)
        by_path = defaultdict(list)
        if attain:
            for r in pool:
                by_path[r["path"]].append(r)
        for frame in frame_order(pool, rng):
            if sum(accepted.values()) >= (limit if attain else 2 * limit):
                break
            if attain:
                options = by_path[next(iter(frame.values()))["path"]]
                r = options[rng.integers(len(options))]
            else:
                r = choose(frame, accepted, limit, rng)
            if r is None:
                continue
            r["mixed"] = int(len(frame) > 1)
            p = datasets / r["path"]
            prefix, num = splitname(p)
            if num in ids[prefix]:
                continue
            digest = hashfile(p)
            if digest in banned:
                counts["exact"] += 1
                continue
            ph, th = descriptor(p)
            k = len(source)
            dist = np.count_nonzero(ph != hashes[:k], axis=1)
            sim = thumbs[:k] @ th
            banned.add(digest)
            if dist.min() <= 5 or sim.max() >= 0.985:
                reject.append(dict(image=r["path"], hash_neighbor=source[dist.argmin()], distance=int(dist.min()), thumb_neighbor=source[sim.argmax()], correlation=float(sim.max())))
                continue
            r["sha"] = digest
            selected.append(r)
            accepted[r["truth"]] += 1
            # Neighboring file numbers are skipped in RDD2022 only.
            ids[prefix].update([num] if attain else range(num - 2, num + 3))
            add(r["path"], (ph, th))
        for y in (0, 1):
            counts[f"{region}_{y}"] = accepted[y]
    save(out / "exclusions.json", reject)
    save(out / "counts.json", dict(counts))
    a = pd.DataFrame(selected)
    if not len(a) or "Attain_V2" not in set(a.region):
        raise RuntimeError("No Attain test crops. See counts.json")
    a.loc[calibration_split(a[a.role == "cal"]), "role"] = "cut"
    table(a.groupby(["role", "region", "truth", "mixed"]).size().rename("count").reset_index(), out / "sampling_summary.csv")
    d = pd.concat([train, a], ignore_index=True)[COLUMNS].fillna({"mixed": -1})
    assert d.id.is_unique and d.groupby("sha").role.nunique().max() == 1
    table(d, out / "manifest.csv")
