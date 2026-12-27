"""Draw Figures S1 and S2 of the supplement.

    python -m experiments.make_supplementary_figures S1
    python -m experiments.make_supplementary_figures S2

S1 shows masks of the Crack500 U-Net and needs its checkpoint, which is not public. S2 shows masks of
the OpenCrack nnU-Net, whose weights are downloaded. Both need the images of their six crops. Masks
from an earlier run in outputs/ are used again. The crops and overlays are those of the paper.
The arrangement of the panels is different. Figures go to outputs/figures.
"""
import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion

from crackskel import transfer as T
from crackskel.common import INPUTS, OUTPUTS, ROOT, crop, read
from crackskel.features import skeletonize
from crackskel.sampling import training_crops
from experiments import run_crack500_study, screen_opencrack_masks


def crops_s1(train):
    """The first crop by identifier of every region and class."""
    return train.sort_values("id").groupby(["region", "truth"]).head(1).sort_values(["region", "truth"])


def crops_s2(train):
    """The first six crops set aside for the visual check, in an order fixed by hashed identifiers."""
    k = train.assign(order=[hashlib.sha256(i.encode()).hexdigest() for i in train.id]).sort_values("order")
    return k.groupby(["region", "truth"]).head(5).head(6).drop(columns="order")


def outline(m):
    return m & ~binary_erosion(m)


def draw(d, masks, overlay, file):
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    for i, (part, r) in enumerate(zip(fig.subfigures(3, 2, wspace=0.05, hspace=0.05).flat, d.itertuples())):
        photo = np.asarray(crop(r))
        with np.load(masks / f"{r.id}.npz", allow_pickle=False) as z:
            m = z["mask"].astype(bool)
        marked = photo.copy()
        marked[overlay(m)] = (255, 0, 0)
        for ax, a in zip(part.subplots(1, 3), (photo, m, marked)):
            ax.imshow(a, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.axis("off")
        part.suptitle(f"({'abcdef'[i]}) {r.region.replace('_', ' ')}, {'alligator' if r.truth else 'linear'}", x=0.02, ha="left", fontsize=11)
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=300)
    plt.close(fig)
    print("Saved", file)


def main(name):
    d = training_crops(read(INPUTS / "training_candidates.csv"))
    if name == "S1":
        run, d, overlay = run_crack500_study, crops_s1(d), skeletonize
        build = lambda: run.build(run.config())
    else:
        run, d, overlay = screen_opencrack_masks, crops_s2(d), outline
        build = lambda: run.build(json.loads((ROOT / "configs" / "opencrack.json").read_text(encoding="utf-8")))
    T.check_images(d)
    T.extract(d, build, run.OUT / "masks", "Figure " + name)
    draw(d, run.OUT / "masks", overlay, OUTPUTS / "figures" / f"Figure_{name}.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("figure", choices=["S1", "S2"])
    main(a.parse_args().figure)
