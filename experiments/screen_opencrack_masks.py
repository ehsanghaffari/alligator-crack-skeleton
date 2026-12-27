"""Screen the masks of the public OpenCrack nnU-Net on the 458 training crops (Section S3 of the supplement).

    python -m experiments.screen_opencrack_masks

Downloads the weights (268 MB) on first use and needs the images. The limits in
configs/opencrack.json were fixed before any OpenCrack mask was seen, but after the results with
SAM 3 and the Crack500 U-Net were known. The masks did not meet the limits, so no calibration,
threshold or test crop was segmented with this model. Results go to outputs/opencrack.
"""
import json
import shutil
import urllib.request

import numpy as np

from crackskel import transfer as T
from crackskel.common import INPUTS, OUTPUTS, ROOT, hashfile, read, save, table
from crackskel.features import F
from crackskel.sampling import training_crops

OUT = OUTPUTS / "opencrack"


def weights_file(c):
    f = ROOT / c["weights"]
    if not f.is_file():
        print("Downloading", c["weights_url"])
        f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_suffix(".part")
        with urllib.request.urlopen(c["weights_url"], timeout=60) as q, open(t, "wb") as o:
            shutil.copyfileobj(q, o, 1 << 20)
        t.replace(f)
    if hashfile(f) != c["weights_sha256"]:
        raise ValueError(f"{f} is incomplete or not the expected file. Delete it and try again.")
    return f


def build(c):
    import torch

    from crackskel import opencrack_net

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = opencrack_net.load(weights_file(c)).to(dev)
    return lambda im: opencrack_net.predict(net, dev, np.asarray(im.convert("RGB")))


def screen(x, r):
    """Shares of very small and very large masks, and whether they meet the limits."""
    small, large = x.fg < r["small_mask_pixels"], x.f3 > r["large_mask_share"]
    group = small.groupby([x.region, x.truth]).mean()
    v = dict(crops=len(x), empty=int((x.fg == 0).sum()), small=int(small.sum()), small_share=float(small.mean()))
    v["small_share_by_group"] = {f"{a}, {'alligator' if b else 'linear'}": float(q) for (a, b), q in group.items()}
    v |= dict(large=int(large.sum()), large_share=float(large.mean()))
    v["passed"] = bool(small.mean() <= r["small_share_max"] and group.max() <= r["small_share_group_max"] and large.mean() <= r["large_share_max"])
    return v


def main():
    c = json.loads((ROOT / "configs" / "opencrack.json").read_text(encoding="utf-8"))
    d = training_crops(read(INPUTS / "training_candidates.csv"))
    T.check_images(d)
    x = T.extract(d, lambda: build(c), OUT / "masks", "training crops")
    table(x[["id", "region", "truth", "fg", *F]], OUT / "training_masks.csv")
    v = screen(x, c["limits"])
    save(OUT / "screening.json", v)
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
