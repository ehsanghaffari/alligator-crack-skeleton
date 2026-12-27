"""Checks that need no images, weights or GPU:  python -m pytest"""
import json

import numpy as np
import pytest
from PIL import Image

from crackskel import sampling
from crackskel.classifiers import cutoff
from crackskel.common import INPUTS, hashfile, read
from crackskel.embeddings import letterbox
from crackskel.features import damaged, describe, features
from crackskel.mask_cache import load_mask, store_mask
from experiments.make_supplementary_figures import crops_s1, crops_s2
from experiments.sample_training_crops import REGIONS, plan


def ring(gap=False):
    m = np.zeros((128, 128), bool)
    m[8:120, 8:120] = True
    m[10:118, 10:118] = False
    if gap:
        m[:16, 60] = False
    return m


def test_enclosed_region():
    assert features(ring())[0] == 1 and features(ring())[1] > 14
    assert features(ring(gap=True))[:3] == [0, 0, 0]
    assert features(np.zeros((40, 40), bool)) == [0] * 9


@pytest.mark.parametrize("x", [0, 3, 7])
def test_straight_line_has_two_endpoints(x):
    a = np.zeros((8, 8), bool)
    a[1:7, x] = True
    assert features(a)[4:6] == features(a.T)[4:6] == [0, 2]


def test_deletion_only_removes_foreground():
    m = ring()
    for _, x in damaged(m, 1):
        assert (x <= m).all() and len(describe(x)) == 19


def test_threshold_respects_target_with_ties():
    for n in (20, 100, 250):
        for p in (np.ones(n), np.arange(n, dtype=float), np.arange(n, dtype=float) // 4):
            for a in (0.02, 0.05, 0.1):
                assert (p >= cutoff(np.zeros(n), p, a)).sum() <= int(n * a)


def test_mask_cache_rejects_other_sizes_and_damage(tmp_path):
    f = tmp_path / "m.npz"
    store_mask(f, ring())
    assert np.array_equal(load_mask(f, (128, 128)), ring())
    assert load_mask(f, (64, 64)) is None
    np.savez(f, mask=~ring(), digest="wrong")
    assert load_mask(f, (128, 128)) is None


def test_letterbox_keeps_the_whole_crop():
    a = np.zeros((900, 40, 3), np.uint8)
    a[:20, :, 0] = a[-20:, :, 2] = 255
    im = np.asarray(letterbox(Image.fromarray(a)))
    assert im.shape == (224, 224, 3) and im[..., 0].max() > 200 and im[..., 2].max() > 200


def test_training_sampling(tmp_path):
    for s in ("train", "val", "test"):
        (tmp_path / s).mkdir()
    for region in REGIONS:
        # alligator, pothole image, other distress, linear, mixed
        for i, lab in enumerate(["2", "0 4", "1 3", "0", "2 0"]):
            p = tmp_path / "train" / f"{region}_{i}.jpg"
            Image.new("RGB", (200, 200)).save(p)
            p.with_suffix(".txt").write_text("\n".join(c + " .5 .5 .5 .5" for c in lab.split()))
    d = plan(tmp_path, per=2)
    assert len(d) == 12 and d.truth.sum() == 6 and set(d.edges) == {"[30, 30, 170, 170]"}
    assert not d.stem.str.endswith("_1").any()


def test_test_sampling(tmp_path):
    rng = np.random.default_rng(23)

    def image(rel):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (200, 200), dtype="uint8")).save(p)
        return hashfile(p)

    inputs, out = tmp_path / "inputs", tmp_path / "out"
    inputs.mkdir()
    out.mkdir()
    old = "train/images/Japan_000001.jpg"
    (inputs / "training_candidates.csv").write_text(f'id,region,truth,path,sha,edges,short,keep\n0,Japan,1,{old},{image("RDD_SPLIT/" + old)},"[0, 0, 140, 140]",140,1\n')
    dev = "Attain/Attain_SMP_WS_V1.0/Images/Attain_SMP_WS_v1_000002.jpg"
    (inputs / "development_images.csv").write_text(f"path,sha\n{dev},{image(dev)}\n")
    for split, region, count in (("train", "Japan", 180), ("val", "India", 14)):
        lab = tmp_path / "RDD_SPLIT" / split / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            stem = f"{region}_{100 + 20 * i}"
            image(f"RDD_SPLIT/{split}/images/{stem}.jpg")
            (lab / (stem + ".txt")).write_text("0 0.3 0.5 0.4 0.6\n2 0.7 0.5 0.4 0.6" if region == "India" else f"{2 * (i % 2)} 0.5 0.5 0.6 0.6")
    image("Attain/Attain_SMP_WS_V2.0/Images/Attain_SMP_WS_v2_000001.jpg")
    p = tmp_path / "Attain" / "Attain_SMP_WS_V2.0" / "Labels"
    p.mkdir(parents=True)
    (p / "Attain_SMP_WS_v2_000001.xml").write_text("<annotation><object><name>Linear crack - Low</name><bndbox><xmin>15</xmin><ymin>10</ymin><xmax>175</xmax><ymax>160</ymax></bndbox></object></annotation>")
    sampling.prepare(out, tmp_path, inputs)
    d = read(out / "manifest.csv")
    assert len(d) == 196 and d.sha.is_unique and set(d.role) == {"train", "cal", "cut", "test"}
    assert not set(d.block[d.role == "cut"]) & set(d.block[d.role == "cal"])
    assert d[d.region == "India"].truth.value_counts().to_dict() == {0: 7, 1: 7}
    assert isinstance(json.loads(d.box[0]), list)


def test_training_and_figure_crops():
    d = sampling.training_crops(read(INPUTS / "training_candidates.csv"))
    assert len(d) == 458 and d.id.is_unique
    a, b = crops_s1(d), crops_s2(d)
    assert list(zip(a.region, a.truth)) == [(r, t) for r in ("China_Drone", "China_MotorBike", "Japan") for t in (0, 1)]
    assert list(zip(b.region, b.truth)) == [("China_MotorBike", 1), ("Japan", 0), ("China_Drone", 1), ("China_MotorBike", 0), ("Japan", 0), ("China_Drone", 1)]
