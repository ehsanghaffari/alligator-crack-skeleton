"""The main experiment: SAM 3 masks, features, classifiers, locked thresholds, evaluation.

    python -m experiments.run_sam3_study

Needs the images, the SAM 3 weights and a CUDA GPU. Results go to outputs/sam3. The settings, the
crop list, the models and the thresholds are locked with checksums before any test crop is
processed. An interrupted run continues when the command is repeated.
"""
import importlib.metadata as md
import json

import joblib
import pandas as pd
from PIL import Image
from tqdm import tqdm

from crackskel.common import DATASETS, INPUTS, ROOT, SAM3 as OUT, SEEDS, crop, hashfile, key, read, save, table
from crackskel.classifiers import fit, report
from crackskel.features import G, M, clean, damaged, describe, features
from crackskel.mask_cache import load_mask, store_mask
from crackskel.sampling import prepare, used_images


def freeze(name, record):
    p = OUT / name
    if not p.exists():
        save(p, record)
    elif json.loads(p.read_text()) != record:
        raise RuntimeError(f"{name} does not match this run. Move {OUT} aside to start a new run.")


def extract(d):
    """Features of the native mask, its closed version and the mask at twofold size, and the
    features after foreground deletion (training and test crops only)."""
    run, rows, stress = None, [], []
    for r in tqdm(d.itertuples(), total=len(d), desc="Masks and features"):
        im, rec = crop(r), {"id": r.id}
        for scale in (1, 2):
            size = (im.height * scale, im.width * scale)
            path = OUT / "cache" / f"{r.id}_{scale}.npz"
            m = load_mask(path, size)
            if m is None:
                if run is None:
                    from crackskel import sam3

                    run = sam3.load()
                m = clean(run(im if scale == 1 else im.resize(size[::-1], Image.Resampling.BICUBIC)))
                store_mask(path, m)
            if scale == 2:
                rec.update(zip(M[len(G) :], features(m)))
                continue
            rec.update(describe(m), fg=int(m.sum()))
            if r.role in ("train", "test"):
                for level, x in damaged(m, int(key(r.id)[:8], 16)):
                    stress.append(dict(id=r.id, level=level, removed=float((m & ~x).sum() / max(m.sum(), 1)), **describe(x)))
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(stress)


def checkpoint(d, name):
    """Feature tables of d, computed once and then read from disk."""
    f, a, c = OUT / f"{name}.csv", OUT / f"{name}_stress.csv", OUT / f"{name}_integrity.json"
    if not (c.exists() and f.exists() and a.exists() and json.loads(c.read_text()) == [hashfile(f), hashfile(a)]):
        feats, stress = extract(d)
        table(feats, f)
        table(stress, a)
        save(c, [hashfile(f), hashfile(a)])
    x, s = read(f), read(a)
    if x.id.tolist() != d.id.tolist() or x.isna().any().any() or s.isna().any().any():
        raise ValueError("Feature table incomplete")
    return d.merge(x, on="id", validate="one_to_one"), s


def main():
    import torch

    from crackskel.embeddings import embed
    from crackskel.sam3 import local_model

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with bfloat16 is required")
    torch.manual_seed(17)
    torch.set_num_threads(1)
    local_model()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    names = ["numpy", "pandas", "scipy", "scikit-image", "scikit-learn", "torch", "torchvision", "transformers"]
    files = [*sorted((ROOT / "crackskel").glob("*.py")), *sorted(INPUTS.glob("*.csv")), ROOT / "configs" / "sam3.json"]
    freeze("protocol.json", dict(seeds=list(SEEDS), versions={n: md.version(n) for n in names}, files={p.name: hashfile(p) for p in files}))
    if not (OUT / "manifest.csv").exists():
        prepare(OUT)
    freeze("sample_lock.json", {"sha256": hashfile(OUT / "manifest.csv")})
    d = read(OUT / "manifest.csv")
    print(d.groupby(["role", "region", "truth"]).size().to_string())
    for r in tqdm(d.drop_duplicates("path").itertuples(), desc="Image checksums"):
        if hashfile(DATASETS / r.path) != r.sha:
            raise ValueError("Image differs from the crop list: " + r.path)
    source, test = (d[k].reset_index(drop=True) for k in (d.role != "test", d.role == "test"))
    assert set(test.sha).isdisjoint(used_images(INPUTS))

    emb = embed(source, "source", OUT)
    x, s = checkpoint(source, "source")
    if not (OUT / "model_lock.json").exists():
        locked = fit(x, emb, s, OUT)
        joblib.dump(locked, OUT / "fit.joblib")
        save(OUT / "model_lock.json", dict(thresholds=locked[1], model=hashfile(OUT / "fit.joblib"), manifest=hashfile(OUT / "manifest.csv"), protocol=hashfile(OUT / "protocol.json"), features=hashfile(OUT / "source.csv"), stress=hashfile(OUT / "source_stress.csv")))
    lock = json.loads((OUT / "model_lock.json").read_text())
    for field, file in dict(model="fit.joblib", manifest="manifest.csv", protocol="protocol.json", features="source.csv", stress="source_stress.csv").items():
        if lock[field] != hashfile(OUT / file):
            raise ValueError(f"{file} changed after the models were locked")
    print("Models and thresholds locked. Test crops start now.", flush=True)

    u, z = checkpoint(test, "heldout")
    report(u, embed(test, "test", OUT), z, joblib.load(OUT / "fit.joblib"), OUT)
    print("Finished. Results are in", OUT)


if __name__ == "__main__":
    main()
