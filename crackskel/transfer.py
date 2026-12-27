"""Shared steps for repeating the three principal methods with masks of another segmentation model.

The crops, their roles, the features, the forests, the calibration, the threshold rule and the
bootstrap are those of the SAM 3 study.
"""
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from .classifiers import calibrate, cutoff, forest, score, transform
from .common import DATASETS, GROUPS, SAM3, crop, hashfile, read
from .features import F, clean, features
from .mask_cache import load_mask, store_mask

SETS = {"ratio": None, "mask": F[:4], "graph": F}
DRAWS, SEED = 2000, 741


def manifest():
    """The crop list of the SAM 3 run."""
    if not (SAM3 / "model_lock.json").is_file():
        raise FileNotFoundError(f"No SAM 3 run in {SAM3}. Run experiments.run_sam3_study first.")
    d = read(SAM3 / "manifest.csv")
    if json.loads((SAM3 / "model_lock.json").read_text())["manifest"] != hashfile(SAM3 / "manifest.csv"):
        raise ValueError("manifest.csv changed after the SAM 3 run")
    return d[d.role != "severity_fit"].reset_index(drop=True)


def check_images(d):
    for r in tqdm(d.drop_duplicates("path").itertuples(), desc="Image checksums"):
        if hashfile(DATASETS / r.path) != r.sha:
            raise ValueError("Image differs from the crop list: " + r.path)


def extract(d, build, folder, tag):
    """Masks and features. build() returns the segmentation function and is called only if needed."""
    folder.mkdir(parents=True, exist_ok=True)
    run, rows = None, []
    for r in tqdm(d.itertuples(), total=len(d), desc="Masks and features, " + tag):
        x0, y0, x1, y1 = json.loads(r.box)
        f = folder / f"{r.id}.npz"
        m = load_mask(f, (y1 - y0, x1 - x0))
        if m is None:
            run = run or build()
            m = clean(run(crop(r)))
            store_mask(f, m)
        rows.append(dict(id=r.id, fg=int(m.sum()), **dict(zip(F, features(m)))))
    return d.merge(pd.DataFrame(rows), on="id", validate="one_to_one")


def raw(base, cols, x):
    return x.f1.to_numpy() if base is None else score(base, x[cols].to_numpy()).mean(0)


def fit(s):
    """Models and 5% thresholds from the source crops."""
    models, thresholds = {}, {}
    tr, ca, cu = (s[s.role == k] for k in ("train", "cal", "cut"))
    for name, cols in SETS.items():
        base = None if cols is None else forest(tr[cols].to_numpy(), tr.truth.to_numpy())
        b = calibrate(raw(base, cols, ca), ca.truth.to_numpy())
        models[name] = (cols, base, b)
        thresholds[name] = cutoff(cu.truth, transform(raw(base, cols, cu), b), 0.05)
    return models, thresholds


def apply(models, x):
    return x.assign(**{name: transform(raw(base, cols, x), b) for name, (cols, base, b) in models.items()})


def selftest():
    """Refit on the stored SAM 3 features and compare with the stored scores, thresholds and intervals."""
    s = read(SAM3 / "source.csv").merge(manifest(), on="id")
    models, t = fit(s)
    lock = json.loads((SAM3 / "model_lock.json").read_text())["thresholds"]
    te = read(SAM3 / "predictions.csv")
    new = apply(models, te[["id"] + F])
    gap = max([abs(t[k] - lock[k]["fpr"]["0.05"]) for k in SETS] + [np.abs(new[k] - te[k]).max() for k in SETS])
    stored, T = read(SAM3 / "paired.csv"), intervals(te, t)
    r = T[(T.subset == "all") & (T.group == "Mean") & (T.method == "graph-mask") & (T.metric == "auc")].iloc[0]
    q = stored[(stored.group == "all") & (stored.metric == "AUROC") & (stored.a == "graph") & (stored.b == "mask")].iloc[0]
    gap = max(gap, *np.abs([r.estimate - q.delta, r.low - q.lower, r.high - q.upper]))
    if gap > 1e-5:
        raise RuntimeError(f"The stored SAM 3 results are not reproduced (difference {gap:.2g}). Check the package versions in requirements.txt.")
    print(f"Self-test passed. The stored SAM 3 results are reproduced within {gap:.1g}.")


# ---------------------------------------------------------------- block bootstrap
def wauc(y, s, w):
    """Weighted AUC for each row of w. Ties receive half credit."""
    o = np.argsort(s, kind="stable")
    st = np.r_[0, np.flatnonzero(np.diff(s[o])) + 1]
    p = np.add.reduceat((w * y)[:, o], st, axis=1)
    n = np.add.reduceat((w * (1 - y))[:, o], st, axis=1)
    return (p * (n.cumsum(1) - n / 2)).sum(1) / (p.sum(1) * n.sum(1))


def ceiling(y, s, w, a=0.05):
    """Maximum empirical recall at a false-positive rate of at most a."""
    o = np.argsort(-s, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(s[o])), len(s) - 1]
    tp, fp = (np.cumsum((w * v)[:, o], 1)[:, last] for v in (y, 1 - y))
    n = (w @ (1 - y))[:, None]
    v = np.where(fp <= a * n + 1e-9, tp / (w @ y)[:, None], 0).max(1)
    v[n[:, 0] == 0] = np.nan
    return v


def intervals(x, t):
    """Estimates and 95% intervals by group, for all crops and for crops without enclosed regions."""
    rng, rows = np.random.default_rng(SEED), []
    names = list(SETS)
    for subset, sub in (("all", x), ("no_enclosure", x[x.f0 == 0])):
        out, used = {}, []
        for g in GROUPS:
            u = sub[sub.region == g]
            if u.truth.nunique() < 2:
                continue
            used.append(g)
            j = pd.factorize(u.block)[0]
            n = j.max() + 1
            w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=DRAWS)])[:, j].astype(float)
            y = u.truth.to_numpy(float)
            for m in names:
                s = u[m].to_numpy()
                b = (s >= t[m]).astype(float)
                with np.errstate(all="ignore"):
                    out[g, m] = dict(auc=wauc(y, s, w), recall=(w @ (b * y)) / (w @ y), fpr=(w @ (b * (1 - y))) / (w @ (1 - y)), recall_at_fpr_5=ceiling(y, s, w))
        if not used:
            continue
        for m in names:
            out["Mean", m] = {k: np.mean([out[g, m][k] for g in used], 0) for k in out[used[0], m]}
        for g in used + ["Mean"]:
            series = [(m, out[g, m]) for m in names]
            series += [(f"{a}-{b}", {k: out[g, a][k] - out[g, b][k] for k in out[g, a]}) for a, b in (("graph", "mask"), ("graph", "ratio"))]
            for m, vals in series:
                for k, v in vals.items():
                    ok = v[1:][np.isfinite(v[1:])]
                    lo, hi = np.percentile(ok, [2.5, 97.5]) if len(ok) >= 0.8 * DRAWS else (np.nan, np.nan)
                    rows.append((subset, g, len(used) if g == "Mean" else 1, m, k, v[0], lo, hi, len(ok)))
    return pd.DataFrame(rows, columns=["subset", "group", "groups_averaged", "method", "metric", "estimate", "low", "high", "valid_draws"])


def mask_counts(q):
    """Empty masks, masks under 30 pixels and masks without enclosed regions, by role, group and class."""
    q = q.assign(empty=q.fg == 0, tiny=q.fg < 30, no_enclosure=q.f0 == 0)
    return q.groupby(["role", "region", "truth"]).agg(n=("id", "size"), empty=("empty", "sum"), under_30_pixels=("tiny", "sum"), no_enclosure=("no_enclosure", "sum")).reset_index()
