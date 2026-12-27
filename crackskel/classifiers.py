"""Classifiers, calibration, thresholds and evaluation tables of the SAM 3 study.

Roles of the crops: train fits the classifiers, cal fits the sigmoid, cut sets the thresholds,
test is used for evaluation only.

Method names: ratio = calibrated enclosure ratio, mask = mask geometry, graph = mask geometry +
skeleton (proposed), geometry = crop short side and aspect ratio only (a control, NOT mask geometry),
closed / augmented / multiscale / resnet / center / fusion = secondary classifiers.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .common import SEEDS, table
from .features import F, G, M

RATES = [0.02, 0.05, 0.10]
METHODS = [("geometry", ["short", "aspect"]), ("ratio", ["f1"]), ("mask", F[:4]), ("graph", F), ("closed", G), ("augmented", G), ("multiscale", M), ("resnet", None), ("center", None)]
PAIRS = [("graph", "f1"), ("graph", "mask"), ("augmented", "graph"), ("closed", "graph"), ("multiscale", "graph"), ("graph", "resnet"), ("fusion", "graph"), ("resnet", "center")]


def summarize(y, p, t, prob=True):
    """Counts, recall and false-positive rate at threshold t, AUC, and empirical ROC recalls."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    b = p >= t
    pos = y == 1
    neg = ~pos
    ans = dict(
        n=len(y),
        positive=int(sum(pos)),
        tp=int(sum(pos & b)),
        fp=int(sum(neg & b)),
        cutoff=t,
        recall=b[pos].mean() if pos.any() else np.nan,
        fpr=b[neg].mean() if neg.any() else np.nan,
        brier=np.mean((p - y) ** 2) if prob else np.nan,
    )
    if pos.any() and neg.any():
        ans.update(auc=roc_auc_score(y, p), ap=average_precision_score(y, p))
        x, z, _ = roc_curve(y, p, drop_intermediate=False)
        for a in RATES:
            ans["ceiling_" + str(a)] = z[x <= a].max()
            ans["interpolated_" + str(a)] = np.interp(a, x, z)
    return ans


def cutoff(y, p, a):
    """Smallest threshold that flags at most a share a of the linear crops. Ties are excluded."""
    neg = np.sort(p[np.asarray(y) == 0])[::-1]
    return float(np.nextafter(neg[int(len(neg) * a)], np.inf))


def forest(x, y):
    return [RandomForestClassifier(n_estimators=200, min_samples_leaf=3, max_depth=3, n_jobs=1, random_state=s).fit(x, y) for s in SEEDS]


def logistic(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(x, y)


def score(models, x):
    return np.stack([m.predict_proba(x)[:, 1] for m in models])


def transform(x, b):
    return expit(b[0] * x + b[1])


def calibrate(z, y):
    """Increasing sigmoid fitted on the calibration crops."""
    z = np.asarray(z, dtype=float)

    def loss(b):
        u = b[0] * z + b[1]
        return np.sum(np.logaddexp(0, u) - u * y) + 0.01 * b[0] ** 2

    def grad(b):
        e = transform(z, b) - y
        return np.array([np.dot(e, z) + 0.02 * b[0], e.sum()])

    res = minimize(loss, [1.0, 0.0], jac=grad, bounds=[(1e-5, None), (None, None)], method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(str(res.message))
    return res.x


def fit(d, images, stress, folder):
    """Fit all classifiers and thresholds on source crops only (roles train, cal and cut)."""
    tr, cal, cut = (d.role.eq(r) for r in ("train", "cal", "cut"))
    models, thresholds, rows = {}, {}, []
    aug = stress[stress.id.isin(d.id[tr])].merge(d[["id", "truth"]], on="id")
    for name, cols in tqdm(METHODS, desc="Model fitting"):
        x = images[name] if cols is None else d[cols].to_numpy()
        if name == "ratio":
            base, raw = None, d.f1.to_numpy()
        else:
            tx, ty = x[tr], d.truth[tr].to_numpy()
            if name == "augmented":
                tx, ty = np.vstack([tx, aug[G]]), np.r_[ty, aug.truth]
            base = [logistic(tx, ty)] if cols is None else forest(tx, ty)
            raw = score(base, x).mean(0)
        b = calibrate(raw[cal], d.truth[cal].to_numpy())
        models[name] = (cols, base, b)
        p = transform(raw[cut], b)
        thresholds[name] = dict(fpr={str(a): cutoff(d.truth[cut], p, a) for a in RATES})
    p = predict(models, d[cut], {k: x[cut] for k, x in images.items()})
    thresholds["fusion"] = dict(fpr={str(a): cutoff(d.truth[cut], p["fusion"], a) for a in RATES})
    for name in thresholds:
        for a, t in thresholds[name]["fpr"].items():
            r = dict(method=name, target=a, **summarize(d.truth[cut], p[name], t))
            n = r["n"] - r["positive"]
            budget = int(float(a) * n)
            # The bound assumes independent and exchangeable linear crops.
            rows.append(r | dict(negative=n, allowed_fp=budget, iid_upper95=float(beta.ppf(0.95, budget + 1, n - budget))))
    table(d[cut][["id", "region", "truth", "block"]].assign(**p), folder / "cut_predictions.csv")
    table(pd.DataFrame(rows), folder / "calibration.csv")
    return models, thresholds


def predict(models, d, images):
    """Calibrated scores. Fusion is the mean of the image and the skeleton classifier."""
    ps = {}
    for name, (cols, base, b) in models.items():
        raw = d.f1.to_numpy() if base is None else score(base, images[name] if cols is None else d[cols].to_numpy()).mean(0)
        ps[name] = transform(raw, b)
    if "resnet" in ps:
        ps["fusion"] = (ps["resnet"] + ps["graph"]) / 2
    return ps


def report(d, images, stress, locked, folder):
    """Write all test tables: predictions, metrics, foreground deletion and paired intervals."""
    models, thresholds = locked
    ps = predict(models, d, images)
    d = d.assign(**ps)
    metrics, damage = [], []
    for reg, g in d.groupby("region"):
        for name in ps:
            for a, t in thresholds[name]["fpr"].items():
                metrics.append(dict(region=reg, method=name, target=a, **summarize(g.truth, g[name], t)))
        # Fixed factors of Dai et al. (2026): ratio rounded to one decimal, strictly above the factor
        for factor in (2, 14):
            rounded = np.array([float(f"{v:.1f}") for v in g.f1])
            metrics.append(dict(region=reg, method=f"Dai_{factor}", **summarize(g.truth, rounded, np.nextafter(float(factor), np.inf), False)))
    levels = stress[stress.id.isin(d.id)].merge(d[["id", "truth", "region"]], on="id").groupby("level")
    for level, h in [(0, d)] + list(levels):
        preds = predict({k: models[k] for k in ("ratio", "mask", "graph", "closed", "augmented")}, h, None)
        for name, p in preds.items():
            for region in ["pooled"] + sorted(h.region.unique()):
                pick = np.ones(len(h), bool) if region == "pooled" else h.region.to_numpy() == region
                sub = h.loc[pick]
                damage.append(dict(region=region, level=level, removed=sub.removed.mean() if level else 0, method=name, **summarize(sub.truth, p[pick], thresholds[name]["fpr"]["0.05"])))
    table(pd.DataFrame(metrics), folder / "metrics.csv")
    table(pd.DataFrame(damage), folder / "fragmentation.csv")
    table(d, folder / "predictions.csv")
    table(paired(d, thresholds), folder / "paired.csv")


def paired(d, thresholds, draws=2000, seed=741):
    """Paired differences with 95% block bootstrap intervals. Test groups have equal weight."""
    rng = np.random.default_rng(seed)
    out = []
    for group, src in [("all", d), ("no_holes", d[d.f0 == 0])]:
        units = []
        for _, g in src.groupby("region"):
            if g.truth.nunique() < 2:
                continue
            j = pd.factorize(g.block)[0]
            n = j.max() + 1
            weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=draws)])[:, j]
            y = g.truth.to_numpy()
            scores = {}
            for name in sorted({s for pair in PAIRS for s in pair}):
                v = g[name].to_numpy()
                order = np.argsort(v)
                starts = np.r_[0, np.flatnonzero(np.diff(v[order])) + 1]
                pos = np.add.reduceat((weights * y)[:, order], starts, axis=1)
                neg = np.add.reduceat((weights * (1 - y))[:, order], starts, axis=1)
                total = pos.sum(1) * neg.sum(1)
                method = "ratio" if name == "f1" else name
                calls = g[method].to_numpy() >= thresholds[method]["fpr"]["0.05"]
                with np.errstate(invalid="ignore"):
                    auc = (pos * (neg.cumsum(1) - neg / 2)).sum(1) / total
                    ceiling = (pos[:, ::-1].cumsum(1) * (neg[:, ::-1].cumsum(1) <= 0.05 * neg.sum(1)[:, None])).max(1) / pos.sum(1)
                    ceiling[total == 0] = np.nan
                    recall = (weights @ (calls * y)) / (weights @ y)
                    fpr = (weights @ (calls * (1 - y))) / (weights @ (1 - y))
                expected = summarize(y, v, 0.5, False)
                assert np.allclose([auc[0], ceiling[0]], [expected["auc"], expected["ceiling_0.05"]])
                scores[name] = (auc, ceiling, recall, fpr)
            units.append(scores)
        if not units:
            continue
        for a, b in PAIRS:
            for k, metric in enumerate(["AUROC", "recall_at_most_5pct", "locked_recall", "locked_fpr"]):
                z = np.mean([u[a][k] - u[b][k] for u in units], axis=0)
                valid = z[1:][np.isfinite(z[1:])]
                bounds = np.percentile(valid, [2.5, 97.5]) if len(valid) >= 0.8 * draws else [np.nan] * 2
                out.append(dict(group=group, domains=len(units), metric=metric, a=a, b=b, delta=z[0], lower=bounds[0], upper=bounds[1], valid=len(valid)))
    return pd.DataFrame(out)
