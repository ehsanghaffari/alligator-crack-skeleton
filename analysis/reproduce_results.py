"""Recompute every number reported in the manuscript from the output of the SAM 3 study.

    python -m analysis.reproduce_results

Run experiments.run_sam3_study first. Input: outputs/sam3. Output: outputs/results.
Takes a few minutes.

Method names in the tables:  ratio = calibrated enclosure ratio, mask = mask geometry (f0-f3),
graph = mask geometry + skeleton (f0-f8). The column "geometry" is NOT mask geometry. It is the
control that uses only the crop's short side and aspect ratio.
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crackskel.common import GROUPS, RESULTS, SAM3, SEEDS
from crackskel.transfer import ceiling, wauc

warnings.filterwarnings("ignore")
D, R = SAM3, RESULTS
R.mkdir(parents=True, exist_ok=True)
MAIN = ["ratio", "mask", "graph"]
F = [f"f{i}" for i in range(9)]
SEED, DRAWS = 741, 2000
FAMILY = {"junctions": ["f4", "f8"], "endpoints": ["f5"], "components": ["f6", "f7"]}


def read(name):
    return pd.read_csv(D / name, float_precision="round_trip")


# ---------------------------------------------------------------- metrics
def bootstrap(df, rng, methods, cut, ceilings=(0.05, 0.10, 0.20, 0.30)):
    """Row 0 is the estimate, rows 1..DRAWS are block bootstrap draws within each group."""
    out = {}
    for g in GROUPS:
        x = df[df.region == g]
        if x.truth.nunique() < 2:
            continue
        j = pd.factorize(x.block)[0]
        n = j.max() + 1
        w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=DRAWS)])[:, j].astype(float)
        y = x.truth.to_numpy(float)
        for m in methods:
            s = x[m].to_numpy()
            c = (s >= cut[m]).astype(float)
            r = {"auc": wauc(y, s, w), "recall": (w @ (c * y)) / (w @ y), "fpr": (w @ (c * (1 - y))) / (w @ (1 - y))}
            r |= {f"recall_at_fpr_{a:g}": ceiling(y, s, w, a) for a in ceilings}
            out[g, m] = r
    used = [g for g in GROUPS if (g, methods[0]) in out]
    for m in methods:
        out["Mean", m] = {k: np.mean([out[g, m][k] for g in used], 0) for k in out[used[0], m]}
    return out


def interval(v):
    b = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) >= 0.8 * DRAWS else (np.nan, np.nan)
    return v[0], lo, hi, len(b)


def tidy(out, methods, pairs, label):
    rows = []
    for g in dict.fromkeys(k[0] for k in out):
        for m in methods:
            rows += [(label, g, m, q, *interval(v)) for q, v in out[g, m].items()]
        for a, b in pairs:
            rows += [(label, g, f"{a}-{b}", q, *interval(out[g, a][q] - out[g, b][q])) for q in out[g, a]]
    return pd.DataFrame(rows, columns=["subset", "group", "method", "metric", "estimate", "low", "high", "valid_draws"])


# ---------------------------------------------------------------- refitting
def fit(src, test, cols, seeds=SEEDS):
    """Forests on 'train', sigmoid on 'cal', 5% threshold on 'cut' linear crops."""
    tr, ca, cu = (src[src.role == r] for r in ("train", "cal", "cut"))
    ms = [RandomForestClassifier(200, max_depth=3, min_samples_leaf=3, random_state=s, n_jobs=1).fit(tr[cols].to_numpy(), tr.truth) for s in seeds]
    raw = lambda x: np.mean([m.predict_proba(x[cols].to_numpy())[:, 1] for m in ms], 0)
    z, y = raw(ca), ca.truth.to_numpy()

    def loss(b):
        u = b[0] * z + b[1]
        return np.sum(np.logaddexp(0, u) - u * y) + 0.01 * b[0] ** 2

    def grad(b):
        e = expit(b[0] * z + b[1]) - y
        return np.array([e @ z + 0.02 * b[0], e.sum()])

    b = minimize(loss, [1.0, 0.0], jac=grad, bounds=[(1e-5, None), (None, None)], method="L-BFGS-B").x
    neg = np.sort(expit(b[0] * raw(cu[cu.truth == 0]) + b[1]))[::-1]
    return expit(b[0] * raw(test) + b[1]), np.nextafter(neg[int(len(neg) * 0.05)], np.inf)


def macro(test, p, t=None):
    v = []
    for g in GROUPS:
        k = (test.region == g).to_numpy()
        y, s = test.truth.to_numpy()[k], p[k]
        if len(set(y)) < 2:
            continue
        v.append([roc_auc_score(y, s)] + ([] if t is None else [(s[y == 1] >= t).mean(), (s[y == 0] >= t).mean()]))
    return np.mean(v, 0)


def main():
    test, man = read("predictions.csv"), read("manifest.csv")
    lock = json.loads((D / "model_lock.json").read_text())["thresholds"]
    cut = {m: lock[m]["fpr"]["0.05"] for m in lock}
    src = read("source.csv").merge(man[man.role != "test"], on="id")
    S = {}

    # samples
    m = man[man.role != "severity_fit"]
    t = m.groupby(["role", "region"]).agg(linear=("truth", lambda v: int((v == 0).sum())), alligator=("truth", "sum"), images=("sha", "nunique"), blocks=("block", "nunique"), median_short_side=("short", "median"))
    t.to_csv(R / "samples.csv")
    S["role_totals"] = m.groupby("role").agg(n=("id", "size"), alligator=("truth", "sum"), images=("sha", "nunique")).to_dict("index")
    test["size_bin"] = pd.cut(test.short, [95, 128, 192, 10**5], labels=["96-128", "129-192", ">192"]).astype(str)
    test.groupby(["size_bin", "region", "truth"]).size().unstack(fill_value=0).to_csv(R / "size_bin_counts.csv")
    test.assign(none=test.f0 == 0).groupby(["region", "truth"]).none.agg(["sum", "size"]).to_csv(R / "no_enclosure_counts.csv")
    test.groupby(["region", "truth"]).mixed.sum().to_csv(R / "mixed_counts.csv")

    # main intervals; the generator is shared by the two subsets, as in the original run
    pairs = [("graph", "mask"), ("graph", "ratio")]
    rng = np.random.default_rng(SEED)
    none = test[test.f0 == 0]
    a = tidy(bootstrap(test, rng, MAIN, cut), MAIN, pairs, "all")
    b = tidy(bootstrap(none, rng, MAIN, cut), MAIN, pairs, "no_enclosure")
    frames = [a, b]
    for name, sub in [("one_class_images", test[test.mixed == 0])] + [("size_" + k, test[test.size_bin == k]) for k in ("96-128", "129-192", ">192")]:
        frames.append(tidy(bootstrap(sub, np.random.default_rng(SEED), MAIN, cut), MAIN, pairs, name))
    T = pd.concat(frames)
    T.to_csv(R / "intervals.csv", index=False)

    # agreement with the intervals stored by the original run
    stored = read("paired.csv")
    worst = 0
    for sub, lab in (("all", "all"), ("no_holes", "no_enclosure")):
        for m2, k in (("mask", "mask"), ("f1", "ratio")):
            for q, mine in (("AUROC", "auc"), ("recall_at_most_5pct", "recall_at_fpr_0.05"), ("locked_recall", "recall"), ("locked_fpr", "fpr")):
                s = stored[(stored.group == sub) & (stored.a == "graph") & (stored.b == m2) & (stored.metric == q)].iloc[0]
                r = T[(T.subset == lab) & (T.group == "Mean") & (T.method == "graph-" + k) & (T.metric == mine)].iloc[0]
                worst = max(worst, *np.abs(np.array([s.delta - r.estimate, s.lower - r.low, s.upper - r.high])))
    S["largest_difference_from_stored_intervals"] = float(worst)

    # secondary classifiers and fixed-factor rules at the stored thresholds
    met = read("metrics.csv")
    q = met[met.region.isin(GROUPS)]
    q.groupby(["method", "target"], dropna=False)[["auc", "recall", "fpr"]].mean().to_csv(R / "all_methods_mean.csv")
    q.to_csv(R / "all_methods_by_group.csv", index=False)
    stored.to_csv(R / "secondary_paired.csv", index=False)

    # pooled decisions
    S["no_enclosure_flagged"] = {m: none[none[m] >= cut[m]].truth.value_counts().to_dict() for m in MAIN}
    S["missed_by_graph_and_mask"] = int(((test.truth == 1) & (test.graph < cut["graph"]) & (test["mask"] < cut["mask"])).sum())
    S["source_threshold"] = {m: cut[m] for m in MAIN}
    S["local_threshold_for_5pct"] = {}
    for g in GROUPS:
        neg = np.sort(test.graph[(test.region == g) & (test.truth == 0)])[::-1]
        S["local_threshold_for_5pct"][g] = float(np.nextafter(neg[int(len(neg) * 0.05)], np.inf))
    n0 = int(((src.role == "cut") & (src.truth == 0)).sum())
    S["source_linear"], S["allowed_false_positives"] = n0, int(n0 * 0.05)
    S["source_fpr_upper95_if_independent"] = float(beta.ppf(0.95, int(n0 * 0.05) + 1, n0 - int(n0 * 0.05)))
    test.groupby("truth")[F].median().to_csv(R / "feature_medians.csv")
    none.groupby("truth")[F].median().to_csv(R / "feature_medians_no_enclosure.csv")

    # feature families
    rows = []
    sets = {"Mask geometry": F[:4]} | {f"Geometry + {k}": F[:4] + v for k, v in FAMILY.items()} | {"All features": F}
    sets |= {f"All except {k}": [f for f in F if f not in v] for k, v in FAMILY.items()}
    sets |= {"Skeleton only": F[4:], "Geometry + scaled skeleton": F[:4] + ["f7", "f8"], "Crop size and shape": ["short", "aspect"], "Geometry + crop size": F[:4] + ["short", "aspect"], "All features + crop size": F + ["short", "aspect"]}
    for name, cols in sets.items():
        p, c = fit(src, test, cols)
        rows.append((name, " ".join(cols), *macro(test, p, c)))
        for ref, m2 in (("Mask geometry", "mask"), ("All features", "graph")):
            if name == ref:
                S["refit_max_difference_" + m2] = float(np.abs(p - test[m2]).max())
    pd.DataFrame(rows, columns=["features", "columns", "auc", "recall", "fpr"]).to_csv(R / "ablation.csv", index=False)

    # other seeds, logistic regression
    seeds = [[macro(test, *fit(src, test, c, (100 + 3 * s, 101 + 3 * s, 102 + 3 * s)))[0] for c in (F[:4], F)] for s in range(5)]
    pd.DataFrame(seeds, columns=["mask", "graph"]).to_csv(R / "other_seeds.csv", index=False)
    tr = src[src.role == "train"]
    for m2, c in (("mask", F[:4]), ("graph", F)):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(np.log1p(tr[c].to_numpy()), tr.truth)
        S["logistic_auc_" + m2] = float(macro(test, lr.predict_proba(np.log1p(test[c].to_numpy()))[:, 1])[0])

    # foreground deletion
    fr = read("fragmentation.csv")
    fr[fr.region.isin(GROUPS)].groupby(["method", "level"])[["auc", "recall", "fpr"]].mean().to_csv(R / "deletion.csv")
    st = read("heldout_stress.csv").merge(test[["id", "truth", "f0"]].rename(columns={"f0": "native"}), on="id")
    S["mean_foreground_removed"] = st.groupby("level").removed.mean().to_dict()
    S["share_gaining_enclosure"] = {f"{k[0]}_{k[1]}": float(v) for k, v in st[st.native == 0].assign(g=lambda x: x.f0 > 0).groupby(["truth", "level"]).g.mean().items()}

    # joint resampling of training and test blocks, single forests, 500 draws (a few minutes)
    rng = np.random.default_rng(11)
    tb = tr.block.unique()
    ti = {k: np.flatnonzero(tr.block.to_numpy() == k) for k in tb}
    units = [[np.asarray(i) for i in g.groupby("block").groups.values()] for _, g in test.groupby("region")]
    y, both = test.truth.to_numpy(), []
    for k in range(500):
        tt = tr.iloc[np.concatenate([ti[z] for z in rng.choice(tb, len(tb))])]
        p = [RandomForestClassifier(200, max_depth=3, min_samples_leaf=3, random_state=k, n_jobs=1).fit(tt[c].to_numpy(), tt.truth).predict_proba(test[c].to_numpy())[:, 1] for c in (F[:4], F)]
        v = []
        for u in units:
            z = np.concatenate([u[i] for i in rng.integers(len(u), size=len(u))])
            v.append(roc_auc_score(y[z], p[1][z]) - roc_auc_score(y[z], p[0][z]))
        both.append(np.mean(v))
    S["refit_and_resample_auc_difference"] = [float(np.mean(both)), *map(float, np.percentile(both, [2.5, 97.5]))]
    (R / "summary.json").write_text(json.dumps(S, indent=2, default=float))
    print(json.dumps(S, indent=2, default=float))


if __name__ == "__main__":
    main()
