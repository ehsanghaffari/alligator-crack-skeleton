"""Refit the three classifiers on the features of the Crack500 U-Net run and recompute their results.

    python -m analysis.reproduce_crack500_results

Run experiments.run_crack500_study first. Writes outputs/results/crack500_*.csv (Table 7 and Tables S8 to S10).
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crackskel import transfer as T
from crackskel.common import OUTPUTS, RESULTS, read

D = OUTPUTS / "crack500"


def main():
    T.selftest()
    RESULTS.mkdir(parents=True, exist_ok=True)
    src, stored = read(D / "source_features.csv"), read(D / "test_predictions.csv")
    models, cut = T.fit(src)
    new = T.apply(models, stored)
    lock = json.loads((D / "threshold_lock.json").read_text())
    print("Largest difference in thresholds:", max(abs(cut[k] - lock[k]) for k in lock))
    print("Largest difference in scores:", max(np.abs(new[k] - stored[k]).max() for k in lock))
    table = T.intervals(new, cut)
    table.to_csv(RESULTS / "crack500_intervals.csv", index=False)
    T.mask_counts(pd.concat([src, new])).to_csv(RESULTS / "crack500_mask_counts.csv", index=False)
    rows = []
    for label, u in (("all crops", new), ("without empty masks", new[new.fg > 0]), ("masks of 30 pixels or more", new[new.fg >= 30])):
        auc = {k: np.mean([roc_auc_score(g.truth, g[k]) for _, g in u.groupby("region")]) for k in lock}
        rows.append(dict(crops_used=label, n=len(u), **auc))
    pd.DataFrame(rows).to_csv(RESULTS / "crack500_auc_without_small_masks.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(table[table.group == "Mean"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
