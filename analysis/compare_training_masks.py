"""Apply the mask limits to the same 458 training crops for each mask source (Table S11).

    python -m analysis.compare_training_masks

The limits were written for OpenCrack before its masks were seen, and after the SAM 3 and Crack500
U-Net runs. Only OpenCrack was accepted or rejected by them. Reads outputs/ and
skips a mask source that was not run. Writes outputs/results/training_mask_limits.csv.
"""
import json

import pandas as pd

from crackskel.common import OUTPUTS, RESULTS, ROOT, SAM3, read

LIMITS = json.loads((ROOT / "configs" / "opencrack.json").read_text(encoding="utf-8"))["limits"]
SOURCES = {"SAM 3": "sam3/source.csv", "Crack500 U-Net": "crack500/source_features.csv", "OpenCrack nnU-Net": "opencrack/training_masks.csv"}


def main():
    man = read(SAM3 / "manifest.csv")
    tr = man[man.role == "train"][["id", "region", "truth"]]
    rows = []
    for name, file in SOURCES.items():
        if not (OUTPUTS / file).is_file():
            print("Skipped, no output:", name)
            continue
        x = tr.merge(read(OUTPUTS / file)[["id", "fg", "f3"]], on="id", validate="one_to_one")
        assert len(x) == 458
        x["empty"], x["small"], x["large"] = x.fg == 0, x.fg < LIMITS["small_mask_pixels"], x.f3 > LIMITS["large_mask_share"]
        for g, u in [(("All", ""), x)] + list(x.groupby(["region", "truth"])):
            rows.append((name, g[0], {0: "linear", 1: "alligator"}.get(g[1], "all"), len(u), u["empty"].sum(), u["small"].sum(), u["large"].sum()))
    t = pd.DataFrame(rows, columns=["source", "region", "class", "crops", "empty", "under_30_pixels", "over_half"])
    t["under_30_percent"], t["over_half_percent"] = 100 * t.under_30_pixels / t.crops, 100 * t.over_half / t.crops
    RESULTS.mkdir(parents=True, exist_ok=True)
    t.to_csv(RESULTS / "training_mask_limits.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
