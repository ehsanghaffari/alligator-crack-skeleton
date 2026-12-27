"""Folders and small file helpers shared by all scripts.

Two environment variables change the default folders:
  CRACK_DATASETS   folder with the image datasets   (default: datasets/)
  CRACK_OUTPUTS    folder for new results           (default: outputs/)
"""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("CRACK_DATASETS", ROOT / "datasets"))
OUTPUTS = Path(os.environ.get("CRACK_OUTPUTS", ROOT / "outputs"))
INPUTS = ROOT / "inputs"  # training candidates, and images that must not be used as test images
SAM3 = OUTPUTS / "sam3"  # output of experiments/run_sam3_study.py, read by the later scripts
RESULTS = OUTPUTS / "results"

GROUPS = ["Attain_V2", "Czech", "India", "Norway", "United_States"]
SEEDS = (17, 37, 71)


def hashfile(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save(p, obj):
    """Write JSON through a temporary file, so that an interrupted run leaves no partial file."""
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf-8")
    t.replace(p)


def table(d, p):
    t = p.with_suffix(".part")
    d.to_csv(t, index=False)
    t.replace(p)


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def crop(r):
    """Image crop of one manifest row (columns path and box)."""
    with Image.open(DATASETS / r.path) as im:
        return im.crop(tuple(json.loads(r.box))).convert("RGB")
