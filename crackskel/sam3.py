"""SAM 3 crack masks with the text prompt "crack". Needs a CUDA GPU with bfloat16 and the SAM 3 weights."""
import json
import os
from pathlib import Path

from .common import ROOT, hashfile


def local_model():
    """Folder with the SAM 3 files used in the paper, checked against their SHA-256 sums.

    The folder comes from the environment variable SAM3_DIR or from the Hugging Face cache.
    """
    c = json.loads((ROOT / "configs" / "sam3.json").read_text(encoding="utf-8"))
    if os.getenv("SAM3_DIR"):
        folder = Path(os.environ["SAM3_DIR"])
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        folder = Path(HF_HUB_CACHE) / "models--facebook--sam3" / "snapshots" / c["revision"]
    hint = f"Download {c['repository']} at revision {c['revision']}, or set SAM3_DIR to its folder."
    missing = [n for n in c["files"] if not (folder / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {folder}: {', '.join(missing)}. {hint}")
    changed = [n for n, digest in c["files"].items() if hashfile(folder / n) != digest]
    if changed:
        raise ValueError(f"Not the files used in the paper: {', '.join(changed)}. {hint}")
    return folder


def load():
    """Return a function that maps an RGB image to a boolean crack mask of the same size."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    folder = str(local_model())
    processor = Sam3Processor.from_pretrained(folder, local_files_only=True)
    model = Sam3Model.from_pretrained(folder, local_files_only=True).cuda().eval()

    @torch.inference_mode()
    def run(img):
        inp = processor(images=img, text="crack", return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(**{k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inp.items()})
        logits = res["semantic_seg"]
        if logits.ndim != 4 or tuple(logits.shape[:2]) != (1, 1):
            raise ValueError("Unexpected SAM 3 semantic output")
        a = torch.nn.functional.interpolate(logits.float(), size=(img.height, img.width), mode="bilinear", align_corners=False)
        if not torch.isfinite(a).all():
            raise ValueError("Invalid SAM 3 logits")
        return a[0, 0].cpu().numpy() > 0

    return run
