"""Masks are stored one by one with a checksum, so that an interrupted run can continue."""
import hashlib
import zipfile

import numpy as np

from .features import clean


def digest(m):
    return hashlib.sha256(clean(m).tobytes()).hexdigest()


def load_mask(p, shape):
    """The stored mask, or None if it is missing, damaged or of another size."""
    try:
        with np.load(p, allow_pickle=False) as z:
            m = clean(z["mask"])
            if m.shape == shape and z["digest"].item() == digest(m):
                return m
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        pass
    return None


def store_mask(p, m):
    t = p.with_suffix(".part.npz")
    np.savez_compressed(t, mask=m, digest=digest(m))
    t.replace(p)
