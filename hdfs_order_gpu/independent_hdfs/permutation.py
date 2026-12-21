"""Split-specific frozen shuffles of valid tokens, independent of labels."""
import numpy as np


def shuffle_valid(x, lengths, seed, split_index):
    if x.ndim != 2 or lengths.shape != (x.shape[0],):
        raise ValueError("Inconsistent token and length arrays")
    valid = np.arange(x.shape[1])[None, :] < lengths[:, None]
    if np.any(lengths < 1) or np.any(lengths > x.shape[1]) or np.any(x[~valid] != 0) or np.any(x[valid] == 0):
        raise ValueError("Expected nonempty right-padded inputs")
    # Independent PCG64 streams for each split. Draw keys in bounded chunks;
    # stable sort orders valid tokens while keeping padding positions fixed.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(split_index)]))
    result = np.empty_like(x)
    for start in range(0, len(x), 8192):
        stop = min(start + 8192, len(x))
        mask = valid[start:stop]
        keys = rng.random(mask.shape)
        keys[~mask] = np.inf
        idx = np.argsort(keys, axis=1, kind="stable")
        result[start:stop] = np.take_along_axis(x[start:stop], idx, axis=1)
    return result
