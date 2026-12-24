"""Local edit evidence and final document decisions."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "v40_long")]
from portable_local import features, pool
from one40 import GenerationReviewer


class Local:
    def __init__(self):
        with np.load(HERE / "local41.npz") as z:
            self.w, self.meta, self.sig, self.layers, self.cl = [
                z[k] for k in ("w", "meta", "sig", "layers", "cl")
            ]

    def score(self, tokens):
        return pool(self.w[features(tokens, self.meta)].sum(1))

    def decide(self, base, margins, stats):
        if base == 1:
            return base
        x = np.c_[stats, np.ones(2)]

        def logits(w):
            return (x[None] * w).sum(-1)

        want = base == 0
        if not np.isfinite(stats).all() or not ((logits(self.sig) > 0) == want).all():
            return base
        z = np.column_stack(
            [np.tile(margins, (len(self.cl), 1)), logits(self.layers), np.ones(len(self.cl))]
        )
        return 2 - base if (((z * self.cl).sum(1) > 0) == want).all() else base


class Decision:
    def __init__(self):
        self.head = GenerationReviewer()
        self.local = Local()

    def called(self, raw):
        requested = []
        self.head(raw, lambda: requested.append(True), "combine")
        return bool(requested)

    def one(self, raw, read):
        # Read local evidence solely on an existing V40 long-review route.
        a = []

        def callback():
            t = read()
            if t is None:
                return None
            long, local = t
            if np.shape(long) != (3,) or not np.isfinite(long).all():
                return None
            a.append((long, local))
            # This arm only uses document logits. No location statistic enters combine.
            return long, np.zeros(1)

        b = self.head(raw, callback, "combine")
        if not a or b == 1 or a[0][1] is None:
            return int(b)
        z, e = a[0]
        return self.local.decide(int(b), np.r_[raw[:, 2] - raw[:, 0], z[2] - z[0]], e)
