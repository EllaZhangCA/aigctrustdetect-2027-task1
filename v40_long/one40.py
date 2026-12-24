"""Per-document decision logic only. No labels, IDs, language tag, development arrays or corpus.
Pass seven raw H/G/R triples in V39 order. read_full() returns a long-model
H/G/R vector and one edit logit for each token of this same document.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


class Reviewer:
    def __init__(self, root=ROOT):
        old = root.parent / "v39_big"
        with np.load(old / "stable_head.npz") as z:
            self.w, self.b, self.h, self.k = [z[t] for t in ["w", "b", "h", "k"]]
        with np.load(old / "cache/fusion_joint.npz") as z:
            self.jw, self.jb = z["w"], z["b"]
        with np.load(root / "cal40.npz") as z:
            self.head = z["joint"]
            self.doc = z["long"]
            self.veto = z["inspect"]

    def __call__(self, raw, read_full=None, mode="joint", full=False):
        if mode not in [
            "joint",
            "stable_joint",
            "solo_only",
            "veto",
            "solo_veto",
            "document",
            "combine",
        ]:
            raise ValueError("unknown arm")
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (7, 3) or not np.isfinite(raw).all():
            raise ValueError("Expected seven finite raw score triplets")
        q = (raw - raw.mean(1, keepdims=True)).reshape(-1)
        b = int((q[:15] @ self.w + self.b).argmax())
        if b == 1:
            return b
        votes = raw.argmax(1)
        sig = raw[:, 2] - raw[:, 0]
        s = sig @ self.h + self.k
        before = int(2 * (s[0] > 0))
        stable = before if np.all((s > 0) == (s[0] > 0)) else b
        j = int((q @ self.jw + self.jb).argmax())
        base = stable if mode == "stable_joint" else before
        solo = np.sum(votes != before) == 1 and np.any(votes == 2 - before)
        trigger = (
            np.ptp(votes) > 0 or before != j or before != b or before != stable or abs(s[0]) <= 2
        )
        if not (full or trigger) or read_full is None or (mode.startswith("solo") and not solo):
            return base
        result = read_full()
        if result is None:
            return base
        score, heat = [np.asarray(a, dtype=float) for a in result]
        if (
            score.shape != (3,)
            or heat.ndim != 1
            or not len(heat)
            or not np.isfinite(heat).all()
            or not np.isfinite(score).all()
        ):
            return base
        w = min(16, len(heat))
        peak = np.convolve(heat, np.ones(w) / w, mode="valid").max()
        top = np.sort(heat)[-int(np.ceil(len(heat) * 0.05)) :].mean()
        stats = np.array([heat.mean(), heat.std(), top, peak, peak - heat.mean()])
        long = score[2] - score[0]
        if mode.endswith("veto"):
            alt = 2 - before
            direction = 1 - before
            support = votes == alt
            if not (support.any() or score.argmax() == alt):
                return base
            r = direction * sig
            x = np.r_[
                abs(s[0]),
                direction,
                long * direction,
                support.sum(),
                support.astype(float),
                r.max(),
                r.mean(),
                r.std(),
                stats * direction,
                1.0,
            ]
            return alt if np.all(self.veto @ x > 0) else base
        if mode in ("document", "combine"):
            if mode == "combine" and solo and score.argmax() == 2 - before:
                return 2 - before
            support = self.doc @ np.r_[sig, long, 1.0] > 0
            if support.all():
                return 2
            if not support.any():
                return 0
            return base
        approved = self.head @ np.r_[sig, long, stats, 1.0] > 0
        if np.all(approved):
            return 2
        if not approved.any():
            return 0
        return base


class GenerationReviewer(Reviewer):
    """Review disputed generation votes using the long-context classifier."""

    def __call__(self, raw, read_full=None, mode="document", full=False):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (7, 3) or not np.isfinite(raw).all():
            raise ValueError("Expected seven valid triplets")
        q = (raw - raw.mean(1, keepdims=True)).ravel()
        b = int((q[:15] @ self.w + self.b).argmax())
        if b != 1:
            return super().__call__(raw, read_full, mode, full)
        if read_full is None:
            return b
        j = int((q @ self.jw + self.jb).argmax())
        if np.ptp(raw.argmax(1)) == 0 and j == 1:
            return b
        result = read_full()
        if result is None:
            return b
        score = np.asarray(result[0], float)
        if score.shape != (3,) or not np.isfinite(score).all():
            return b
        return 2 if score.argmax() == 2 else 1
