"""Training crops with a shared formatting perturbation per triplet."""

import re
import numpy as np
from rapidfuzz.distance import Levenshtein
from base45 import clean, SEED


def augment(t):
    a = t.split("\n", 1)
    if len(a) == 2 and a[1].strip() and (a[0].lstrip().startswith("#") or len(a[0].strip()) <= 120):
        t = a[1]
    t = re.sub(r"(?m)^ {0,3}(?:#{1,6}\s*|>\s*|[-*+]\s+)", "", t)
    return re.sub(r"(\*\*|__|~~|" + chr(96) + r"+)", "", t).strip()


def random_view(a, rng, changes=None):
    last = max(0, len(a) - 512)
    start = int(rng.integers(last + 1))
    end = min(start + 512, len(a))
    if changes is not None and not any(start <= i < end for i in changes):
        pos = changes[int(rng.integers(len(changes)))]
        start = int(rng.integers(max(0, pos - 511), min(last, pos) + 1))
    if changes is not None:
        assert any(start <= i < start + 512 for i in changes)
    return a[start : start + 512]


def crops(triplets, tok, epoch):
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    rng = np.random.default_rng(SEED + epoch)
    x = np.zeros((len(triplets) * 3, 512), np.int32)
    n = np.zeros(len(x), np.int32)
    for idx, triplet in enumerate(triplets):
        i = idx * 3
        a = [clean(t) for t in triplet]
        d = Levenshtein.normalized_distance(a[0], a[2])
        if rng.random() < 0.30:
            a = [augment(t) or t for t in a]
        h1, g1, r1 = map(encode, a)
        changes = []
        if d >= 0.01 and h1 != r1:
            for op in Levenshtein.editops(h1, r1):
                if op.tag == "delete":
                    if 0 < op.dest_pos < len(r1):
                        changes.append(op.dest_pos)
                else:
                    changes.append(op.dest_pos)
            # A deletion uses its new internal boundary.

        for j, row in enumerate((h1, g1, r1)):
            if j == 2 and not changes:
                continue
            cut = random_view(row, rng, changes if j == 2 else None)
            if j == 2:
                # Reject a crop whose only putative edit was a deletion at its left edge.
                if "".join(map(chr, cut)) in "".join(map(chr, h1)):
                    good = []
                    for pos in changes:
                        u = max(0, min(pos - 256, len(row) - 512))
                        alt = row[u : u + 512]
                        if "".join(map(chr, alt)) not in "".join(map(chr, h1)):
                            good = alt
                            break
                    if not good:
                        continue
                    cut = good
            assert cut
            x[i + j, : len(cut)] = cut
            n[i + j] = len(cut)

    return x, n
