"""Fit the review policy on source-separated calibration documents."""

from pathlib import Path
from collections import Counter
import argparse
import json
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from guard14 import review_features, require
from base45 import head, feats
import numpy as np
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def export(model):
    scale, reg = [step for _, step in model.steps]
    return dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=reg.coef_.tolist(),
        intercept=reg.intercept_.tolist(),
        classes=reg.classes_.tolist(),
    )


def crossfit(scores, labels, groups):
    prob = np.empty_like(scores, dtype=float)
    for train, test in GroupKFold(n_splits=5).split(scores, labels, groups):
        require(not set(groups[train]) & set(groups[test]), "Overlapping sources")
        classifier = head(scores[train], labels[train])
        prob[test] = classifier.predict_proba(feats(scores[test]))
    return np.log(np.clip(prob, 1e-15, 1))


def fit(q14, q4, raw, lengths, scripts, labels, groups, proxy):
    n = len(q14)
    require(q14.shape == q4.shape == (n, 3) and raw.shape == (n, 7, 3), "Score shape mismatch")
    require(all(np.isfinite(a).all() for a in (q14, q4, raw)), "Nonfinite classifier scores")
    scripts = np.asarray(scripts)
    for name, values in (
        ("labels", labels), ("lengths", lengths), ("scripts", scripts),
        ("groups", groups), ("proxy", proxy),
    ):
        require(np.shape(values) == (n,), f"Expected {name} with shape ({n},)")
    for name, values in (("groups", groups), ("proxy", proxy)):
        if values.dtype.kind in "US":
            require((np.char.str_len(np.char.strip(values)) > 0).all(), f"Empty {name}")
        else:
            require(values.dtype.kind in "iuf" and np.isfinite(values).all(), f"Invalid {name}")
    require(
        lengths.dtype.kind in "iuf" and np.isfinite(lengths).all() and (lengths >= 0).all(),
        "Invalid lengths",
    )
    require(
        len(np.unique(proxy)) == 6 and set(labels) == {0, 1, 2},
        "Expected six proxies and three classes",
    )
    t = log_softmax(log_softmax(q14.astype(float), axis=1), axis=1)
    a = log_softmax(q4.astype(float), axis=1)
    channels = np.concatenate((raw, t[:, None, :], a[:, None, :]), axis=1)
    reviewers = []
    for omitted in np.unique(proxy):
        i = np.flatnonzero(~np.isin(groups, groups[proxy == omitted]))
        v = crossfit(t[i], labels[i], groups[i])
        u = crossfit(a[i], labels[i], groups[i])
        design = review_features(channels[i], v, u, lengths[i])
        h, p = v.argmax(1), u.argmax(1)
        conflict = (h != p) & (h != 1) & (p != 1)
        w = np.where(conflict, 3.0, 1.0)
        keep = labels[i] != 1
        for key in np.unique(proxy[i][keep]):
            mask = (proxy[i] == key) & keep
            w[mask] /= w[mask].sum()
        w[keep] *= 2 * len(np.unique(groups[i][keep])) / w[keep].sum()
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, tol=1e-7, max_iter=1000))
        clf.fit(
            design[keep],
            (labels[i][keep] == 2).astype(int),
            logisticregression__sample_weight=w[keep],
        )
        reviewers.append(export(clf))
    support = sorted(k for k, count in Counter(scripts).items() if k and count >= max(2, 0.01 * n))
    return dict(
        primary=export(head(t, labels)),
        challenger=export(head(a, labels)),
        reviewers=reviewers,
        support=support,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", type=Path, help="Training-side NPZ with aligned model outputs and group metadata"
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with np.load(args.panel, allow_pickle=False) as a:
        params = fit(
            **{
                k: a[k]
                for k in ("q14", "q4", "raw", "lengths", "scripts", "labels", "groups", "proxy")
            }
        )
    with args.destination.open("x", encoding="utf8") as stream:
        json.dump(params, stream, indent=2)
