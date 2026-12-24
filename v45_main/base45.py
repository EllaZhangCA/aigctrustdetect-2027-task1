"""Shared paths and transformations for the 4B model."""

from pathlib import Path
import sys
import numpy as np

D = Path(__file__).resolve().parent
R = D.parent
QPATH = R / "v37_train/models/qwen"
SEED = 451222
sys.path.insert(0, str(R / "v41_six"))


def clean(t):
    return t.replace("\r\n", "\n").replace("\r", "\n")


def tokenizer(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    return tok


def stats(y, p):
    m = np.zeros((3, 3), int)
    np.add.at(m, (y, p), 1)
    rec = m.diagonal() / m.sum(1).clip(1)
    return dict(
        n=len(p),
        F1=float((2 * m.diagonal() / (m.sum(1) + m.sum(0)).clip(1)).mean()),
        H_to_R=int(m[0, 2]),
        R_to_H=int(m[2, 0]),
        H_rec=rec[0],
        G_rec=rec[1],
        R_rec=rec[2],
        cm=" ".join(map(str, m.ravel())),
    )


def feats(a):
    from scipy.special import log_softmax

    return np.maximum(log_softmax(a.astype(float), axis=-1), np.log(1e-6)).reshape(len(a), -1)


def head(a, y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(
        feats(a), y
    )
