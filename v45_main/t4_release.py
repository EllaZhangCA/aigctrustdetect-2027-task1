"""Run the calibrated Qwen3-4B document classifier."""

from pathlib import Path
import argparse
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from records import get, load_rows, output_dir, require, verify, write_predictions
from base45 import QPATH, clean, tokenizer, feats
import numpy as np
from scipy.special import log_softmax, softmax


def classify(logits, params):
    """Apply the frozen StandardScaler and multinomial logistic head."""
    x = feats(log_softmax(logits, axis=1))
    x = (x - params["mean"]) / params["scale"]
    scores = x @ np.asarray(params["coef"]).T + params["intercept"]
    p = softmax(scores, axis=1)
    require(params["classes"] == [0, 1, 2], "Unexpected class order")
    require(
        p.shape == (len(x), 3) and np.isfinite(p).all() and np.allclose(p.sum(1), 1),
        "Invalid probabilities",
    )
    return p


def predict(source, out, manifest):
    spec = get(manifest)
    rows = load_rows(source)
    output_dir(out)
    verify(spec["hashes"])
    from device41 import init
    import q45

    init()
    net = q45.ready()
    tok = tokenizer(QPATH)
    batches = []
    for j in range(0, len(rows), 128):
        docs = [
            np.asarray(tok.encode(clean(r["text"]), add_special_tokens=False).ids, np.int32)
            for r in rows[j : j + 128]
        ]
        batches.append(q45.predict(net, docs))
    logits = np.vstack(batches)
    prob = classify(logits, spec["calibration"])
    np.save(out / "logits.npy", logits)
    np.save(out / "probabilities.npy", prob)
    write_predictions(out, rows, prob.argmax(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=D / "t4_release.json")
    args = parser.parse_args()
    predict(args.source, args.out, args.manifest)
