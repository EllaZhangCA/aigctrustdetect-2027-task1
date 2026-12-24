"""Guard14 inference for AIGCTrustDetect Task 1."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from records import get, load_rows, output_dir, require, verify, write_predictions
from base45 import QPATH, clean, feats, tokenizer
import numpy as np
from scipy.special import expit, log_softmax

MANIFEST = D / "guard14.json"
STAGES = ("small", "8", "14", "q4", "q14")


def family(text):
    """Use the most common first word of the Unicode names of alphabetic characters."""
    names = Counter(unicodedata.name(c, "UNKNOWN").split(" ")[0] for c in text if c.isalpha())
    return names.most_common(1)[0][0] if names else ""


def linear(x, head):
    scaled = (x - head["mean"]) / head["scale"]
    return scaled @ np.asarray(head["coef"]).T + head["intercept"]


def review_features(channels, primary, challenger, lengths):
    """Nine refinement margins and nine generation contrasts, plus five summaries."""
    margin = channels[:, :, 2] - channels[:, :, 0]
    generation = channels[:, :, 1] - (channels[:, :, 0] + channels[:, :, 2]) / 2
    return np.column_stack(
        (
            margin,
            margin.std(1),
            np.log1p(lengths),
            primary[:, 2] - primary[:, 0],
            challenger[:, 2] - challenger[:, 0],
            generation,
            generation.std(1),
        )
    )


def resolve(base, proposal, covered, prob):
    """At least five of the six omission fits must support the requested change."""
    require(prob.shape == (6, len(base)), "Expected six reviewers")
    conflict = (base != proposal) & (base != 1) & (proposal != 1)
    votes = np.where(proposal == 2, prob > 2 / 3, prob < 0.5)
    permit = covered & conflict & np.isfinite(prob).all(0) & (votes.sum(0) >= 5)
    return np.where(permit, proposal, base)


def decide(texts, q14, q4, raw, spec):
    n = len(texts)
    require(
        q14.shape == q4.shape == (n, 3) and raw.shape == (n, 7, 3), "Inconsistent channel shapes"
    )
    require(all(np.isfinite(x).all() for x in (q14, q4, raw)), "Nonfinite classifier scores")
    # Preserve the two normalizations used when exporting and reading the primary scores.
    t = log_softmax(log_softmax(q14.astype(float), axis=1), axis=1)
    a = log_softmax(q4.astype(float), axis=1)
    primary = linear(feats(t), spec["primary"])
    challenger = linear(feats(a), spec["challenger"])
    support = np.isin([family(text) for text in texts], spec["support"])
    channels = np.concatenate((raw, t[:, None, :], a[:, None, :]), axis=1)
    features = review_features(channels, primary, challenger, [len(s) for s in texts])
    prob = np.stack([expit(linear(features, h)[:, 0]) for h in spec["reviewers"]])
    return resolve(primary.argmax(1), challenger.argmax(1), support, prob)


def continued_model():
    import torch
    from network41 import Big

    net = Big(14)
    state = torch.load(D / "adapter14_12258.pt", map_location="cpu", weights_only=True)
    require(state["groups"] == 12258, "Unexpected checkpoint")
    weights = state["weights"]
    require(
        set(weights) == {k for k, v in net.named_parameters() if v.requires_grad},
        "Parameter mismatch",
    )
    missing, extra = net.load_state_dict(weights, strict=False)
    require(not extra and all(k.endswith("norm.weight") for k in missing), "Layer mismatch")
    net.config.pad_token_id = 0
    return net.eval()


def forward(stage, texts):
    from device41 import init

    init()
    if stage in ("q4", "q14"):
        import q45

        net = q45.ready() if stage == "q4" else continued_model()
        tok = tokenizer(QPATH)
        batches = []
        for start in range(0, len(texts), 128):
            docs = [
                np.asarray(tok.encode(clean(t), add_special_tokens=False).ids, np.int32)
                for t in texts[start : start + 128]
            ]
            batches.append(q45.predict(net, docs))
        return np.vstack(batches)
    from channels import Small, Reader

    net = Small() if stage == "small" else Reader(stage)
    return np.stack([net(s) for s in texts])


def predict(source, out):
    rows = load_rows(source)
    spec = get(MANIFEST)
    output_dir(out)
    verify(spec["hashes"])
    # A separate process per stage releases GPU memory before the next model loads.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        arrays = {}
        for stage in STAGES:
            dest = Path(tmp) / (stage + ".npy")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    str(source),
                    str(dest),
                    "--stage",
                    stage,
                ],
                check=True,
            )
            arrays[stage] = np.load(dest, allow_pickle=False)
        require(load_rows(source) == rows, "Input changed during inference")
        raw = np.concatenate(
            [arrays["small"], arrays["8"][:, None, :], arrays["14"][:, None, :]], axis=1
        )
        pred = decide([row["text"] for row in rows], arrays["q14"], arrays["q4"], raw, spec)
        write_predictions(out, rows, pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        result = forward(args.stage, [r["text"] for r in load_rows(args.source)])
        with args.out.open("xb") as stream:
            np.save(stream, result)
    else:
        predict(args.source, args.out)
