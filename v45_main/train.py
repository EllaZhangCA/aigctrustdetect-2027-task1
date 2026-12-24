"""Rebuild the 4B adapter and calibration head from the official training file."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
import math

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from records import require, get, verify
from base45 import SEED, QPATH, clean, tokenizer, head, stats
import numpy as np

TRAIN_HASH = "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")


def data(path):
    with path.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == TRAIN_HASH,
            "Unexpected training release",
        )
    parts = "".join((D / "partition.txt").read_text().split())
    splits = {"T": [], "D": [], "C": []}
    require(len(parts) == 19200 and set(parts) == set("TDC-"), "Invalid partition")
    with path.open("rb") as stream:
        lines = (s for s in stream if s.lstrip().startswith(b'{"group_id"'))
        for part, line in zip(parts, lines, strict=True):
            if part == "-":
                continue
            record = json.loads(line.rstrip().rstrip(b","))
            splits[part].append(tuple(record[field] for field in FIELDS))
    require([len(splits[k]) for k in "TDC"] == [12258, 600, 2353], "Invalid group counts")
    return splits


def evaluate(net, docs):
    from q45 import predict

    z = predict(net, docs)
    y = np.arange(len(docs)) % 3
    return z, stats(y, z.argmax(1))["F1"]


def train(path):
    from dataprep45 import crops

    spec = get(D / "t4_release.json")
    verify({k: v for k, v in spec["hashes"].items() if not k.endswith(".pt")})
    target = D / "best4.pt"
    require(__debug__ and not target.exists(), "Train in a fresh checkout without best4.pt")
    groups = data(path)
    from device41 import init, check
    from q45 import Classifier, input_batch, torch, nn, F, PAD

    init()
    tok = tokenizer(QPATH)

    def encode(split):
        return [
            np.asarray(tok.encode(clean(s), add_special_tokens=False).ids, np.int32)
            for row in groups[split]
            for s in row
        ]

    dev = encode("D")
    net = Classifier()
    opt = torch.optim.AdamW(net.params, lr=0.0002, weight_decay=0.01, fused=True)
    torch.manual_seed(SEED)
    count = len(groups["T"])
    steps = math.ceil(count / 8)
    total = 2 * steps
    warm = math.ceil(0.03 * total)
    marks = {math.ceil(q * steps / 4) for q in [1, 2, 3, 4]}
    best = -1.0
    for epoch in range(2):
        x, n = crops(groups["T"], tok, epoch)
        order = np.random.default_rng(SEED + 74 + epoch).permutation(count)
        for it, j in enumerate(range(0, count, 8), 1):
            step = epoch * steps + it
            ix = (order[j : j + 8, None] * 3 + np.arange(3)).ravel()
            ix = ix[n[ix] > 0]
            ix = ix[np.argsort(n[ix])]
            net.train()
            opt.param_groups[0]["lr"] = 2e-4 * min(
                step / warm, (total - step + 1) / (total - warm + 1)
            )
            opt.zero_grad(set_to_none=True)
            for start in range(0, len(ix), 6):
                part = ix[start : start + 6]
                logits = input_batch(net, [x[t, : n[t]] for t in part])
                loss = F.cross_entropy(
                    logits, torch.tensor(part % 3, device="cuda"), reduction="sum"
                ) / len(ix)
                loss.backward()
                check()
            nn.utils.clip_grad_norm_(net.params, 1.0, error_if_nonfinite=True)
            opt.step()
            if it in marks:
                opt.zero_grad(set_to_none=True)
                _, score = evaluate(net, dev)
                print(f"Step {step}   development macro-F1 {score:.6f}", flush=True)
                if score > best:
                    best = score
                    torch.save(
                        dict(
                            state=net.state(),
                            epoch=epoch,
                            step=step,
                            valid=float(score),
                            pad=PAD,
                            r=64,
                            alpha=16,
                            seed=SEED,
                        ),
                        target,
                    )
    del opt
    net.restore(torch.load(target, map_location="cpu", weights_only=True)["state"])
    scores, _ = evaluate(net, encode("C"))
    model = head(scores, np.arange(len(scores)) % 3)
    scaler, reg = model.steps[0][1], model.steps[-1][1]
    spec["calibration"] = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=reg.coef_.tolist(),
        intercept=reg.intercept_.tolist(),
        classes=reg.classes_.tolist(),
    )
    with target.open("rb") as stream:
        spec["hashes"]["v45_main/best4.pt"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (D / "retrained.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path)
    train(parser.parse_args().training_file)
