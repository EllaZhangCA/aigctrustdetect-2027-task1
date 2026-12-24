"""Repeat the 14B continuation from the long-context document checkpoint."""

from pathlib import Path
import argparse
import math
import sys

D = Path(__file__).resolve().parent
ROOT = D.parent
sys.path.insert(0, str(D))
from records import get, require, verify, output_dir
from base45 import clean, tokenizer, QPATH, stats
from train import data
import numpy as np

SEED = 451223
WIDTHS = (160, 192, 256, 320, 384, 512)
MARKS = (3000, 6000, 9000, 12000, 12258)


def prepare(splits, tok):
    from dataprep45 import crops, augment

    triplets = splits["T"]
    x, n = crops(triplets, tok, 0)
    old = np.array(list("".join((D / "continuation.txt").read_text().split())))
    require(len(old) == len(triplets) + len(splits["D"]), "Incorrect continuation mask")
    seen = old[: len(triplets)] == "1"
    valid = old[len(triplets) :] == "0"
    require(valid.sum() == 557, "Unexpected development size")
    rng = np.random.default_rng(SEED)
    order = np.r_[rng.permutation(np.flatnonzero(~seen)), rng.permutation(np.flatnonzero(seen))]
    # Consume the same draws for all candidate widths as in the training run.
    rng = np.random.default_rng(SEED + 1)
    starts = np.zeros((len(WIDTHS), len(x)), np.int32)
    for i, (text, _, _) in enumerate(triplets):
        start = 3 * i
        s = clean(text)
        variants = list(dict.fromkeys([s, augment(s) or s]))
        candidates = [
            "".join(map(chr, tok.encode(v, add_special_tokens=False).ids)) for v in variants
        ]
        human = "".join(map(chr, x[start, : n[start]]))
        candidates = [c for c in candidates if human in c]
        require(bool(candidates), "Human crop does not match the training view")
        for j in range(start, start + 3):
            if not n[j]:
                continue
            row = "".join(map(chr, x[j, : n[j]]))
            if j == start + 2:
                candidates = [c for c in candidates if row not in c]
                require(bool(candidates), "No distinct refinement")
            for k, width in enumerate(WIDTHS):
                limit = max(0, len(row) - width)
                pos = int(rng.integers(limit + 1))
                if j == start + 2 and any(row[pos : pos + width] in c for c in candidates):
                    pos = next(
                        int(z)
                        for z in rng.permutation(limit + 1)
                        if all(row[z : z + width] not in c for c in candidates)
                    )
                starts[k, j] = pos
    return x, n, order, starts, valid


def microbatches(items):
    work = sorted(items, key=lambda item: -len(item[1]))
    i = 0
    while i < len(work):
        width = (len(work[i][1]) + 7) // 8 * 8
        batch = work[i : i + max(1, 4096 // width)]
        i += len(batch)
        yield [p[0] % 3 for p in batch], [p[1] for p in batch]


def run(path, folder):
    from device41 import init, check
    from network41 import Big, torch, nn, F
    from q45 import predict, input_batch

    output_dir(folder)
    teacher = "v40_long/long14.pt"
    names = [
        teacher,
        "models/qwen3-official/Qwen3-14B-Q8_0.gguf",
        "v39_big/weights14.json",
        "v37_train/models/qwen/tokenizer.json",
    ]
    freeze = get(D / "freeze.json")["hashes"]
    verify({k: freeze[k] for k in names})
    splits = data(path)
    tok = tokenizer(QPATH)
    x, n, order, starts, valid = prepare(splits, tok)
    dev = [
        np.asarray(tok.encode(clean(s), add_special_tokens=False).ids, np.int32)
        for row, keep in zip(splits["D"], valid, strict=True)
        if keep
        for s in row
    ]
    init()
    net = Big(14)
    ck = torch.load(ROOT / teacher, map_location="cpu", weights_only=True)
    w = {k: v for k, v in ck["weights"].items() if not k.startswith("local.")}
    require(
        set(w) == {k for k, v in net.named_parameters() if v.requires_grad},
        "Unexpected starting weights",
    )
    missing, extra = net.load_state_dict(w, strict=False)
    require(not extra and all(k.endswith("norm.weight") for k in missing), "Missing layers")
    net.config.pad_token_id = 0
    opt = torch.optim.AdamW(
        [{"params": net.adapters}, {"params": net.head.parameters()}],
        lr=2e-5,
        weight_decay=0.01,
        fused=True,
    )
    torch.manual_seed(SEED)
    total = math.ceil(len(order) / 8)
    warm = math.ceil(0.03 * total)
    best = -1
    for step, index in enumerate(range(0, len(order), 8), 1):
        width = 256 if index < 120 else 384 if index < 12000 else 512
        first = starts[WIDTHS.index(width)]
        ids = (order[index : index + 8, None] * 3 + np.arange(3)).ravel()
        items = [(k, x[k, first[k] : min(n[k], first[k] + width)]) for k in ids if n[k]]
        factor = min(step / warm, 0.1 + 0.9 * (total - step) / (total - warm))
        for group, rate in zip(opt.param_groups, (2e-5, 7e-5), strict=True):
            group["lr"] = rate * factor
        net.train()
        opt.zero_grad(set_to_none=True)
        for labels, seq in microbatches(items):
            logits = input_batch(net, seq)
            loss = F.cross_entropy(
                logits, torch.tensor(labels, device="cuda"), reduction="sum"
            ) / len(items)
            loss.backward()
            check()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        count = min(index + 8, len(order))
        if count in MARKS:
            opt.zero_grad(set_to_none=True)
            scores = predict(net, dev)
            f1 = stats(np.arange(len(dev)) % 3, scores.argmax(1))["F1"]
            print(f"{count} triplets   development macro-F1 {f1:.6f}", flush=True)
            if f1 > best:
                best = f1
                weights = {
                    k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad
                }
                torch.save(dict(groups=count, weights=weights, step=step), folder / "best14.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    run(args.training_file, args.output_dir)
