"""Run the seven classifiers and request full-document evidence on disputed cases."""

from pathlib import Path
import sys
import argparse
import gc

D = Path(__file__).resolve().parent
V = D.parent / "v41_six"
sys.path[:0] = [str(D), str(V)]
from records import get, load_rows, output_dir, verify, write_predictions
import numpy as np
from inference41 import Decision


def run(source, folder):
    rows = load_rows(source)
    output_dir(folder)
    verify(get(V / "release.json")["hashes"])
    verify(get(D / "freeze.json")["hashes"])
    from device41 import init, check
    from channels import Small, Reader, torch

    judge = Decision()
    raw = np.zeros((len(rows), 7, 3), float)
    init()
    results = []
    for part in ("small", "8", "14", "full"):
        net = Small() if part == "small" else Reader(part)
        for i, row in enumerate(rows):
            check()
            if part == "small":
                raw[i, :5] = net(row["text"])
            elif part == "full":

                def read(reader=net, text=row["text"]):
                    scores, tokens = reader(text)
                    return scores, judge.local.score(tokens)

                results.append(int(judge.one(raw[i], read)))
                del read
            else:
                raw[i, 5 if part == "8" else 6] = net(row["text"])
        torch.cuda.synchronize()
        del net
        gc.collect()
        torch.cuda.empty_cache()
        assert np.isfinite(raw).all()
    np.save(folder / "channels.npy", raw)
    write_predictions(folder, rows, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=D / "testp2.json")
    parser.add_argument("--out", type=Path, default=D / "phase2_v41")
    args = parser.parse_args()
    run(args.source, args.out)
