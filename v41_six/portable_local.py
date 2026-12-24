import numpy as np

WIDTH = 1 << 19


def features(tokens, meta):
    pad = np.r_[len(meta) - 1, len(meta) - 1, tokens].astype(np.int64)
    c, b, a = pad[2:], pad[1:-1], pad[:-2]
    mc, mb, ma = meta[c], meta[b], meta[a]
    rr = np.column_stack(
        [
            c,
            b * 200003 + c,
            (a * 200003 + b) * 200003 + c,
            mb * 200003 + c,
            b * 200003 + mc,
            mc,
            mb * 200003 + mc,
            (ma * 200003 + mb) * 200003 + mc,
            a * 200003 + c,
        ]
    )
    rr += np.arange(rr.shape[1]) * 17288305567213
    rr ^= rr >> 21
    rr *= 321901
    rr ^= rr >> 17
    return (rr & (WIDTH - 1)).astype(np.int32)


def pool(heat):
    # Rows are token positions. No cross-document features.
    dif = np.diff(heat, axis=0, prepend=heat[:1])
    return np.vstack(
        [
            heat.mean(0),
            heat.std(0),
            np.quantile(heat, [0.03, 0.25, 0.75, 0.97], axis=0),
            heat.max(0),
            heat.min(0),
            np.quantile(dif, [0.02, 0.98], axis=0),
            dif.min(0),
            dif.max(0),
            np.maximum(heat, 0).mean(0),
            np.minimum(heat, 0).mean(0),
        ]
    ).T
