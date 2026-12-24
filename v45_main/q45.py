"""Qwen3-4B-Base with a last-token classifier and rank-64 adapters."""

import math
import gc
import numpy as np
from base45 import QPATH, D, SEED
from device41 import check
from torch.utils.checkpoint import checkpoint
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

BF = torch.bfloat16
PAD = 151643


class Adapter(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.linear = w
        self.A = nn.Parameter(torch.empty(64, w.in_features))
        self.B = nn.Parameter(torch.zeros(w.out_features, 64))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        low = F.linear(F.dropout(x, 0.1, self.training), self.A.to(BF))
        return self.linear(x) + F.linear(low, self.B.to(BF)) * 0.25


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.base, info = AutoModel.from_pretrained(
            QPATH,
            dtype=BF,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        self.config = self.base.config
        self.config.pad_token_id = PAD
        self.config.use_cache = False
        assert (
            not info["missing_keys"]
            and len(self.base.layers) == 36
            and not self.base.has_sliding_layers
        )
        self.base.requires_grad_(False)
        torch.manual_seed(SEED)
        for layer in self.base.layers:
            for name, module in list(layer.named_modules()):
                if isinstance(module, nn.Linear):
                    parent, key = name.rsplit(".", 1)
                    setattr(layer.get_submodule(parent), key, Adapter(module))
        assert sum(isinstance(a, Adapter) for a in self.modules()) == 252
        self.score = nn.Linear(self.config.hidden_size, 3, bias=False)
        nn.init.normal_(self.score.weight, 0, 0.02)
        self.params = [p for p in self.parameters() if p.requires_grad]
        assert len(self.params) == 505
        self.depth = 4
        self.cuda()

    def forward(self, x, n):
        h = self.base.embed_tokens(x)
        idx = torch.arange(x.shape[1], device=x.device)[None, :]
        pos = self.base.rotary_emb(h, idx)

        def block(v, start, end):
            for i in range(start, end):
                v = self.base.layers[i](
                    v, position_embeddings=pos, attention_mask=None, use_cache=False
                )
            return v

        # Prefix-causal attention means that the actual final token cannot see right padding.
        if self.training:
            h.requires_grad_(True)
            for i in range(0, 36, self.depth):
                h = checkpoint(block, h, i, min(36, i + self.depth), use_reentrant=True)
        else:
            h = block(h, 0, 36)
        last = h[torch.arange(len(x), device=x.device), n - 1]
        return self.score(self.base.norm(last).float())

    def state(self):
        z = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        assert len(z) == 505 and "score.weight" in z
        return z

    def restore(self, st):
        assert set(st) == {k for k, v in self.named_parameters() if v.requires_grad}
        with torch.no_grad():
            for k, v in self.named_parameters():
                if k in st:
                    v.copy_(st[k])


def input_batch(net, seq):
    n = np.array([len(a) for a in seq], np.int64)
    assert n.min() > 0 and n.max() <= 512
    x = np.full((len(seq), (int(n.max()) + 7) // 8 * 8), net.config.pad_token_id, np.int64)
    for i, row in enumerate(seq):
        x[i, : n[i]] = row
    return net(torch.from_numpy(x).cuda(), torch.from_numpy(n).cuda())


def slices(a):
    assert len(a)
    for j in range(0, max(1, len(a) - 96), 416):
        row = a[j : j + 512]
        yield row, (len(row) - (96 if j else 0)) / len(a)


@torch.inference_mode()
def predict(net, docs, cap=6144):
    net.eval()
    work = [(j, row, w) for j, d in enumerate(docs) for row, w in slices(d)]
    # Length bucketing only changes padding computation. No cross-document features.
    work.sort(key=lambda item: -len(item[1]))
    out = np.zeros((len(docs), 3), float)
    weight = np.zeros(len(out), float)
    i = 0
    while i < len(work):
        batch = work[i : i + min(32, max(1, cap // len(work[i][1])))]
        try:
            sc = F.log_softmax(input_batch(net, [w[1] for w in batch]), dim=-1).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if cap <= 512:
                raise
            cap = max(512, cap // 2)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        for (j, row, v), s in zip(batch, sc):
            out[j] += v * s
            weight[j] += v
        i += len(batch)
        check()
    assert np.isfinite(out).all() and np.allclose(weight, 1.0)
    return out


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def ready():
    net = Classifier()
    ck = load(D / "best4.pt")
    assert ck["pad"] == PAD
    net.restore(ck["state"])
    net.eval()
    return net
