"""Seven document classifiers and an optional full-text reader."""

import numpy as np
from device41 import V, ROOT, D, check
from network41 import Big, torch, nn
import gpu_data as gd
from tokenizers import Tokenizer


def tok():
    t = Tokenizer.from_file(str(V / "models/qwen/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    return t


class Small:
    def __init__(self):
        import encoder12

        self.decoder = encoder12.Reader()
        self.frozen = {}
        for key in ("large", "style"):
            self.frozen[key] = (gd.load_model(gd.PATHS[key]), gd.token(gd.PATHS[key]))
        self.weights = {}
        for key in ["large", "style", "decoder", "spread"]:
            with np.load(V / f"cache/topic_{key}.npz") as z:
                self.weights[key] = z["weight"], z["bias"]
        ck = torch.load(V / "cache/xlmr.pt", weights_only=True, map_location="cpu", mmap=True)
        self.stem = gd.AutoModel.from_pretrained(
            gd.PATHS["large"],
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        self.stem.encoder.load_state_dict(ck["blocks"])
        self.stem.embeddings.word_embeddings.to(dtype=torch.bfloat16)
        self.head = nn.Sequential(
            nn.LayerNorm(self.stem.config.hidden_size),
            nn.Dropout(0.1),
            nn.Linear(self.stem.config.hidden_size, 3),
        )
        self.head.load_state_dict(ck["head"])
        self.head.eval().cuda()
        self.stem.eval().cuda()

    def linear(self, k, x):
        w, b = self.weights[k]
        return (x.reshape(-1).astype("f") @ w + b)[:3]

    @torch.inference_mode()
    def __call__(self, t):
        if not isinstance(t, str):
            raise TypeError
        v = {}
        for k, n, ls in [("large", 512, [12, 18, 21, 24]), ("style", 256, [6, 9, 10, 11, 12])]:
            net, token = self.frozen[k]
            q, m = gd.batch([gd.ids(token, t, n)], token.pad_token_id)
            h = net(q, attention_mask=m, return_dict=True, output_hidden_states=True).hidden_states
            x = (
                torch.stack([(h[j].float() * m[:, :, None]).sum(1) / m.sum(1)[:, None] for j in ls])
                .cpu()
                .numpy()
            )
            v[k] = self.linear(k, x)
        a = self.decoder.one(t)
        for k, i in [("decoder", 0), ("spread", 1)]:
            v[k] = self.linear(k, a[i])
        token = self.frozen["large"][1]
        x = (
            [token.cls_token_id]
            + token.encode(t, add_special_tokens=False, verbose=False)[:510]
            + [token.sep_token_id]
        )
        q, m = gd.batch([x], token.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.stem(q, attention_mask=m, return_dict=True).last_hidden_state
        ft = self.head((h.float() * m[:, :, None]).sum(1) / m.sum(1)[:, None]).cpu().numpy()
        return np.vstack([v[k] for k in ("large", "decoder", "spread", "style")] + [ft])


class Reader:
    def __init__(self, kind):
        large = kind == "full"
        net = Big(14 if large else int(kind))
        path = ROOT / "v40_long/long14.pt" if large else D / f"qlora{kind}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if large:
            net.local = nn.Sequential(
                nn.LayerNorm(net.d),
                nn.Linear(net.d, 96),
                nn.GELU(),
                nn.Dropout(0.12),
                nn.Linear(96, 1),
            ).cuda()
        missing, extra = net.load_state_dict(ck["weights"], strict=False)
        assert not extra and all(k.endswith("norm.weight") for k in missing)
        self.net = net.eval()
        self.tok = tok()
        self.large = large

    @torch.inference_mode()
    def __call__(self, t):
        if not isinstance(t, str):
            raise TypeError
        a = self.tok.encode(t, add_special_tokens=False).ids
        if not a:
            raise ValueError("Empty")
        if not self.large:
            row = a if len(a) <= 192 else a[:96] + a[-96:]
            x = torch.tensor([row + [0] * (192 - len(row))], device="cuda")
            return self.net(x, torch.tensor([len(row)], device="cuda"))[0].cpu().numpy()
        start = 0
        z = np.zeros(3, float)
        seen = 0
        while True:
            end = min(len(a), start + 1024)
            row = a[start:end]
            left = 96 if start else 0
            x = torch.tensor([row + [0] * (-len(row) % 8)], device="cuda")
            sc = self.net(x, torch.tensor([len(row)], device="cuda"))[0].cpu().numpy()
            z += (len(row) - left) * sc / len(a)
            seen += len(row) - left
            check()
            if end == len(a):
                break
            start = end - 96
        assert seen == len(a)
        return z, np.asarray(a, np.int32)
