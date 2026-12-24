"""Layer-wise mean and dispersion of the decoder representations."""

from pathlib import Path
import numpy as np
import torch
from gpu_data import load_model
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "v2_breakthrough/models/Qwen2.5-0.5B-Instruct"
LENGTH = 256
BS = 1
LAYERS = [10, 16, 21, 24]
PROMPT = "<|im_start|>user\nWrite the following article. Return only the final text.<|im_end|>\n<|im_start|>assistant\n"


class Reader:
    def __init__(self):
        self.net = load_model(Q)
        self.tok = Tokenizer.from_file(str(Q / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.prefix = self.tok.encode(PROMPT, add_special_tokens=False).ids
        assert len(self.prefix) == 19

    @torch.inference_mode()
    def read(self, docs):
        b = len(docs)
        n = len(self.prefix)
        assert 0 < b <= BS
        x = np.full((BS * 2, 280), 151645, dtype="int64")
        x[:, :n] = self.prefix
        lengths = np.ones(BS * 2, "int64")
        for j, s in enumerate(docs):
            tokens = self.tok.encode(s, add_special_tokens=False).ids or [151645]
            for i, v in enumerate((tokens[:LENGTH], tokens[-LENGTH:])):
                x[2 * j + i, n : n + len(v)] = v
                lengths[2 * j + i] = len(v)
        t = torch.as_tensor(x, device="cuda")
        mask = (
            torch.arange(LENGTH, device="cuda")[None, :, None]
            < torch.as_tensor(lengths, device="cuda")[:, None, None]
        )
        h = self.net(t, use_cache=False, output_hidden_states=True, return_dict=True).hidden_states
        vals = []
        for k in LAYERS:
            a = torch.nn.functional.normalize(h[k][:, n : n + LENGTH].float(), dim=-1) * 30
            pool = lambda v: (v * mask).sum(1) / mask.sum(1)
            mu = pool(a)
            sd = (pool(a.square()) - mu.square()).clamp_min(0).sqrt()
            vals.append(torch.stack([mu, sd], 1).reshape(BS, 2, 2, -1).mean(1))
        return torch.stack(vals, 2)[:b].half().cpu().numpy()

    def one(self, s):
        return self.read([s])[0]
