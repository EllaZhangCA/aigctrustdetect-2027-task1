"""Tokenization and right padding for the two encoders."""

from pathlib import Path
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer

DIR = Path(__file__).resolve().parent
PATHS = {"style": DIR / "models/mstyledistance", "large": DIR / "models/xlm-roberta-large"}


def token(path):
    return AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_fast=True
    )


def ids(tok, t, cap, cls=True):
    a = tok(t, add_special_tokens=False, verbose=False)["input_ids"]
    k = cap - 2 if cls else cap
    if len(a) > k:
        a = a[: k // 2] + a[-(k - k // 2) :]
    if cls:
        return [tok.cls_token_id] + a + [tok.sep_token_id]
    return a


def batch(values, pad):
    L = max(map(len, values))
    L = (L + 7) // 8 * 8
    a = np.full((len(values), L), pad, dtype=np.int64)
    b = np.zeros_like(a)
    for j, v in enumerate(values):
        a[j, : len(v)] = v
        b[j, : len(v)] = 1
    return torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")


def load_model(path):
    return (
        AutoModel.from_pretrained(
            path,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
