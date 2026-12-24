"""Load Q8_0 blocks and quantize their linear projections to NF4."""

from device41 import HUB, D, check
import gguf
import torch
import json
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)
import bitsandbytes.functional as bf

BF = torch.bfloat16
projmap = {
    "attn_k": "self_attn.k_proj",
    "attn_q": "self_attn.q_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_gate": "mlp.gate_proj",
}
normmap = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_q_norm": "self_attn.q_norm",
}


def expand8(t):
    assert t.tensor_type.name == "Q8_0"
    a = torch.from_numpy(np.array(t.data, copy=True)).cuda().view(torch.uint8).view(-1, 34)
    d = a[:, :2].view(torch.float16)
    return (
        (a[:, 2:].view(torch.int8).float() * d.float())
        .to(BF)
        .reshape(int(t.shape[1]), int(t.shape[0]))
    )


class NF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, state):
        ctx.quant = (weight, state)
        return F.linear(x, bf.dequantize_4bit(weight, state))

    @staticmethod
    def backward(ctx, dy):
        return F.linear(dy, bf.dequantize_4bit(*ctx.quant).T), None, None


class QL(nn.Module):
    def __init__(self, t, r, alpha):
        super().__init__()
        w = expand8(t)
        self.out_features, self.in_features = w.shape
        q, self.state = bf.quantize_4bit(
            w, blocksize=64, compress_statistics=True, quant_type="nf4"
        )
        assert self.state.nested and self.state.quant_type == "nf4"
        self.register_buffer("q", q, persistent=False)
        self.A = nn.Parameter(torch.empty(r, self.in_features, device="cuda"))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.B = nn.Parameter(torch.zeros(self.out_features, r, device="cuda"))
        self.scale = alpha / r
        self.drop = nn.Dropout(0.05)

    def forward(self, x):
        base = NF.apply(x, self.q, self.state)
        y = F.linear(F.linear(self.drop(x), self.A.to(BF)), self.B.to(BF))
        return base + y * self.scale


def fixed_norm(module, t):
    assert t.tensor_type.name == "F32"
    module.weight = nn.Parameter(
        torch.tensor(np.array(t.data), device="cuda", dtype=BF), requires_grad=False
    )


class Big(nn.Module):
    def __init__(self, size, rank=16, alpha=16):
        super().__init__()
        path = HUB / f"qwen3-official/Qwen3-{size}B-Q8_0.gguf"
        meta = json.loads((D / f"weights{size}.json").read_text())
        assert path.name in meta["matched"] and meta["bytes"] == path.stat().st_size
        r = gguf.GGUFReader(str(path))

        def val(k):
            return r.fields["qwen3." + k].contents()

        d = val("embedding_length")
        layers = val("block_count")
        config = Qwen3Config(
            vocab_size=151936,
            hidden_size=d,
            num_hidden_layers=layers,
            intermediate_size=val("feed_forward_length"),
            num_attention_heads=val("attention.head_count"),
            num_key_value_heads=val("attention.head_count_kv"),
            head_dim=val("attention.key_length"),
            rms_norm_eps=val("attention.layer_norm_rms_epsilon"),
            max_position_embeddings=val("context_length"),
            rope_theta=val("rope.freq_base"),
            use_cache=False,
            tie_word_embeddings=False,
            attention_dropout=0.0,
            attention_bias=False,
        )
        config._attn_implementation = "sdpa"
        assert (d, layers) == {8: (4096, 36), 14: (5120, 40)}[size] and config.head_dim == 128
        self.config = config
        self.d = d
        tensors = {t.name: t for t in r.tensors}
        assert len(tensors) == layers * 11 + 3
        # Text embedding remains at native Q8_0 precision. Do not materialize all rows in BF16.
        emb = tensors["token_embd.weight"]
        assert emb.tensor_type.name == "Q8_0" and tuple(emb.shape) == (d, 151936)
        self.emb = torch.empty((151936, d // 32 * 34), dtype=torch.uint8, device="cuda")
        for j in range(0, len(self.emb), 4096):
            self.emb[j : j + 4096].copy_(
                torch.from_numpy(np.array(emb.data[j : j + 4096], copy=True))
            )
        self.rotary = Qwen3RotaryEmbedding(config, device="cuda")
        self.blocks = nn.ModuleList()
        for j in range(layers):
            with torch.device("meta"):
                block = Qwen3DecoderLayer(config, j)
            for name, target in normmap.items():
                fixed_norm(block.get_submodule(target), tensors[f"blk.{j}.{name}.weight"])
            for name, target in projmap.items():
                mod, attr = target.split(".")
                old = block.get_submodule(target)
                q = QL(tensors[f"blk.{j}.{name}.weight"], rank, alpha)
                assert old.in_features == q.in_features and old.out_features == q.out_features
                setattr(block.get_submodule(mod), attr, q)
            assert all(v.device.type == "cuda" for v in block.parameters())
            self.blocks.append(block)
            check()
        self.norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        fixed_norm(self.norm, tensors["output_norm.weight"])
        self.head = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(0.1), nn.Linear(d * 2, 3)).cuda()
        self.adapters = [v for v in self.blocks.parameters() if v.requires_grad]
        assert len(self.adapters) == len(self.blocks) * 14
        self.depth = 3
        print(
            "loaded",
            layers,
            "NF4 projections",
            len(self.adapters) // 2,
            "LoRA parameters",
            sum(v.numel() for v in self.adapters),
            flush=True,
        )

    def embed(self, x):
        raw = self.emb.index_select(0, x.flatten()).reshape(-1, 34)
        return (
            (raw[:, 2:].view(torch.int8).float() * raw[:, :2].view(torch.float16).float())
            .to(BF)
            .view(*x.shape, self.d)
        )

    def encode(self, x):
        h = self.embed(x)
        idx = torch.arange(x.shape[1], device="cuda")[None, :]
        rope = self.rotary(h, idx)
        if self.training:
            h.requires_grad_(True)

        def group(z, begin, end):
            for j in range(begin, end):
                z = self.blocks[j](
                    z, position_embeddings=rope, attention_mask=None, use_cache=False
                )
            return z

        if self.training and self.depth > 0:
            for start in range(0, len(self.blocks), self.depth):
                h = checkpoint(
                    group, h, start, min(start + self.depth, len(self.blocks)), use_reentrant=True
                )
        else:
            h = group(h, 0, len(self.blocks))
        return self.norm(h)

    def forward(self, x, n):
        h = self.encode(x)
        # Prefix-causal mask is supplied by SDPA is_causal; padding is strictly to the right.
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < n[:, None]
        mean = (h.float() * mask[:, :, None]).sum(1) / n[:, None]
        last = h[torch.arange(len(x), device=x.device), n - 1].float()
        return self.head(torch.cat([F.layer_norm(v, (self.d,)) for v in [mean, last]], 1))
