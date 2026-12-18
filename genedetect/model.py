"""Bidirectional GENERanno 0.5B encoder and one five-channel coverage projection.

The layout follows GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator,
revision f82bd1f782959cd9a30300a644fb0b57c2e32821. The local forward uses
native PyTorch SDPA and consumes only config, vocabulary and safetensors.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import CHANNELS

PAD_ID = 3
BASE_IDS = {"A": 32, "C": 33, "G": 34, "N": 37, "T": 40}
MAX_LENGTH = 8192


def encode(sequence: str) -> list[int]:
    """One position per input character. No BOS/EOS. Ambiguous symbols map to N."""
    return [BASE_IDS.get(base.upper(), BASE_IDS["N"]) for base in sequence]


@dataclass(frozen=True)
class _Config:
    hidden_size: int = 1280
    intermediate_size: int = 3520
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    num_hidden_layers: int = 28

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads


def _validate(folder: Path) -> None:
    actual = json.loads((folder / "config.json").read_text())
    expected = {
        **asdict(_Config()),
        "model_type": "generanno",
        "k": 1,
        "vocab_size": 64,
        "num_prediction_heads": 2,
        "use_mlp_classifier": False,
        "label2id": {"NON_CODING": 0, "CDS": 1},
        "pad_token_id": PAD_ID,
        "max_position_embeddings": MAX_LENGTH,
        "rope_theta": 500000.0,
        "rope_scaling": None,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "attention_bias": False,
        "mlp_bias": False,
    }
    for name, value in expected.items():
        if name not in actual or actual[name] != value:
            raise ValueError(f"Incompatible GENERanno config field: {name}")
    vocab = dict(line.split() for line in (folder / "vocab.txt").read_text().splitlines())
    for token, idx in {**BASE_IDS, "<pad>": PAD_ID}.items():
        if vocab.get(token) != str(idx):
            raise ValueError(f"Incompatible vocabulary entry: {token}")


class _RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-5)
        return self.weight * h.to(x.dtype)


class _Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        width = cfg.hidden_size
        size_kv = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, size_kv, bias=False)
        self.v_proj = nn.Linear(width, size_kv, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, mask, cos, sin):
        b, n, width = x.shape
        copies = self.cfg.num_attention_heads // self.cfg.num_key_value_heads

        def project(layer):
            return layer(x).view(b, n, -1, self.cfg.head_dim).transpose(1, 2)

        def rotate(t):
            left, right = t.chunk(2, dim=-1)
            return t * cos.to(t.dtype) + torch.cat((-right, left), -1) * sin.to(t.dtype)

        q = rotate(project(self.q_proj))
        k = rotate(project(self.k_proj)).repeat_interleave(copies, dim=1)
        v = project(self.v_proj).repeat_interleave(copies, dim=1)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return self.o_proj(result.transpose(1, 2).reshape(b, n, width))


class _MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, mid = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(width, mid, bias=False)
        self.up_proj = nn.Linear(width, mid, bias=False)
        self.down_proj = nn.Linear(mid, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.hidden_size)
        self.self_attn = _Attention(cfg)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size)
        self.mlp = _MLP(cfg)

    def forward(self, x, mask, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), mask, cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class _Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, cfg.hidden_size, PAD_ID)
        self.layers = nn.ModuleList(_Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = _RMSNorm(cfg.hidden_size)
        self.head_dim = cfg.head_dim

    def blocks(self, h, mask, start, end):
        # Build rotary factors once per padded batch, always in float32.
        with torch.autocast(device_type=h.device.type, enabled=False):
            powers = torch.arange(0, self.head_dim, 2, device=h.device).float() / self.head_dim
            frequencies = 1.0 / (500000.0**powers)
            angles = torch.outer(torch.arange(h.size(1), device=h.device).float(), frequencies)
            angles = torch.cat((angles, angles), -1)
            cos, sin = angles.cos(), angles.sin()
        for i in range(start, end):
            h = self.layers[i](h, mask, cos, sin)
        return h

    def forward(self, ids, attention_mask):
        # Broadcast valid keys. Drop the mask on uniform batches to allow flash SDPA.
        mask = None if attention_mask.all() else attention_mask.bool()[:, None, None, :]
        return self.norm(self.blocks(self.embed_tokens(ids), mask, 0, len(self.layers)))


class GeneDetect(nn.Module):
    """One logit per base for CDS+, CDS-, tRNA+, tRNA- and unoriented array."""

    def __init__(self, encoder, unfreeze):
        super().__init__()
        if not 0 <= unfreeze <= len(encoder.layers):
            raise ValueError(f"unfreeze must be between 0 and {len(encoder.layers)}")
        self.encoder = encoder.requires_grad_(False)
        self.split = len(encoder.layers) - unfreeze
        if unfreeze:
            self.encoder.layers[-unfreeze:].requires_grad_(True)
            self.encoder.norm.requires_grad_(True)
        self.head = nn.Linear(encoder.embed_tokens.embedding_dim, len(CHANNELS))
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def frozen(self, ids):
        """Equal-length, unpadded views. The frozen encoder contains no dropout."""
        return self.encoder.blocks(self.encoder.embed_tokens(ids), None, 0, self.split)

    def from_frozen(self, h):
        h = self.encoder.blocks(h, None, self.split, len(self.encoder.layers))
        return self.head(self.encoder.norm(h))

    def forward(self, input_ids, attention_mask):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must have the same [B,L] shape")
        if not 1 <= input_ids.shape[1] <= MAX_LENGTH:
            raise ValueError(f"Input window must have 1 to {MAX_LENGTH} positions")
        return self.head(self.encoder(input_ids, attention_mask))


def build_model(path: str, unfreeze: int) -> GeneDetect:
    """Create a CPU model. 'tiny' is a random two-layer smoke-test model."""
    if str(path) == "tiny":
        return GeneDetect(_Encoder(_Config(32, 64, 4, 2, 2)), unfreeze)

    from safetensors.torch import load_file

    folder = Path(path)
    _validate(folder)
    state = load_file(str(folder / "model.safetensors"), device="cpu")
    readouts = torch.stack([state.pop(f"score.{i}.weight") for i in range(2)])
    if readouts.shape != (2, 2, 1280):
        raise ValueError("Expected two binary GENERanno strand readouts")
    # Bind memory-mapped tensors directly, avoiding a second 2 GB CPU parameter copy.
    with torch.device("meta"):
        encoder = _Encoder(_Config())
    encoder.load_state_dict(
        {k.removeprefix("model."): v for k, v in state.items()}, strict=True, assign=True
    )
    model = GeneDetect(encoder, unfreeze)
    with torch.no_grad():
        # P(CDS) = softmax([noncoding, coding])[1] = sigmoid(coding - noncoding).
        model.head.weight[:2].copy_(readouts[:, 1] - readouts[:, 0])
    return model
