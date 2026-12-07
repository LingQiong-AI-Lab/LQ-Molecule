"""Multi-timescale non-Markovian history cross-attention."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class HistoryCrossAttention(nn.Module):
    """Physical-time history cross-attention with learnable relaxation spectrum."""

    def __init__(self, channels: int = 768, width: int = 96, heads: int = 4, n_modes: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.query = nn.Linear(channels, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.horizon = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.weights = nn.Parameter(torch.full((heads, n_modes), -2.0))
        init_taus = torch.tensor([0.08, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0], dtype=torch.float32)
        self.register_buffer("constants_ns", init_taus)
        self.delta_log_taus = nn.Parameter(torch.zeros(n_modes, dtype=torch.float32))
        self.out = nn.Linear(width, channels, bias=False)

    def effective_taus_ns(self) -> torch.Tensor:
        return self.constants_ns * torch.exp(1.5 * torch.tanh(self.delta_log_taus))

    def forward(self, a: torch.Tensor, ctx, gate_scale: float = 1.0) -> torch.Tensor:
        if gate_scale <= 0.0:
            return a
        f, s, n, _ = a.shape
        with torch.autocast(device_type=a.device.type, enabled=False):
            tau = ctx.horizons.float()
            lags = ctx.lags.float()
            valid = ctx.history_valid.bool()
            vf = valid.float()
            lags = torch.where(valid, lags, torch.zeros_like(lags))
            history = ctx.history.float() * vf[:, None, None]
            taus = self.effective_taus_ns()
            phi = -torch.expm1(-(tau[:, None, None] + lags[None, :, None]) / taus)
            bias = -torch.einsum("hm,fkm->hfk", F.softplus(self.weights), phi)
            q = (self.query(a.float()) + self.horizon(torch.log1p(tau)[:, None])[:, None, None]).reshape(
                f, s, n, self.heads, self.dim
            )
            k = self.key(history).reshape(6, n, self.heads, self.dim)
            v = self.value(history).reshape(6, n, self.heads, self.dim)
            logits = torch.einsum("fsnhd,knhd->fsnhk", q, k) / math.sqrt(float(self.dim)) + bias.permute(1, 0, 2)[
                :, None, None
            ]
            logits = logits.masked_fill(~valid[None, None, None, None, :], -1e30)
            attn = logits.softmax(-1) * vf[None, None, None, None, :]
            context = torch.einsum("fsnhk,knhd->fsnhd", attn, v).reshape(f, s, n, self.heads * self.dim)
            delta = (float(gate_scale) * self.out(context)) * ctx.token_valid.float()[None, None, :, None]
            return a + delta.to(a.dtype)


class MemoryRefiner(nn.Module):
    """Holds multi-timescale history cross-attention."""

    def __init__(self) -> None:
        super().__init__()
        self.history_cross_attn = HistoryCrossAttention()
