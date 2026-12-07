"""Continuous horizon-dependent displacement scale interpolator."""
from __future__ import annotations

import torch
from torch import nn


class DisplacementScale(nn.Module):
    def __init__(self, stats: dict) -> None:
        super().__init__()
        h = torch.tensor(stats["horizons_ns"], dtype=torch.float64)
        v = torch.tensor(stats["scale_angstrom"], dtype=torch.float64)
        assert h.ndim == v.ndim == 1 and h.shape == v.shape and (h > 0).all()
        self.register_buffer("horizons_ns", h)
        self.register_buffer("scale_angstrom", v)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        anchor = h.abs() < 1e-9
        assert ((h >= self.horizons_ns[0] - 1e-7) | anchor).all() and (h <= self.horizons_ns[-1] + 1e-7).all()
        q = h.double().clamp(self.horizons_ns[0], self.horizons_ns[-1])
        idx = torch.searchsorted(self.horizons_ns, q).clamp(1, len(self.horizons_ns) - 1)
        low = self.horizons_ns[idx - 1]
        high = self.horizons_ns[idx]
        v = self.scale_angstrom[idx - 1] + (q - low) / (high - low) * (
            self.scale_angstrom[idx] - self.scale_angstrom[idx - 1]
        )
        return torch.where(anchor, torch.zeros_like(v), v).float()
