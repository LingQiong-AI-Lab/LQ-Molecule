"""Continuous physical-time timeline context for multi-frame attention."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import torch

PHYSICAL_TIMELINE: ContextVar[PhysicalTimeline | None] = ContextVar("unified_physical_timeline", default=None)


@dataclass(frozen=True)
class PhysicalTimeline:
    tau_ns: torch.Tensor
    valid: torch.Tensor
    nominal_cadence_ns: torch.Tensor

    def validate(self) -> PhysicalTimeline:
        t = self.tau_ns
        assert t.ndim == 1 and self.valid.shape == t.shape and self.valid.dtype == torch.bool
        assert bool(self.valid.all())
        assert bool(torch.isfinite(t).all()) and bool((t[1:] > t[:-1]).all())
        assert bool(torch.isfinite(self.nominal_cadence_ns)) and float(self.nominal_cadence_ns) > 0
        return self

    def physical_distance_in_context_units(self) -> torch.Tensor:
        t = self.tau_ns.double()
        return ((t[:, None] - t[None, :]).abs() / self.nominal_cadence_ns.double()).float()
