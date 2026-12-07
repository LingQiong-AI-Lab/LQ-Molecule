"""Continuous physical-time conditioning, adaptive token relaxation clock, and temporal attention bias."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


def history_features(lags: torch.Tensor, stride: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.log1p(lags), torch.log1p(lags / stride)), dim=-1).float()


class PhysicalTargetCondition(nn.Module):
    """Embeds physical target horizons, effective step cadence, reference age, and expected displacement scale."""

    def __init__(self, width: int = 768) -> None:
        super().__init__()
        self.physical_target_embedding = nn.Sequential(nn.Linear(4, 96), nn.SiLU(), nn.Linear(96, width))
        self.displacement_scale_embedding = nn.Sequential(nn.Linear(2, 96), nn.SiLU(), nn.Linear(96, width))

    def forward(
        self,
        horizons: torch.Tensor,
        stride: torch.Tensor,
        reference_age: torch.Tensor,
        scale: torch.Tensor,
        scale_enabled: bool = True,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        h = horizons.float()
        s = stride.float()
        feats = torch.stack(
            (
                torch.log1p(h),
                torch.log1p(h / s),
                torch.log1p(s).expand_as(h),
                torch.log1p(reference_age.float().clamp_min(0.0)).expand_as(h),
            ),
            dim=-1,
        )
        out = self.physical_target_embedding(feats)
        if scale_enabled:
            scale_val = self.displacement_scale_embedding(
                torch.stack((torch.log1p(scale.float()), torch.log1p(h)), dim=-1)
            )
            out = out + scale_val
        return out


class HorizonMemoryGate(nn.Module):
    """Horizon-dependent memory modulation gate."""

    def __init__(self, init_long_gate: float = 1.0) -> None:
        super().__init__()
        self.short_val = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.long_val = nn.Parameter(torch.tensor(float(init_long_gate), dtype=torch.float32))
        self.log_midpoint = nn.Parameter(torch.tensor(2.90, dtype=torch.float32))
        self.raw_steepness = nn.Parameter(torch.tensor(1.50, dtype=torch.float32))
        self.res_mlp = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, horizons_ns: torch.Tensor, scale_ang: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=horizons_ns.device.type, enabled=False):
            lh = torch.log1p(horizons_ns.float().clamp_min(0.0))
            ls = torch.log1p(scale_ang.float().clamp_min(0.0))
            steep = F.softplus(self.raw_steepness) + 0.5
            w = torch.sigmoid(steep * (lh - self.log_midpoint))
            base = (1.0 - w) * self.short_val + w * self.long_val
            delta = self.res_mlp(torch.stack((lh, ls), dim=-1)).squeeze(-1)
            return base + delta


class TokenRelaxationClock(nn.Module):
    """Structure-conditioned continuous physical relaxation clock per token."""

    def __init__(self, c_s: int = 384, c_a: int = 768, n_modes: int = 6) -> None:
        super().__init__()
        self.n_modes = n_modes
        self.s_norm = nn.LayerNorm(c_s)
        init_taus = torch.tensor([0.06, 0.25, 1.0, 4.0, 18.0, 80.0], dtype=torch.float32)
        self.log_tau_base = nn.Parameter(torch.log(init_taus))
        self.tau_shift_head = nn.Linear(c_s, n_modes)
        self.beta_head = nn.Linear(c_s, n_modes)
        self.proj = nn.Sequential(
            nn.Linear(2 * n_modes, 48),
            nn.SiLU(),
            nn.Linear(48, c_a),
        )

    def predict_token_spectrum(self, s_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sn = self.s_norm(s_tok.float())
        log_tau = self.log_tau_base[None, :] + 1.6 * torch.tanh(self.tau_shift_head(sn))
        taus_ns = torch.exp(log_tau).clamp(0.01, 600.0)
        beta = 0.5 + 1.0 * torch.sigmoid(self.beta_head(sn))
        return taus_ns, beta

    def forward(self, horizons_ns: torch.Tensor, s: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=s.device.type, enabled=False):
            n_tok = int(token_valid.shape[0])
            s_tok = s.float().reshape(-1, n_tok, s.shape[-1]).mean(dim=0)
            taus_ns, beta = self.predict_token_spectrum(s_tok)
            h = horizons_ns.float().clamp_min(0.0)
            u = (h[:, None, None] / taus_ns[None, :, :]).clamp(0.0, 60.0)
            powered = (u + 1e-8).pow(beta[None, :, :]) - (1e-8) ** beta[None, :, :]
            phi_relax = -torch.expm1(-powered.clamp_min(0.0))
            psi_rate = u * torch.exp(-u.clamp(0.0, 30.0))
            feats = torch.cat((phi_relax, psi_rate), dim=-1)
            delta = self.proj(feats) * token_valid.float()[None, :, None]
            return delta[:, None, :, :]


class TemporalAttentionBias(nn.Module):
    """Continuous physical-time attention bias across multi-frame transformer blocks."""

    def __init__(self, init_slopes: torch.Tensor, c_s: int, is_token_block: bool, init_sat: float = 4.5) -> None:
        super().__init__()
        n_heads = int(init_slopes.numel())
        self.n_heads = n_heads
        self.is_token_block = bool(is_token_block)
        slopes_abs = init_slopes.detach().float().abs().clamp(1e-5, 2.0)
        init_gamma = (slopes_abs / init_sat).clamp(1e-5, 2.0)
        self.log_gamma_base = nn.Parameter(torch.log(init_gamma))
        inv_sp = math.log(math.expm1(init_sat))
        self.raw_amp = nn.Parameter(torch.full((n_heads,), inv_sp, dtype=torch.float32))
        self.raw_beta = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))

        if self.is_token_block:
            self.s_norm = nn.LayerNorm(c_s)
            self.rate_mod = nn.Linear(c_s, n_heads)
            self.amp_mod = nn.Linear(c_s, n_heads)

    def forward(self, tau_ns: torch.Tensor, a: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        with torch.autocast(device_type=a.device.type, enabled=False):
            t = tau_ns.float()
            dt_mat = (t[:, None] - t[None, :]).abs().clamp_min(0.0)
            beta = 0.45 + 1.10 * torch.sigmoid(self.raw_beta)
            base_gamma = torch.exp(self.log_gamma_base).clamp(1e-6, 25.0)
            base_amp = F.softplus(self.raw_amp).clamp(0.05, 12.0)
            if self.is_token_block and s is not None:
                n_tok = int(a.shape[0])
                s_tok = self.s_norm(s.float().reshape(-1, n_tok, s.shape[-1]).mean(dim=0))
                gamma = base_gamma[None, :] * torch.exp(1.25 * torch.tanh(self.rate_mod(s_tok)))
                amp = base_amp[None, :] * torch.exp(0.35 * torch.tanh(self.amp_mod(s_tok)))
                u = (gamma[:, :, None, None] * dt_mat[None, None, :, :]).clamp(0.0, 50.0)
                b = beta[None, :, None, None]
                powered = (u + 1e-8).pow(b) - (1e-8) ** b
                phi = -torch.expm1(-powered.clamp_min(0.0))
                bias = -amp[:, :, None, None] * phi
                return bias.unsqueeze(1)
            else:
                u = (base_gamma[:, None, None] * dt_mat[None, :, :]).clamp(0.0, 50.0)
                b = beta[:, None, None]
                powered = (u + 1e-8).pow(b) - (1e-8) ** b
                phi = -torch.expm1(-powered.clamp_min(0.0))
                bias = -base_amp[:, None, None] * phi
                lead = (1,) * max(1, a.ndim - 2)
                return bias.reshape(*lead, self.n_heads, len(t), len(t))
