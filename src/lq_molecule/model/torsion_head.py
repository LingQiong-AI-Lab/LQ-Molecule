"""Explicit token rigid-frame and sub-token orthogonal torsional arc refinement head."""
from __future__ import annotations

import math
import torch
from torch import nn


def taylor_safe_sinc_cosc(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    th2 = theta * theta
    small = theta.abs() < 1.0e-3
    safe_th = torch.where(small, torch.ones_like(theta), theta)
    safe_th2 = torch.where(small, torch.ones_like(th2), th2)

    sinc_exact = torch.sin(safe_th) / safe_th
    cosc_exact = (1.0 - torch.cos(safe_th)) / safe_th2

    sinc_taylor = 1.0 - th2 * (1.0 / 6.0 - th2 * (1.0 / 120.0))
    cosc_taylor = 0.5 - th2 * (1.0 / 24.0 - th2 * (1.0 / 720.0))

    return torch.where(small, sinc_taylor, sinc_exact), torch.where(small, cosc_taylor, cosc_taylor * 0.0 + cosc_exact)


def exact_rodrigues_delta_over_cout(
    omega: torch.Tensor,
    lever_u: torch.Tensor,
    c_out: torch.Tensor,
    eta: torch.Tensor,
) -> torch.Tensor:
    alpha = c_out * eta
    omega_norm = torch.linalg.vector_norm(omega, dim=-1, keepdim=True)
    angle = alpha * omega_norm
    sinc_val, cosc_val = taylor_safe_sinc_cosc(angle)

    w_cross_u = torch.cross(omega, lever_u, dim=-1)
    w_cross_w_cross_u = torch.cross(omega, w_cross_u, dim=-1)
    return eta * sinc_val * w_cross_u + (c_out * (eta * eta)) * cosc_val * w_cross_w_cross_u


def deterministic_token_centroids(
    x_atom: torch.Tensor,
    tok_idx_1d: torch.Tensor,
    n_token: int,
    atom_mask_1d: torch.Tensor | None = None,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    lead_shape = x_atom.shape[:-2]
    n_atom = int(x_atom.shape[-2])
    x_flat = x_atom.reshape(-1, n_atom, 3)

    if atom_mask_1d is not None:
        valid_f = atom_mask_1d.to(device=x_atom.device, dtype=x_atom.dtype)
    else:
        valid_f = torch.ones((n_atom,), device=x_atom.device, dtype=x_atom.dtype)

    chunks = []
    for t0 in range(0, n_token, chunk_tokens):
        t1 = min(n_token, t0 + chunk_tokens)
        tok_ids = torch.arange(t0, t1, device=x_atom.device, dtype=tok_idx_1d.dtype)[:, None]
        membership = (tok_idx_1d[None, :] == tok_ids).to(dtype=x_atom.dtype) * valid_f[None, :]
        denom = membership.sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = membership / denom
        c_chunk = torch.matmul(weights.unsqueeze(0), x_flat)
        chunks.append(c_chunk)

    centroids = torch.cat(chunks, dim=-2) if len(chunks) > 1 else chunks[0]
    return centroids.reshape(*lead_shape, n_token, 3)


class RigidTorsionHead(nn.Module):
    """Token rigid-frame and atom-level orthogonal circular-arc coordinate update head."""

    def __init__(
        self,
        c_token: int = 768,
        c_atom: int = 128,
        tok_proj_dim: int = 64,
        hidden_dim: int = 128,
        max_angle_rad: float = 0.5 * math.pi,
        max_trans_A: float = 1.5,
        sigma_torsion: float = 4.0,
        max_lever_arm_A: float = 8.0,
    ) -> None:
        super().__init__()
        self.c_token = int(c_token)
        self.c_atom = int(c_atom)
        self.max_angle_rad = float(max_angle_rad)
        self.max_trans_A = float(max_trans_A)
        self.sigma_torsion = float(sigma_torsion)
        self.max_lever_arm_A = float(max_lever_arm_A)

        self.ln_tok = nn.LayerNorm(c_token)
        self.token_frame_mlp = nn.Sequential(
            nn.Linear(c_token + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.token_frame_out = nn.Linear(hidden_dim, 6)

        self.tok_to_atom_ctx = nn.Linear(c_token, tok_proj_dim, bias=False)
        self.atom_torsion_mlp = nn.Sequential(
            nn.Linear(c_atom + tok_proj_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.atom_torsion_out = nn.Linear(hidden_dim, 3)
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        a_token: torch.Tensor,
        q_norm: torch.Tensor,
        r_base: torch.Tensor,
        x_noisy: torch.Tensor,
        t_hat: torch.Tensor,
        atom_to_token_idx: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
        sigma_data: float = 16.0,
    ) -> torch.Tensor:
        orig_dtype = r_base.dtype
        n_token = int(a_token.shape[-2])
        n_atom = int(r_base.shape[-2])

        a_f = a_token.float()
        q_f = q_norm.float()
        r_f = r_base.float()
        x_n_f = x_noisy.float()
        t_f = t_hat.float()

        tok_idx_1d = atom_to_token_idx.reshape(-1)[:n_atom].long()
        mask_1d = None
        if atom_mask is not None and atom_mask.numel() >= n_atom:
            mask_1d = atom_mask.reshape(-1)[:n_atom].bool()

        s_ratio = (t_f / float(sigma_data))[..., None, None]
        inv_denom = torch.rsqrt(1.0 + s_ratio * s_ratio)
        c_skip = inv_denom * inv_denom
        c_out = t_f[..., None, None] * inv_denom
        x_base = c_skip * x_n_f + c_out * r_f

        centroids = deterministic_token_centroids(x_base, tok_idx_1d, n_token=n_token, atom_mask_1d=mask_1d)
        anchors = centroids[..., tok_idx_1d, :]
        u_raw = x_base - anchors
        if mask_1d is not None:
            u_raw = u_raw * mask_1d.to(dtype=u_raw.dtype)[..., :, None]

        u_norm = torch.linalg.vector_norm(u_raw, dim=-1, keepdim=True)
        u_rot = u_raw * (self.max_lever_arm_A / u_norm.clamp_min(self.max_lever_arm_A))
        u_feat = torch.tanh(u_raw * 0.2)

        log_sigma_tok = torch.log1p(t_f / float(sigma_data))[..., None, None].expand(*a_f.shape[:-1], 1)
        log_sigma_atom = torch.log1p(t_f / float(sigma_data))[..., None, None].expand(*q_f.shape[:-1], 1)

        a_ln = self.ln_tok(a_f)
        tok_raw = self.token_frame_out(self.token_frame_mlp(torch.cat([a_ln, log_sigma_tok], dim=-1)))
        theta_tok = self.max_angle_rad * torch.tanh(tok_raw[..., :3])
        trans_tok = self.max_trans_A * torch.tanh(tok_raw[..., 3:])

        tok_ctx_atom = self.tok_to_atom_ctx(a_ln)[..., tok_idx_1d, :]
        phi_raw = self.atom_torsion_out(
            self.atom_torsion_mlp(torch.cat([q_f, tok_ctx_atom, u_feat, log_sigma_atom], dim=-1))
        )
        phi_atom = self.max_angle_rad * torch.tanh(phi_raw)

        gate = torch.tanh(self.residual_gate.float())
        omega_eff = gate * (theta_tok[..., tok_idx_1d, :] + phi_atom)
        trans_eff = gate * trans_tok[..., tok_idx_1d, :]

        eta = torch.rsqrt(self.sigma_torsion * self.sigma_torsion + (t_f * t_f))[..., None, None]
        delta_r_rot = exact_rodrigues_delta_over_cout(omega_eff, u_rot, c_out=c_out, eta=eta)
        delta_r = delta_r_rot + eta * trans_eff

        if mask_1d is not None:
            delta_r = delta_r * mask_1d.to(dtype=delta_r.dtype)[..., :, None]

        return (r_f + delta_r).to(dtype=orig_dtype)
