"""Token-level attention pooling and pairwise RBF geometric feature encoder."""
from __future__ import annotations

import torch
from torch import nn


class DynamicStateEncoder(nn.Module):
    def __init__(
        self,
        atom_dim: int = 256,
        single_dim: int = 384,
        pair_dim: int = 128,
        pooling_dim: int = 128,
        pair_hidden_dim: int = 64,
        n_rbf: int = 16,
        rbf_max: float = 20.0,
        alpha_s: float = 0.05,
        alpha_z: float = 0.02,
        pair_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.pair_chunk_size = int(pair_chunk_size)
        self.atom_projector = nn.Sequential(
            nn.LayerNorm(atom_dim), nn.Linear(atom_dim, pooling_dim), nn.SiLU()
        )
        self.attention_score = nn.Linear(pooling_dim, 1, bias=False)
        self.single_mlp = nn.Sequential(
            nn.LayerNorm(pooling_dim), nn.Linear(pooling_dim, single_dim)
        )
        self.pair_node = nn.Sequential(
            nn.LayerNorm(pooling_dim), nn.Linear(pooling_dim, pair_hidden_dim), nn.SiLU()
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * pair_hidden_dim + n_rbf, pair_dim),
            nn.SiLU(),
            nn.Linear(pair_dim, pair_dim),
        )
        self.alpha_s = nn.Parameter(torch.tensor(float(alpha_s)), requires_grad=False)
        self.alpha_z = nn.Parameter(torch.tensor(float(alpha_z)), requires_grad=False)
        self.register_buffer("rbf_centers", torch.linspace(0.0, float(rbf_max), n_rbf), persistent=True)
        spacing = float(rbf_max) / max(n_rbf - 1, 1)
        self.rbf_gamma = 1.0 / max(spacing * spacing, 1.0e-6)

    @staticmethod
    def _segment_softmax(scores: torch.Tensor, index: torch.Tensor, n_token: int, valid: torch.Tensor) -> torch.Tensor:
        scores = scores.masked_fill(~valid, -1.0e4)
        maxima = scores.new_full((n_token,), -torch.inf)
        maxima.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
        weights = torch.exp(scores - maxima[index]) * valid.to(scores.dtype)
        denominator = weights.new_zeros((n_token,))
        denominator.index_add_(0, index, weights)
        return weights / denominator[index].clamp_min(1.0e-8)

    def _pool(self, atom_hidden: torch.Tensor, atom_to_token: torch.Tensor, atom_mask: torch.Tensor, n_token: int):
        h_atom = self.atom_projector(atom_hidden)
        scores = self.attention_score(h_atom).squeeze(-1)
        weights = self._segment_softmax(scores, atom_to_token, n_token, atom_mask)
        pooled = h_atom.new_zeros((n_token, h_atom.shape[-1]))
        pooled.index_add_(0, atom_to_token, h_atom * weights.to(h_atom.dtype).unsqueeze(-1))
        return h_atom, weights, pooled

    def single_only(self, atom_hidden: torch.Tensor, atom_to_token: torch.Tensor, atom_mask: torch.Tensor, n_token: int) -> torch.Tensor:
        _, _, pooled = self._pool(atom_hidden, atom_to_token, atom_mask, n_token)
        return self.single_mlp(pooled)

    def forward(
        self,
        atom_hidden: torch.Tensor,
        atom_to_token: torch.Tensor,
        coordinates: torch.Tensor,
        atom_mask: torch.Tensor,
        n_token: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, weights, pooled = self._pool(atom_hidden, atom_to_token, atom_mask, n_token)
        single = self.single_mlp(pooled)
        xyz_token = coordinates.new_zeros((n_token, 3))
        xyz_token.index_add_(0, atom_to_token, coordinates * weights.to(coordinates.dtype).unsqueeze(-1))
        node = self.pair_node(pooled)
        rows = []
        for start in range(0, n_token, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, n_token)
            distance = torch.cdist(xyz_token[start:stop].float(), xyz_token.float()).to(node.dtype)
            rbf = torch.exp(
                -self.rbf_gamma * (distance.unsqueeze(-1) - self.rbf_centers.to(distance.dtype)) ** 2
            )
            left = node[start:stop, None, :].expand(-1, n_token, -1)
            right = node[None, :, :].expand(stop - start, -1, -1)
            rows.append(self.pair_mlp(torch.cat((left, right, rbf), dim=-1)))
        pair = torch.cat(rows, dim=0)
        return single, pair
