"""Deterministic SE(3)-equivariant atom-level structural encoder."""
from __future__ import annotations

import torch
from torch import nn

from .graph import construct_edges
from .torchmd_et import TorchMD_VQ_ET

CANONICAL_BLOCKS = [
    "GLY", "ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "TYR", "ASP", "HIS",
    "ASN", "GLU", "LYS", "GLN", "MET", "ARG", "SER", "THR", "CYS", "PRO",
]
TOKEN_RESIDUES = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]


class EquivariantAtomEncoder(nn.Module):
    """Encodes all-atom 3D coordinates and covalent graph into per-atom scalar representations."""

    def __init__(
        self,
        hidden_channels: int = 256,
        extra_channels: int = 0,
        num_layers: int = 2,
        num_rbf: int = 32,
        num_heads: int = 8,
        cutoff_lower: float = 0.0,
        cutoff_upper: float = 10.0,
        cutoff_H: float = 3.5,
        k_neighbors: int = 32,
        max_z: int = 118,
        max_b: int = 138,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_channels)
        self.cutoff_lower = float(cutoff_lower)
        self.cutoff_upper = float(cutoff_upper)
        self.cutoff_H = float(cutoff_H)
        self.k_neighbors = int(k_neighbors)

        self.encoder = TorchMD_VQ_ET(
            hidden_channels=hidden_channels,
            extra_channels=extra_channels,
            num_layers=num_layers,
            num_rbf=num_rbf,
            trainable_rbf=True,
            num_heads=num_heads,
            cutoff_lower=cutoff_lower,
            cutoff_upper=cutoff_upper,
            max_z=max_z,
            max_b=max_b,
            cross_attn=False,
        )
        lookup = torch.full((32,), -1, dtype=torch.long)
        for idx, name in enumerate(TOKEN_RESIDUES):
            lookup[idx] = 118 + CANONICAL_BLOCKS.index(name)
        self.register_buffer("residue_block_lookup", lookup, persistent=False)

    @staticmethod
    def _squeeze_one(x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(0) if x.ndim > 1 and x.shape[0] == 1 else x

    def _assign_block_types(
        self, atype: torch.Tensor, atom_to_token: torch.Tensor, restype: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if atom_to_token.numel() and (
            int(atom_to_token.min()) < 0 or int(atom_to_token.max()) >= restype.shape[0]
        ):
            raise ValueError("atom_to_token_idx is outside token restype range")
        token_block = self.residue_block_lookup[restype.clamp_max(31)]
        atom_block = token_block[atom_to_token]
        is_protein_atom = atom_block >= 0
        btype = atype.clone()
        btype[is_protein_atom] = atom_block[is_protein_atom]
        return btype, is_protein_atom

    def forward_coordinates(
        self,
        features: dict[str, torch.Tensor],
        coordinates: torch.Tensor,
        coordinate_mask: torch.Tensor,
    ) -> torch.Tensor:
        self.encoder.eval()
        x = self._squeeze_one(coordinates).float()
        atom_to_token = self._squeeze_one(features["atom_to_token_idx"]).long()
        atype = self._squeeze_one(features["ref_element"]).argmax(-1).long()
        restype = self._squeeze_one(features["restype"]).argmax(-1).long()
        btype, is_protein_atom = self._assign_block_types(atype, atom_to_token, restype)

        bond_mask = self._squeeze_one(features["bond_mask"]).bool()
        bond_index = bond_mask.nonzero(as_tuple=False).T.contiguous()
        if bond_index.numel():
            bond_index = bond_index[:, bond_index[0] != bond_index[1]]
        if not bond_index.numel():
            bond_index = torch.zeros((2, 1), dtype=torch.long, device=x.device)

        batch_id = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        edge_mask = (~is_protein_atom).long()
        with torch.no_grad():
            edge_index, edge_weight, edge_vec, bond_type = construct_edges(
                Z=atype,
                X=x,
                bid=batch_id,
                mask=edge_mask,
                bond_index=bond_index,
                cutoff_lower=self.cutoff_lower,
                cutoff_upper=self.cutoff_upper,
                cutoff_H=self.cutoff_H,
                k_neighbors=self.k_neighbors,
            )
            hidden, _, _, _, _ = self.encoder(
                z=atype,
                b=btype,
                pos=x,
                batch=batch_id,
                edge_index=edge_index,
                edge_weight_t=edge_weight,
                edge_vec_t=edge_vec,
                bond_type=bond_type,
                initial_vec=None,
            )
        return hidden
