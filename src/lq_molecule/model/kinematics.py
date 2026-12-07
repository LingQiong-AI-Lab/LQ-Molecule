"""Local-frame translational velocity, internal angular spin, acceleration, and pairwise rate adapter."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

import protenix.model.generator as _gen_mod


def _build_token_atom_table(idx: torch.Tensor, mask: torch.Tensor, n_tok: int):
    idx_cpu = idx.detach().cpu().long()
    mask_cpu = mask.detach().cpu().bool()
    valid_pos = torch.nonzero(mask_cpu, as_tuple=False).squeeze(-1)
    valid_tok = idx_cpu[valid_pos]
    order = torch.argsort(valid_tok, stable=True)
    sorted_pos = valid_pos[order]

    counts = torch.bincount(valid_tok[order], minlength=n_tok)
    m_max = int(min(32, max(3, int(counts.max().item()) if counts.numel() > 0 else 3)))
    table_idx = torch.zeros((n_tok, m_max), dtype=torch.long)
    table_mask = torch.zeros((n_tok, m_max), dtype=torch.bool)

    offsets = torch.zeros(n_tok + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(counts, dim=0)
    for t in range(n_tok):
        c = int(counts[t].item())
        if c > 0:
            take = min(c, m_max)
            s0 = int(offsets[t].item())
            table_idx[t, :take] = sorted_pos[s0 : s0 + take]
            table_mask[t, :take] = True

    dev = idx.device
    return table_idx.to(dev), table_mask.to(dev), counts.to(dev)


def _orthonormal_frame(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
    u1 = p1 - p0
    n1 = u1.norm(dim=-1, keepdim=True)
    fallback_e1 = torch.zeros_like(u1)
    fallback_e1[..., 0] = 1.0
    e1 = torch.where(n1 > 1e-5, u1 / n1.clamp_min(1e-5), fallback_e1)

    u2 = p2 - p0
    u2_orth = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
    n2 = u2_orth.norm(dim=-1, keepdim=True)
    alt = torch.zeros_like(e1)
    alt[..., 1] = 1.0
    alt2 = torch.zeros_like(e1)
    alt2[..., 2] = 1.0
    alt_pick = torch.where(e1[..., 1:2].abs() < 0.9, alt, alt2)
    alt_orth = F.normalize(alt_pick - (alt_pick * e1).sum(dim=-1, keepdim=True) * e1, dim=-1, eps=1e-6)
    e2 = torch.where(n2 > 1e-5, u2_orth / n2.clamp_min(1e-5), alt_orth)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1)


class KinematicHistoryAdapter(nn.Module):
    """Equivariant signed velocity, sub-token angular spin, and pairwise contact rate conditioning."""

    def __init__(self) -> None:
        super().__init__()
        self.slot_kin_mlp = nn.Sequential(
            nn.LayerNorm(16),
            nn.Linear(16, 64),
            nn.SiLU(),
            nn.Linear(64, 96),
        )
        self.single_kin_mlp = nn.Sequential(
            nn.LayerNorm(20),
            nn.Linear(20, 96),
            nn.SiLU(),
            nn.Linear(96, 384),
        )
        self.pair_kin_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.SiLU(),
            nn.Linear(64, 128),
        )

    @staticmethod
    def _compress_rate(x: torch.Tensor, scale: float = 2.5) -> torch.Tensor:
        return torch.asinh(x / scale)

    def compute_kinematics(
        self,
        cur_xyz: torch.Tensor,
        ref_xyz: torch.Tensor,
        hist_xyz: torch.Tensor,
        valid: torch.Tensor,
        lags: torch.Tensor,
        ref_age: torch.Tensor,
        idx: torch.Tensor,
        mask: torch.Tensor,
        n_tok: int,
        tok_valid: torch.Tensor,
    ) -> dict:
        with torch.autocast(device_type=cur_xyz.device.type, enabled=False):
            cur = cur_xyz.float()
            atom_w = mask.float()
            tab_idx, tab_mask, counts = _build_token_atom_table(idx, mask, n_tok)
            tm_f = tab_mask.float()
            denom_tok = tm_f.sum(dim=1, keepdim=True).clamp_min(1.0)

            def tok_gather_and_centres(xyz_frame: torch.Tensor):
                pts = xyz_frame[tab_idx] * tm_f[:, :, None]
                c = pts.sum(dim=1) / denom_tok
                rel = (pts - c[:, None, :]) * tm_f[:, :, None]
                return pts, c, rel

            cur_pts, cur_c, cur_rel = tok_gather_and_centres(cur)

            d_cc = torch.cdist(cur_c, cur_c)
            eye_inf = torch.eye(n_tok, device=cur.device, dtype=torch.bool) | (~tok_valid[None, :])
            d_cc_masked = d_cc.masked_fill(eye_inf, 1e6)
            if n_tok >= 3:
                nn2 = torch.topk(d_cc_masked, k=2, dim=-1, largest=False).indices
                nn_p1 = cur_c[nn2[:, 0]]
                nn_p2 = cur_c[nn2[:, 1]]
            else:
                nn_p1 = cur_c + torch.tensor([1.0, 0.0, 0.0], device=cur.device)
                nn_p2 = cur_c + torch.tensor([0.0, 1.0, 0.0], device=cur.device)

            has3 = (counts >= 3)[:, None]
            p0 = torch.where(has3, cur_pts[:, 0], cur_c)
            p1 = torch.where(has3, cur_pts[:, 1], nn_p1)
            p2 = torch.where(has3, cur_pts[:, 2], nn_p2)
            r_loc = _orthonormal_frame(p0, p1, p2)

            with torch.no_grad():
                ref_is_same = float(ref_age.detach().abs().item()) < 1e-8
                if ref_is_same:
                    ref_aligned = cur
                else:
                    ref_aligned = _gen_mod.weighted_rigid_align(
                        x=ref_xyz.float().unsqueeze(0),
                        x_target=cur.unsqueeze(0),
                        atom_weight=atom_w.unsqueeze(0),
                        stop_gradient=True,
                    ).squeeze(0)
            _, ref_c, ref_rel = tok_gather_and_centres(ref_aligned)
            ref_disp_global = cur_c - ref_c
            ref_disp_loc = torch.einsum("nij,ni->nj", r_loc, ref_disp_global)
            ref_int_amp = torch.sqrt(
                ((cur_rel - ref_rel).square().sum(dim=-1) * tm_f).sum(dim=1) / denom_tok.squeeze(-1) + 1e-8
            )

            slot_feats = []
            hist_centres_aligned = []
            v_locs = []
            omega_locs = []
            int_speeds = []
            int_amps = []

            for k in range(6):
                vk = bool(valid[k].item())
                lk = float(lags[k].item()) if vk else 1.0
                safe_lk = max(lk, 0.02)
                if vk:
                    with torch.no_grad():
                        hk_aligned = _gen_mod.weighted_rigid_align(
                            x=hist_xyz[k].float().unsqueeze(0),
                            x_target=cur.unsqueeze(0),
                            atom_weight=atom_w.unsqueeze(0),
                            stop_gradient=True,
                        ).squeeze(0)
                    _, hk_c, hk_rel = tok_gather_and_centres(hk_aligned)
                    v_glob = (cur_c - hk_c) / safe_lk
                    v_loc = torch.einsum("nij,ni->nj", r_loc, v_glob)
                    du_rel = cur_rel - hk_rel
                    du_rate = du_rel / safe_lk
                    ang_num = torch.linalg.cross(cur_rel, du_rate, dim=-1).sum(dim=1)
                    inertia = (cur_rel.square().sum(dim=-1) * tm_f).sum(dim=1, keepdim=True) + 1.0
                    omega_glob = ang_num / inertia
                    omega_loc = torch.einsum("nij,ni->nj", r_loc, omega_glob)
                    int_amp = torch.sqrt((du_rel.square().sum(dim=-1) * tm_f).sum(dim=1) / denom_tok.squeeze(-1) + 1e-8)
                    int_spd = int_amp / safe_lk
                    disp_loc = torch.einsum("nij,ni->nj", r_loc, cur_c - hk_c)
                else:
                    hk_c = torch.zeros_like(cur_c)
                    v_loc = torch.zeros_like(cur_c)
                    omega_loc = torch.zeros_like(cur_c)
                    disp_loc = torch.zeros_like(cur_c)
                    int_amp = cur_c.new_zeros(n_tok)
                    int_spd = cur_c.new_zeros(n_tok)

                hist_centres_aligned.append(hk_c)
                v_locs.append(v_loc)
                omega_locs.append(omega_loc)
                int_speeds.append(int_spd)
                int_amps.append(int_amp)

                vc = self._compress_rate(v_loc, 2.5)
                v_norm = torch.log1p(v_loc.norm(dim=-1, keepdim=True))
                wc = self._compress_rate(omega_loc, 1.5)
                w_norm = torch.log1p(omega_loc.norm(dim=-1, keepdim=True))
                dc = self._compress_rate(disp_loc, 4.0)
                ia_f = torch.log1p(int_amp[:, None])
                is_f = torch.log1p(int_spd[:, None])
                llag = cur_c.new_full((n_tok, 1), math.log1p(lk) if vk else 0.0)
                inv_lag = cur_c.new_full((n_tok, 1), (1.0 / (1.0 + lk)) if vk else 0.0)
                vflag = cur_c.new_full((n_tok, 1), 1.0 if vk else 0.0)
                slot_f = torch.cat((vc, v_norm, wc, w_norm, dc, ia_f, is_f, llag, inv_lag, vflag), dim=-1)
                slot_feats.append(slot_f * (1.0 if vk else 0.0))

            slot_feats_t = torch.stack(slot_feats, dim=0)
            v_stack = torch.stack(v_locs, dim=0)
            w_stack = torch.stack(omega_locs, dim=0)
            is_stack = torch.stack(int_speeds, dim=0)
            ia_stack = torch.stack(int_amps, dim=0)

            vf = valid.float()
            safe_lags = torch.where(valid, lags.float().clamp_min(0.02), torch.ones_like(lags.float()))
            inv_w = vf / safe_lags
            w_sum = inv_w.sum().clamp_min(1e-6)
            v_mean = (v_stack * inv_w[:, None, None]).sum(dim=0) / w_sum
            w_mean = (w_stack * inv_w[:, None, None]).sum(dim=0) / w_sum
            is_mean = (is_stack * inv_w[:, None]).sum(dim=0) / w_sum
            ia_mean = (ia_stack * vf[:, None]).sum(dim=0) / vf.sum().clamp_min(1.0)

            n_val = int(valid.sum().item())
            if n_val >= 2:
                val_indices = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                k0, k1 = int(val_indices[0].item()), int(val_indices[1].item())
                dt_acc = max(0.02, 0.5 * float((lags[k1] - lags[k0]).abs().item() + lags[k0].item()))
                acc_loc = (v_stack[k0] - v_stack[k1]) / dt_acc
            else:
                k0 = int(torch.nonzero(valid, as_tuple=False)[0].item()) if n_val == 1 else 0
                acc_loc = torch.zeros_like(v_mean)

            min_lag_val = float(lags[k0].item()) if n_val >= 1 else 0.0
            summary_20 = torch.cat(
                (
                    self._compress_rate(v_mean, 2.5),
                    torch.log1p(v_mean.norm(dim=-1, keepdim=True)),
                    self._compress_rate(w_mean, 1.5),
                    torch.log1p(w_mean.norm(dim=-1, keepdim=True)),
                    torch.log1p(is_mean[:, None]),
                    torch.log1p(ia_mean[:, None]),
                    self._compress_rate(acc_loc, 2.5),
                    self._compress_rate(ref_disp_loc, 4.0),
                    torch.log1p(ref_int_amp[:, None]),
                    cur_c.new_full((n_tok, 1), math.log1p(min_lag_val)),
                    cur_c.new_full((n_tok, 1), float(n_val) / 6.0),
                    cur_c.new_full((n_tok, 1), 1.0 if n_val == 0 else 0.0),
                ),
                dim=-1,
            )

            return dict(
                cur_c=cur_c,
                hist_c=torch.stack(hist_centres_aligned, dim=0),
                slot_feats_16=slot_feats_t,
                summary_20=summary_20,
                n_val=n_val,
            )

    def forward_conditioning(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        refm: torch.Tensor,
        hm: torch.Tensor,
        hs: torch.Tensor,
        cur_single: torch.Tensor,
        cur_xyz: torch.Tensor,
        ref_xyz: torch.Tensor,
        hist_xyz: torch.Tensor,
        valid: torch.Tensor,
        lags: torch.Tensor,
        ref_age: torch.Tensor,
        idx: torch.Tensor,
        mask: torch.Tensor,
        tok_valid: torch.Tensor,
    ):
        n_tok = int(s.shape[0])
        with torch.autocast(device_type=s.device.type, enabled=False):
            kin = self.compute_kinematics(
                cur_xyz=cur_xyz,
                ref_xyz=ref_xyz,
                hist_xyz=hist_xyz,
                valid=valid,
                lags=lags,
                ref_age=ref_age,
                idx=idx,
                mask=mask,
                n_tok=n_tok,
                tok_valid=tok_valid,
            )
            tv = tok_valid.float()[:, None]
            vf = valid.float()[:, None, None]

            hm_kin_delta = self.slot_kin_mlp(kin["slot_feats_16"]) * vf * tv[None, :, :]
            hm_out = hm.float() + hm_kin_delta
            s_delta = self.single_kin_mlp(kin["summary_20"]) * tv

            cur_c = kin["cur_c"]
            hist_c = kin["hist_c"]
            safe_lags = torch.where(valid, lags.float().clamp_min(0.02), torch.ones_like(lags.float()))
            inv_w = valid.float() / safe_lags
            w_sum = inv_w.sum().clamp_min(1e-6)
            n_val = kin["n_val"]
            val_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1) if n_val > 0 else None

            z_rows = []
            for start in range(0, n_tok, 64):
                stop = min(start + 64, n_tok)
                d_now = torch.cdist(cur_c[start:stop], cur_c)
                hd = torch.stack([torch.cdist(hist_c[k, start:stop], hist_c[k]) for k in range(6)], dim=0)
                d_rates = (d_now[None] - hd) / safe_lags[:, None, None] * valid.float()[:, None, None]
                d_dot_mean = (d_rates * inv_w[:, None, None]).sum(dim=0) / w_sum
                if n_val >= 1:
                    k0 = int(val_idx[0].item())
                    d_dot_near = d_rates[k0]
                else:
                    d_dot_near = torch.zeros_like(d_now)
                if n_val >= 2:
                    k0, k1 = int(val_idx[0].item()), int(val_idx[1].item())
                    dt_a = max(0.02, 0.5 * float((lags[k1] - lags[k0]).abs().item() + lags[k0].item()))
                    d_ddot = (d_rates[k0] - d_rates[k1]) / dt_a
                else:
                    d_ddot = torch.zeros_like(d_now)

                contact_w = torch.sigmoid((8.5 - d_now) / 1.5)
                p_feats = torch.stack(
                    (
                        self._compress_rate(d_dot_mean, 1.5),
                        self._compress_rate(d_dot_near, 1.5),
                        self._compress_rate(d_ddot, 1.5),
                        self._compress_rate(d_dot_near * contact_w, 1.0),
                        contact_w * (1.0 if n_val > 0 else 0.0),
                        d_now.new_full(d_now.shape, float(n_val) / 6.0),
                    ),
                    dim=-1,
                )
                pair_mask = (tok_valid[start:stop, None] & tok_valid[None, :]).float()[..., None]
                z_rows.append(self.pair_kin_mlp(p_feats) * pair_mask)
            z_delta = torch.cat(z_rows, dim=0)

            return (
                (s.float() + s_delta).to(s.dtype),
                (z.float() + z_delta).to(z.dtype),
                refm,
                hm_out.to(hm.dtype),
                hs,
            )
