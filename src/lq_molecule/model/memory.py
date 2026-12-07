"""Spatial-temporal structural memory and six-frame history readers."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .time_embedding import history_features


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        res = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :].bool(), dropout_p=0.0)
        return self.out(res.transpose(1, 2).reshape(b, n, c))


@dataclass(frozen=True)
class MemoryContext:
    reference: torch.Tensor
    history: torch.Tensor
    lags: torch.Tensor
    history_valid: torch.Tensor
    token_valid: torch.Tensor
    horizons: torch.Tensor
    stride: torch.Tensor
    reference_age: torch.Tensor
    scale: torch.Tensor
    diagnostics_enabled: bool = False


class MemoryReader(nn.Module):
    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.reference_age_embedding = nn.Linear(1, width)
        self.ref_norm = nn.LayerNorm(width)
        self.spatial_norm = nn.LayerNorm(2 * width)
        self.spatial = MultiHeadSelfAttention(2 * width)
        self.spatial_ff = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 2 * width)
        )
        self.spatial_out = nn.Linear(width, 768)
        self.history_time_embedding = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.physical_target_embedding = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.query_history_gap = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 4))
        self.temporal_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.temporal_out_inner = nn.Linear(width, width)
        self.temporal_ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )
        self.temporal_out = nn.Linear(width, 768)

    def forward(self, a: torch.Tensor, ctx: MemoryContext) -> torch.Tensor:
        f, s_cnt, n, _ = a.shape
        with torch.autocast(device_type=a.device.type, enabled=False):
            base = a.float()
            q = self.query(base)
            ref = self.ref_norm(ctx.reference.float()) + self.reference_age_embedding(
                torch.log1p(ctx.reference_age.float().clamp_min(0.0)).reshape(1)
            )
            x = torch.cat((q, ref[None, None].expand(f, s_cnt, -1, -1)), dim=-1).reshape(f * s_cnt, n, 192)
            x = x + self.spatial(self.spatial_norm(x), ctx.token_valid[None].expand(f * s_cnt, -1))
            x = x + self.spatial_ff(x)
            rs = self.spatial_out(x[..., :96].reshape(f, s_cnt, n, 96))

            phys_dt = ((ctx.horizons[-1] - ctx.horizons[0]).float() / max(1, len(ctx.horizons) - 1)).clamp_min(0.04).reshape_as(ctx.stride)
            safe_lags = torch.where(ctx.history_valid, ctx.lags.float(), torch.zeros_like(ctx.lags.float()))
            history_time_emb = self.history_time_embedding(history_features(safe_lags, phys_dt))
            vf = ctx.history_valid.float()[:, None, None]
            h = (ctx.history.float() + history_time_emb[:, None]) * vf
            target_horizon_emb = self.physical_target_embedding(history_features(ctx.horizons.float(), phys_dt))
            query = q + target_horizon_emb[:, None, None]

            x_t = torch.cat((h[:, None].expand(-1, s_cnt, -1, -1), query), dim=0).permute(1, 2, 0, 3).reshape(s_cnt * n, 6 + f, 96)
            t = torch.cat((-safe_lags, ctx.horizons.float())).float()
            gap = (t[:, None] - t[None, :]).abs()
            bias = self.query_history_gap(history_features(gap, phys_dt)).permute(2, 0, 1)[None]
            valid_cat = torch.cat((ctx.history_valid.bool(), torch.ones(f, dtype=torch.bool, device=a.device)))
            bias = bias.masked_fill(~valid_cat[None, None, None, :], float("-inf"))

            qt, kt, vt = self.qkv(self.temporal_norm(x_t)).reshape(s_cnt * n, 6 + f, 3, 4, 24).permute(2, 0, 3, 1, 4).unbind(0)
            attended = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=bias, dropout_p=0.0)
            x_t = x_t + self.temporal_out_inner(attended.transpose(1, 2).reshape(s_cnt * n, 6 + f, 96))
            x_t = x_t + self.temporal_ff(x_t)
            has_hist = float(bool(ctx.history_valid.any()))
            rt = self.temporal_out(x_t.reshape(s_cnt, n, 6 + f, 96).permute(2, 0, 1, 3)[6:]) * has_hist

            return (base + (rs + rt) * ctx.token_valid.float()[None, None, :, None]).to(a.dtype)


class PhysicalMemory(nn.Module):
    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.width = width
        self.encode = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, width), nn.SiLU())
        self.single_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 384))
        self.pair_out = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, 128))
        self.blocks = nn.ModuleDict({str(i): MemoryReader(width=width) for i in (0, 8, 16, 24)})

    def pool(self, h: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encode(h)
        out = x.new_zeros(n, self.width)
        out.index_add_(0, idx, x * mask[:, None])
        counts = x.new_zeros(n)
        counts.index_add_(0, idx, mask.to(x.dtype))
        return out / counts[:, None].clamp_min(1), counts > 0

    @staticmethod
    def centres(x: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor, n: int) -> torch.Tensor:
        out = x.new_zeros(n, 3)
        out.index_add_(0, idx, x * mask[:, None])
        counts = x.new_zeros(n)
        counts.index_add_(0, idx, mask.to(x.dtype))
        return out / counts[:, None].clamp_min(1)

    @staticmethod
    def pair_features(
        now: torch.Tensor,
        ref: torch.Tensor,
        hist: list[torch.Tensor],
        valid: torch.Tensor,
        lags: torch.Tensor,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        d = torch.cdist(now[start:stop].float(), now.float())
        r = torch.cdist(ref[start:stop].float(), ref.float())
        hd = torch.stack([torch.cdist(x[start:stop].float(), x.float()) for x in hist])
        w = valid[:, None, None].float()
        count = w.sum(0)
        delta = (hd - d) * w
        mean = delta.sum(0) / count.clamp_min(1)
        variance = ((delta - mean).square() * w).sum(0) / count.clamp_min(1)
        std = torch.sqrt(variance + 1e-8) * (count > 0)
        ix = torch.where(valid, lags, torch.full_like(lags, float("inf"))).argmin()
        nearest = delta[ix] * valid.any()
        return torch.stack(
            (torch.log1p(d), torch.log1p(r), (d - r) / 10.0, mean / 10.0, std / 10.0, nearest / 10.0, valid.float().mean().expand_as(d)),
            dim=-1,
        )

    def pair_residual(
        self,
        now: torch.Tensor,
        ref: torch.Tensor,
        hist: list[torch.Tensor],
        valid: torch.Tensor,
        lags: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> torch.Tensor:
        n = len(now)
        rows = []
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            feats = self.pair_features(now, ref, hist, valid, lags, start, stop)
            val = self.pair_out(feats)
            rows.append(val * (token_valid[start:stop, None] & token_valid[None, :])[..., None])
        return torch.cat(rows)


class SixHistorySingleReader(nn.Module):
    def __init__(self, width: int = 384) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.history_time_embedding = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, width))
        self.target_embedding = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, width))
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.g_single = nn.Parameter(torch.empty(()))

    def forward(
        self,
        current: torch.Tensor,
        history: torch.Tensor,
        lags: torch.Tensor,
        valid: torch.Tensor,
        stride: torch.Tensor,
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(valid.any()):
            return current
        order = torch.argsort(torch.where(valid, lags, torch.full_like(lags, float("inf"))))
        lags = lags[order]
        valid = valid[order]
        history = history[order]
        h_tens = history * valid.to(history.dtype)[:, None, None]
        safe_lags = torch.where(valid, lags, torch.zeros_like(lags))
        true_fut_h = horizons.float().clamp_min(0.0)
        phys_dt = (true_fut_h[-1] / max(1, int(true_fut_h.numel()))).clamp_min(0.04).reshape_as(stride)
        time_emb = self.history_time_embedding(history_features(safe_lags, phys_dt))
        kv = self.norm(h_tens + time_emb[:, None]).transpose(0, 1)
        tf = torch.stack((torch.log1p(true_fut_h).mean(), torch.log1p(true_fut_h / phys_dt).mean())).float()
        target_emb = self.target_embedding(tf)
        query = self.norm(current + target_emb).unsqueeze(1)
        key_padding_mask = (~valid)[None].expand(len(current), -1)
        attended, _ = self.attention(query, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        return current + self.g_single * self.output(attended[:, 0])
