"""Hierarchical 6-slot fast-slow memory pool, horizon slot gate, and micro-lag cold-start conditioning."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn

MICRO_LAGS_NS: tuple[float, ...] = (0.02, 0.04, 0.08, 0.16, 0.32, 0.48)


def compute_fast_slow_lags(
    available_span_frames: int,
    hist_stride: int = 1,
    max_slow_span_frames: int = 440,
    n_slots: int = 6,
) -> list[int]:
    """Computes strictly increasing positive integer frame lags (up to `n_slots=6`)."""
    assert hist_stride >= 1 and n_slots == 6
    if available_span_frames <= 0:
        return []
    if available_span_frames <= n_slots:
        return list(range(1, available_span_frames + 1))

    s = int(hist_stride)
    m_cap = min(int(available_span_frames), max(24 * s, int(max_slow_span_frames)))
    fast_targets = [1 * s, 2 * s, 4 * s]
    anchor_mid = 8 * s
    if m_cap <= 24 * s:
        slow_mid = int(round(16 * s * (m_cap / float(24 * s))))
        raw_targets = fast_targets + [anchor_mid, slow_mid, m_cap]
    else:
        slow_mid = int(round(16.0 * s * math.sqrt(m_cap / float(24.0 * s))))
        raw_targets = fast_targets + [anchor_mid, slow_mid, m_cap]

    chosen: list[int] = []
    for idx, tgt in enumerate(raw_targets):
        lo_bound = (chosen[-1] + 1) if chosen else 1
        rem_needed = (n_slots - 1) - idx
        hi_bound = int(available_span_frames) - rem_needed
        if lo_bound > hi_bound:
            break
        clamped = max(lo_bound, min(hi_bound, int(tgt)))
        chosen.append(clamped)
    return chosen


def build_fast_slow_history_tensors(
    all_frames_xyz: Sequence[torch.Tensor] | torch.Tensor,
    all_times_ns: Sequence[float] | torch.Tensor,
    current_index: int,
    hist_stride: int = 1,
    max_slow_span_frames: int = 440,
    frame_valid_mask: Sequence[bool] | None = None,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Builds `core_history_*` tensors (`[1, 6, ...]`) at `current_index` using fast-slow lags."""
    cur = all_frames_xyz[current_index]
    dev = device or cur.device
    dtype_xyz = cur.dtype
    lags = compute_fast_slow_lags(
        available_span_frames=current_index,
        hist_stride=hist_stride,
        max_slow_span_frames=max_slow_span_frames,
        n_slots=6,
    )

    hist_xyz = []
    hist_times = []
    hist_valid = []
    hist_fids = []

    for slot_i in range(6):
        if slot_i < len(lags):
            h_idx = current_index - int(lags[slot_i])
            is_ok = (0 <= h_idx < current_index) and (
                True if frame_valid_mask is None else bool(frame_valid_mask[h_idx])
            )
            if is_ok:
                f_xyz = all_frames_xyz[h_idx].to(device=dev, dtype=dtype_xyz)
                t_val = float(all_times_ns[h_idx].item() if torch.is_tensor(all_times_ns[h_idx]) else all_times_ns[h_idx])
                hist_xyz.append(f_xyz.clone())
                hist_times.append(t_val)
                hist_valid.append(True)
                hist_fids.append(int(h_idx))
                continue
        hist_xyz.append(torch.zeros_like(cur, device=dev, dtype=dtype_xyz))
        hist_times.append(0.0)
        hist_valid.append(False)
        hist_fids.append(-1)

    return dict(
        core_history_xyz=torch.stack(hist_xyz, dim=0).unsqueeze(0),
        core_history_time_ns=torch.tensor([hist_times], dtype=torch.float64, device=dev),
        core_history_valid=torch.tensor([hist_valid], dtype=torch.bool, device=dev),
        core_history_frame_id=torch.tensor([hist_fids], dtype=torch.long, device=dev),
    )


def apply_micro_lag_coldstart(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Zero-overhead micro-lag static self-conditioning when no observed history frames are present."""
    if bool(cond["core_history_valid"].any()):
        return cond
    cur_now = cond["core_current_xyz"]
    dev = cur_now.device
    t_now = float(cond["core_current_time_ns"][0].item())
    cur_fid = int(cond["core_current_frame_id"][0].item()) if "core_current_frame_id" in cond else 0
    out = dict(cond)
    out.update(
        core_history_xyz=cur_now.repeat(1, 6, 1, 1),
        core_history_frame_id=torch.full((1, 6), cur_fid, dtype=torch.long, device=dev),
        core_history_valid=torch.ones((1, 6), dtype=torch.bool, device=dev),
        core_history_time_ns=torch.tensor([[t_now - lag for lag in MICRO_LAGS_NS]], dtype=torch.float64, device=dev),
        core_history_dt_ns=torch.tensor([0.02], dtype=torch.float64, device=dev),
    )
    return out


def apply_fast_slow_history(state, features: dict, cond: dict, max_slow_span_frames: int) -> dict:
    """Replace the fixed short history when this rollout has a longer frame span."""
    cur_idx = int(cond["core_current_frame_id"][0].item())
    origin = int(state.origin)
    if "core_prefix_frame_ids" in features and features["core_prefix_frame_ids"].numel() > 0:
        min_fid = int(features["core_prefix_frame_ids"].min().item())
    else:
        min_fid = origin
    avail_span = cur_idx - min_fid
    if avail_span <= 24 or not bool(cond["core_history_valid"].any()):
        return cond

    frame_table: dict[int, torch.Tensor] = {}
    if "core_prefix_frame_ids" in features and "core_prefix_xyz" in features:
        for fid, p_xyz in zip(features["core_prefix_frame_ids"].tolist(), features["core_prefix_xyz"]):
            frame_table[int(fid)] = p_xyz
    outputs = state.outputs
    if outputs is not None:
        for offset_i, out_xyz in enumerate(outputs):
            frame_table[origin + offset_i] = out_xyz
    if cur_idx not in frame_table:
        return cond

    origin_time = state.origin_time
    step_dt = state.dt
    dev = cond["core_current_xyz"].device
    cur_xyz = cond["core_current_xyz"][0]
    dtype_xyz = cur_xyz.dtype
    lags = compute_fast_slow_lags(
        available_span_frames=avail_span,
        hist_stride=1,
        max_slow_span_frames=max_slow_span_frames,
        n_slots=6,
    )
    hist_xyz, hist_times, hist_valid, hist_fids = [], [], [], []
    for slot_i in range(6):
        if slot_i < len(lags):
            h_fid = cur_idx - int(lags[slot_i])
            if h_fid in frame_table:
                hist_xyz.append(frame_table[h_fid].to(device=dev, dtype=dtype_xyz).clone())
                hist_times.append(origin_time + float(h_fid - origin) * step_dt)
                hist_valid.append(True)
                hist_fids.append(int(h_fid))
                continue
        hist_xyz.append(torch.zeros_like(cur_xyz, device=dev, dtype=dtype_xyz))
        hist_times.append(0.0)
        hist_valid.append(False)
        hist_fids.append(-1)

    cond = dict(cond)
    cond.update(
        core_history_xyz=torch.stack(hist_xyz, dim=0).unsqueeze(0),
        core_history_time_ns=torch.tensor([hist_times], dtype=torch.float64, device=dev),
        core_history_valid=torch.tensor([hist_valid], dtype=torch.bool, device=dev),
        core_history_frame_id=torch.tensor([hist_fids], dtype=torch.long, device=dev),
    )
    return cond


def install_fast_slow_rollout_hook(state, dt_ns: float, max_slow_span_frames: int = 440):
    """Enable adaptive history for one rollout. The cadence comes from the state."""
    state.adaptive_history_span = int(max_slow_span_frames)
    return state


class FastSlowHorizonGate(nn.Module):
    """Log-lag and horizon-aware 6-slot memory weighting adapter."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(hidden_dim, 1)
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        cur_time_ns: torch.Tensor,
        hist_time_ns: torch.Tensor,
        hist_valid: torch.Tensor,
        target_horizons_ns: torch.Tensor,
    ) -> torch.Tensor:
        lags = torch.clamp(cur_time_ns[:, None] - hist_time_ns, min=1e-4).float()
        fut = torch.clamp(target_horizons_ns, min=1e-4).float()
        log_lag = torch.log1p(lags)[:, None, :].expand(-1, fut.shape[1], -1)
        log_fut = torch.log1p(fut)[:, :, None].expand(-1, -1, lags.shape[1])
        ratio = log_lag - log_fut
        is_slow_slot = torch.tensor(
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0], device=lags.device, dtype=torch.float32
        )[None, None, :].expand_as(log_lag)

        feat = torch.stack([log_lag * 0.2, log_fut * 0.2, ratio * 0.2, is_slow_slot], dim=-1)
        delta = torch.tanh(self.out_proj(self.mlp(feat)).squeeze(-1))
        scale = 1.0 + torch.tanh(self.residual_gate) * delta
        return torch.where(hist_valid[:, None, :], scale, torch.zeros_like(scale))

    def modulate_reader_output(self, a_in: torch.Tensor, a_out: torch.Tensor, ctx) -> torch.Tensor:
        valid = ctx.history_valid.unsqueeze(0)
        cur_t = torch.zeros((1,), dtype=torch.float32, device=a_out.device)
        hist_t = (-ctx.lags.float()).unsqueeze(0)
        hor_t = ctx.horizons.float().unsqueeze(0)
        w_fs = self.forward(cur_t, hist_t, valid, hor_t)[0]
        vf = ctx.history_valid.float()[None, :]
        has_any = vf.max()
        denom = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_raw = (w_fs * vf).sum(dim=-1) / denom.squeeze(-1)
        m_f = 1.0 + has_any * (m_raw - 1.0)
        return a_out + (m_f[:, None, None, None].to(a_out.dtype) - 1.0) * (a_out - a_in)
