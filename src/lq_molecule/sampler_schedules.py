"""Autoregressive window rollout state, token-group thermal noise schedule, and guided diffusion sampler."""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import math
import random
from threading import RLock

import numpy as np
import torch

WINDOW_FRAMES = 21
FUTURE_WINDOW_FRAMES = 20


def seed_all(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch CPU/CUDA random number generators."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# Rollouts seed process-wide random generators. Keep release entry points
# serialized while they depend on those generators.
INFERENCE_LOCK = RLock()


def prepare_static_features(model, pack: dict, features: dict) -> dict:
    """Compute missing static features for this input and this model."""
    keys = ("s_inputs", "s", "z")
    if all(key in features for key in keys) and not pack.get("prepare_native_static", False):
        return features

    from protenix.model.protenix import Protenix

    device = features["core_current_xyz"].device
    with INFERENCE_LOCK, torch.no_grad(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        seed_all(101)
        values = Protenix.get_pairformer_output(
            model, features, N_cycle=10, inplace_safe=True, chunk_size=128
        )
    return {**features, **dict(zip(keys, values))}


class RolloutState:
    """Autoregressive window state compatible with transactional window snapshot, restore, and hold."""

    def __init__(
        self,
        features: dict[str, torch.Tensor],
        overlap_frames: int = 0,
        *,
        adaptive_history_span: int | None = None,
    ) -> None:
        self.adaptive_history_span = adaptive_history_span
        self.dt = float(features["core_target_dt_ns"][0])
        self.origin = int(features["core_current_frame_id"][0]) if "core_current_frame_id" in features else 0
        self.index = self.origin
        self.origin_time = float(features["core_current_time_ns"][0])
        self.reference = features["core_reference_xyz"].detach().clone()
        self.reference_time = features["core_reference_time_ns"].detach().clone()
        self.reference_id = (
            features["core_reference_frame_id"].detach().clone()
            if "core_reference_frame_id" in features
            else torch.tensor([0], device=self.reference.device, dtype=torch.long)
        )
        self.buffer: dict[int, torch.Tensor] = {self.origin: features["core_current_xyz"][0].detach().clone()}
        if "core_prefix_frame_ids" in features and "core_prefix_xyz" in features:
            for frame_id, xyz in zip(features["core_prefix_frame_ids"].tolist(), features["core_prefix_xyz"]):
                fid = int(frame_id)
                if fid < self.origin:
                    self.buffer[fid] = xyz.detach().clone()
        elif "core_history_frame_id" in features and "core_history_valid" in features:
            for fid, valid_b, xyz in zip(
                features["core_history_frame_id"][0].tolist(),
                features["core_history_valid"][0].tolist(),
                features["core_history_xyz"][0],
            ):
                if bool(valid_b) and 0 <= int(fid) < self.origin:
                    self.buffer[int(fid)] = xyz.detach().clone()
        self.mask = features["core_atom_mask"][0].detach()
        self.outputs: list[torch.Tensor] = [self.buffer[self.origin].clone()]
        self.trace: list[dict] = []
        self.overlap_k = int(overlap_frames)
        self.pending_tail: torch.Tensor | None = None

    def condition(self, base: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        offsets = (1, 2, 4, 8, 16, 24)
        f = {k: v for k, v in base.items() if k != "_core_context"}
        cur = self.buffer[self.index]
        device = cur.device
        now = self.origin_time + (self.index - self.origin) * self.dt
        ids = [self.index - k for k in offsets]
        valid = [i in self.buffer for i in ids]
        f.update(
            core_current_xyz=cur[None],
            core_current_time_ns=torch.tensor([now], device=device, dtype=torch.float64),
            core_current_frame_id=torch.tensor([self.index], device=device, dtype=torch.long),
            core_reference_xyz=self.reference,
            core_reference_time_ns=self.reference_time,
            core_reference_frame_id=self.reference_id,
            core_history_xyz=torch.stack(
                [self.buffer[i] if v else torch.zeros_like(cur) for i, v in zip(ids, valid)]
            )[None],
            core_history_frame_id=torch.tensor(
                [[i if v else -1 for i, v in zip(ids, valid)]], device=device, dtype=torch.long
            ),
            core_history_valid=torch.tensor([valid], device=device, dtype=torch.bool),
            core_history_time_ns=torch.tensor(
                [[now - k * self.dt if v else 0.0 for k, v in zip(offsets, valid)]],
                device=device,
                dtype=torch.float64,
            ),
            frame0_coordinate=cur,
            frame0_coordinate_mask=f["core_atom_mask"][0],
            time_interval=self.dt,
            _core_full_runtime_audit=(self.index == self.origin),
        )
        h = torch.arange(WINDOW_FRAMES, device=device, dtype=torch.float64)[None] * self.dt
        f.update(
            core_target_horizons_ns=h,
            core_target_times_ns=now + h,
            core_target_valid=torch.ones_like(h, dtype=torch.bool),
        )
        if self.adaptive_history_span is not None:
            from .model.fast_slow_memory import apply_fast_slow_history

            return apply_fast_slow_history(self, base, f, self.adaptive_history_span)
        return f

    def append(self, coordinates: torch.Tensor, take: int) -> None:
        from protenix.metrics.rmsd import align_pred_to_true

        if coordinates.ndim == 4:
            assert coordinates.shape[1] == 1
            coordinates = coordinates[:, 0]
        assert len(coordinates) == WINDOW_FRAMES and torch.isfinite(coordinates).all()

        cur = self.buffer[self.index]
        mask = self.mask.bool()
        weight = self.mask.float()
        _, rot, translate = align_pred_to_true(
            coordinates[0], cur, atom_mask=None, weight=weight, allowing_reflection=False
        )
        coordinates = torch.matmul(coordinates, rot.reshape(3, 3).transpose(0, 1)) + translate.reshape(1, 1, 3)
        delta = (coordinates[0] - cur).abs()
        err = delta[mask].max().item()
        assert err < 0.002, ("ANCHOR_RESTORATION_ERROR", err)
        coordinates = coordinates.clone()
        coordinates[0] = cur

        start = self.index
        for x in coordinates[1 : take + 1]:
            self.index += 1
            v = x.detach().clone()
            self.buffer[self.index] = v
            self.outputs.append(v)
        self.buffer = {i: x for i, x in self.buffer.items() if i >= self.index - 24}
        self.trace.append(
            dict(
                start_frame=start,
                end_frame=self.index,
                accepted_future_frames=take,
                anchor_max_error=err,
            )
        )

    def append_overlap(self, coordinates: torch.Tensor, target_out_frames: int, certify_batch_fn=None) -> None:
        rem_total = target_out_frames - len(self.outputs)
        assert rem_total > 0
        if self.overlap_k <= 0:
            self.append(coordinates, min(FUTURE_WINDOW_FRAMES, rem_total))
            return

        from protenix.metrics.rmsd import align_pred_to_true

        if coordinates.ndim == 4:
            assert coordinates.shape[1] == 1
            coordinates = coordinates[:, 0]
        assert len(coordinates) == WINDOW_FRAMES and torch.isfinite(coordinates).all()

        cur = self.buffer[self.index]
        mask = self.mask.bool()
        weight = self.mask.float()
        _, rot, translate = align_pred_to_true(
            coordinates[0], cur, atom_mask=None, weight=weight, allowing_reflection=False
        )
        coordinates = torch.matmul(coordinates, rot.reshape(3, 3).transpose(0, 1)) + translate.reshape(1, 1, 3)
        delta = (coordinates[0] - cur).abs()
        err = delta[mask].max().item()
        assert err < 0.002, ("ANCHOR_RESTORATION_ERROR", err)
        coordinates = coordinates.clone()
        coordinates[0] = cur

        start = self.index
        k_ov = self.overlap_k
        if self.pending_tail is not None:
            n_blend = min(k_ov, int(self.pending_tail.shape[0]), rem_total)
            prev_f = self.pending_tail[:n_blend]
            curr_f = coordinates[1 : n_blend + 1]
            alphas = torch.tensor(
                [0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(n_blend + 1))) for j in range(n_blend)],
                device=coordinates.device,
                dtype=coordinates.dtype,
            ).view(n_blend, 1, 1)
            blended = alphas * prev_f + (1.0 - alphas) * curr_f
            if certify_batch_fn is not None:
                blended = certify_batch_fn(blended)
            coordinates[1 : n_blend + 1] = blended
            self.pending_tail = None

        if rem_total <= FUTURE_WINDOW_FRAMES:
            commit_n = rem_total
            self.pending_tail = None
        else:
            commit_n = FUTURE_WINDOW_FRAMES - k_ov
            self.pending_tail = coordinates[1 + commit_n : WINDOW_FRAMES].detach().clone()

        for x in coordinates[1 : 1 + commit_n]:
            self.index += 1
            v = x.detach().clone()
            self.buffer[self.index] = v
            self.outputs.append(v)
        self.buffer = {i: x for i, x in self.buffer.items() if i >= self.index - 24}
        self.trace.append(
            dict(
                start_frame=start,
                end_frame=self.index,
                accepted_future_frames=commit_n,
                overlap_frames=k_ov,
                anchor_max_error=err,
            )
        )


@torch.no_grad()
def predict_window(model, features: dict[str, torch.Tensor], dt_ns: float, n_step: int) -> torch.Tensor:
    """Generates one 21-frame window (`[anchor, +1..+20]`) in `bf16` autocast."""
    model.eval()
    values = dict(
        coarse_frame_num=WINDOW_FRAMES,
        coarse_interval=float(dt_ns),
        fine_frame_num=1,
        W_H=1,
        W_G=FUTURE_WINDOW_FRAMES,
    )
    old = {k: getattr(model.configs, k, v) for k, v in values.items()}
    old_steps = model.configs.sample_diffusion.N_step
    old_samples = model.configs.sample_diffusion.N_sample
    old_frames = model.configs.infer_setting.sample_N_frame
    try:
        with model.configs.unlocked():
            for k, v in values.items():
                setattr(model.configs, k, v)
            model.configs.sample_diffusion.N_step = int(n_step)
            model.configs.sample_diffusion.N_sample = 1
            model.configs.infer_setting.sample_N_frame = WINDOW_FRAMES
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _, _ = model(
                input_feature_dict=dict(features),
                label_dict=None,
                label_full_dict=None,
                mode="inference",
            )
    finally:
        with model.configs.unlocked():
            for k, v in old.items():
                setattr(model.configs, k, v)
            model.configs.sample_diffusion.N_step = old_steps
            model.configs.sample_diffusion.N_sample = old_samples
            model.configs.infer_setting.sample_N_frame = old_frames
    xyz = pred["coordinate"].float()
    assert xyz.shape[0] == WINDOW_FRAMES, tuple(xyz.shape)
    return xyz


def build_sampling_plan(
    features: dict[str, torch.Tensor],
    init_anchor_xyz: torch.Tensor,
    cur_xyz: torch.Tensor,
    dt_ns: float,
    corr_rho: float = 0.0,
    corr_ell_A: float = 8.0,
) -> dict:
    """Computes per-atom noise scale schedule and optional token-level spatial covariance factor."""
    dev = cur_xyz.device
    tok_idx = features["atom_to_token_idx"].reshape(-1).long().to(dev)
    mask = features["core_atom_mask"].reshape(-1).bool().to(dev)
    is_lig = features["is_ligand"].reshape(-1).bool().to(dev) if "is_ligand" in features else torch.zeros_like(mask)
    n_atom = int(tok_idx.numel())
    n_tok = int(tok_idx.max().item()) + 1 if n_atom > 0 else 0

    lig_obs = is_lig & mask
    prot_obs = (~is_lig) & mask
    has_ligand = bool(lig_obs.any() and prot_obs.any())
    if "is_rna" in features:
        has_rna = bool((features["is_rna"].reshape(-1).bool().to(dev) & mask).any())
    elif "restype" in features:
        rt_idx = features["restype"].argmax(dim=-1).reshape(-1)
        has_rna = bool(((rt_idx >= 21) & (rt_idx <= 25)).any())
    else:
        has_rna = False

    if has_rna and not has_ligand:
        if dt_ns <= 1.0 + 1e-6:
            n_step, eta, h_t, guide_steps = 24, 1.5, 0.25, [21, 22, 23, 24]
            lam_prot, lam_pocket = 1.550, 1.550
            schedule_name = "rna_sub_ns_schedule"
        else:
            n_step, eta, h_t, guide_steps = 22, 1.5, 0.10, [19, 20, 21, 22]
            lam_prot, lam_pocket = 1.650, 1.650
            schedule_name = "rna_long_ns_schedule"
    elif dt_ns < 0.25:
        n_step, eta, h_t, guide_steps = 20, 1.5, 0.00, [17, 18, 19, 20]
        lam_prot, lam_pocket = (1.750, 1.745) if has_ligand else (1.750, 1.750)
        schedule_name = "sub_ns_token_schedule"
    else:
        if not has_ligand:
            n_step, eta, h_t, guide_steps = 20, 1.5, 0.35, [17, 18, 19, 20]
            lam_prot, lam_pocket = 1.750, 1.750
            schedule_name = "monomer_ns_schedule"
        else:
            n_step, eta, h_t, guide_steps = 25, 1.5, 0.35, [22, 23, 24, 25]
            lam_prot, lam_pocket = 1.525, 1.500
            schedule_name = "complex_ns_pocket_schedule"

    lam_atom = torch.full((n_atom,), float(lam_prot), device=dev, dtype=torch.float32)
    if has_ligand:
        with torch.no_grad():
            lig_idx = torch.nonzero(lig_obs, as_tuple=False).squeeze(-1)
            prot_idx = torch.nonzero(prot_obs, as_tuple=False).squeeze(-1)
            d_init = torch.cdist(init_anchor_xyz[prot_idx].float(), init_anchor_xyz[lig_idx].float()).amin(dim=-1)
            d_cur = torch.cdist(cur_xyz[prot_idx].float(), cur_xyz[lig_idx].float()).amin(dim=-1)
            d_min_p = torch.minimum(d_init, d_cur)
            pkt_prot_atoms = prot_idx[d_min_p <= 8.0]
            pkt_toks = (
                torch.unique(tok_idx[pkt_prot_atoms])
                if pkt_prot_atoms.numel() > 0
                else torch.empty((0,), dtype=torch.long, device=dev)
            )
            is_pkt_tok = torch.zeros((n_tok,), dtype=torch.bool, device=dev)
            if pkt_toks.numel() > 0:
                is_pkt_tok[pkt_toks] = True
            pkt_mask = is_lig | is_pkt_tok[tok_idx]
            lam_atom = torch.where(pkt_mask, torch.full_like(lam_atom, float(lam_pocket)), lam_atom)

    L_tok = None
    if corr_rho > 0.0 and 2 <= n_tok <= 2048:
        with torch.no_grad():
            cur_f64 = cur_xyz.detach().double()
            r_tok = torch.zeros((n_tok, 3), device=dev, dtype=torch.float64)
            cnt_tok = torch.zeros((n_tok, 1), device=dev, dtype=torch.float64)
            valid_a = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            r_tok.index_add_(0, tok_idx[valid_a], cur_f64[valid_a])
            cnt_tok.index_add_(0, tok_idx[valid_a], torch.ones((valid_a.numel(), 1), device=dev, dtype=torch.float64))
            has_obs_tok = cnt_tok.squeeze(-1) > 0.5
            r_tok = r_tok / cnt_tok.clamp_min(1.0)

            d2 = torch.cdist(r_tok, r_tok).pow(2)
            K = torch.exp(-0.5 * d2 / (float(corr_ell_A) ** 2))
            tok_is_lig = torch.zeros((n_tok,), dtype=torch.bool, device=dev)
            if bool(is_lig.any()):
                tok_is_lig[tok_idx[is_lig]] = True
            same_mol_kind = (tok_is_lig[:, None] == tok_is_lig[None, :]) & has_obs_tok[:, None] & has_obs_tok[None, :]
            K = torch.where(same_mol_kind, K, torch.zeros_like(K))
            K.diagonal().fill_(1.0)
            K = K + 1e-4 * torch.eye(n_tok, device=dev, dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            row_norm = torch.linalg.norm(L, dim=-1, keepdim=True).clamp_min(1e-12)
            L_tok = (L / row_norm).to(dtype=torch.float32)

    return dict(
        schedule=schedule_name,
        has_ligand=has_ligand,
        n_step=n_step,
        eta=eta,
        history_t=h_t,
        guide_steps=guide_steps,
        lam_prot=lam_prot,
        lam_pocket=lam_pocket,
        lam_atom=lam_atom,
        tok_idx=tok_idx,
        L_tok=L_tok,
        corr_rho=float(corr_rho if L_tok is not None else 0.0),
    )


def apply_periodic_box_soft_tether(
    x_frames: np.ndarray,
    prot_obs_idx: np.ndarray,
    lig_obs_idx: np.ndarray,
    pkt_obs_idx: np.ndarray | None = None,
    r_box_A: float = 18.0,
    cap_width_A: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """Smooth rigid-body pullback when an unbound ligand drifts past periodic solvation box boundary."""
    if len(lig_obs_idx) == 0 or len(prot_obs_idx) == 0:
        return x_frames, {
            "tether_active_frames": 0,
            "max_dmin_before_A": 0.0,
            "max_dpkt_before_A": 0.0,
            "max_shift_A": 0.0,
        }

    out = x_frames.copy()
    active_cnt = 0
    max_dmin = 0.0
    max_dpkt = 0.0
    max_shift = 0.0
    use_pkt = pkt_obs_idx is not None and len(pkt_obs_idx) >= 4

    for fi in range(len(out)):
        xp = out[fi, prot_obs_idx]
        xl = out[fi, lig_obs_idx]
        dist = np.linalg.norm(xl[:, None, :] - xp[None, :, :], axis=-1)
        flat_min = int(np.argmin(dist))
        li, pi = divmod(flat_min, len(prot_obs_idx))
        d_min = float(dist[li, pi])
        if d_min > max_dmin:
            max_dmin = d_min

        if d_min > r_box_A:
            d_tgt = r_box_A + cap_width_A * math.tanh((d_min - r_box_A) / cap_width_A)
            shift_mag = d_min - d_tgt
            unit_vec = (xl[li] - xp[pi]) / max(d_min, 1e-8)
            cand_xl = xl - shift_mag * unit_vec[None, :]
            if float(np.linalg.norm(cand_xl[:, None, :] - xp[None, :, :], axis=-1).min()) >= 4.5:
                xl = cand_xl
                out[fi, lig_obs_idx] = xl
                active_cnt += 1
                max_shift = max(max_shift, shift_mag)

        if use_pkt:
            pkt_com = out[fi, pkt_obs_idx].mean(axis=0)
            lig_com = xl.mean(axis=0)
            v_pkt = lig_com - pkt_com
            d_pkt = float(np.linalg.norm(v_pkt))
            if d_pkt > max_dpkt:
                max_dpkt = d_pkt
            r_pkt_box = 18.5
            if d_pkt > r_pkt_box:
                d_pkt_tgt = r_pkt_box + cap_width_A * math.tanh((d_pkt - r_pkt_box) / cap_width_A)
                full_delta = -((d_pkt - d_pkt_tgt) / max(d_pkt, 1e-8)) * v_pkt
                placed = False
                for frac in (1.0, 0.85, 0.70):
                    cand_xl = xl + frac * full_delta[None, :]
                    d_cand_min = float(np.linalg.norm(cand_xl[:, None, :] - xp[None, :, :], axis=-1).min())
                    if d_cand_min >= 4.5 and np.linalg.norm(cand_xl.mean(axis=0) - pkt_com) <= 20.5:
                        out[fi, lig_obs_idx] = cand_xl
                        active_cnt += 1
                        max_shift = max(max_shift, float(np.linalg.norm(frac * full_delta)))
                        placed = True
                        break
                if not placed:
                    prot_com = xp.mean(axis=0)
                    mouth_dir = pkt_com - prot_com
                    m_norm = float(np.linalg.norm(mouth_dir))
                    mouth_dir = (mouth_dir / m_norm) if m_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    rel_lig = xl - lig_com[None, :]
                    for r_try in (16.5, 18.0, 19.5):
                        cand_xl = (pkt_com + r_try * mouth_dir)[None, :] + rel_lig
                        if float(np.linalg.norm(cand_xl[:, None, :] - xp[None, :, :], axis=-1).min()) >= 4.5:
                            out[fi, lig_obs_idx] = cand_xl
                            active_cnt += 1
                            max_shift = max(max_shift, float(np.linalg.norm(cand_xl.mean(axis=0) - lig_com)))
                            break

    return out, {
        "tether_active_frames": active_cnt,
        "max_dmin_before_A": round(max_dmin, 4),
        "max_dpkt_before_A": round(max_dpkt, 4),
        "max_shift_A": round(max_shift, 4),
    }


@contextmanager
def install_guided_sampler(guidance, plan: dict):
    """Apply noise and proposal callbacks to the current inference context."""
    from protenix.model.generator import SAMPLER_CALLBACKS, sample_diffusion
    from .hub import sha256_file

    trace: list = []
    lam_atom = plan["lam_atom"]
    L_tok = plan["L_tok"]
    tok_idx = plan["tok_idx"]
    rho = float(plan["corr_rho"])
    w_iid = math.sqrt(max(0.0, 1.0 - rho))
    w_corr = math.sqrt(max(0.0, rho))

    def _guided_noise_draw(f_gen: int, s_cnt: int, n_atom: int, d_sigma: torch.Tensor, dev, dt):
        z_iid = torch.randn((f_gen, s_cnt, n_atom, 3), device=dev, dtype=torch.float32)
        if L_tok is not None and rho > 0.0:
            n_tok = L_tok.shape[0]
            xi = torch.randn((f_gen * s_cnt, n_tok, 3), device=dev, dtype=torch.float32)
            zc_tok = torch.matmul(L_tok.unsqueeze(0), xi).reshape(f_gen, s_cnt, n_tok, 3)
            zc_atom = zc_tok[:, :, tok_idx, :]
            z = w_iid * z_iid + w_corr * zc_atom
        else:
            z = z_iid
        scaled = z * lam_atom.view(1, 1, n_atom, 1) * d_sigma.float()
        return scaled.to(dtype=dt)

    accepts_edm_coeff = guidance is not None and (
        "edm_coefficient" in inspect.signature(guidance.correct).parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(guidance.correct).parameters.values())
    )

    def _physics_proposal(noisy, clean, mean, sigma, mask, coefficient=None):
        if guidance is None:
            return mean
        observed = None if mask is None else mask.repeat_interleave(clean.shape[1]).tolist()
        if accepts_edm_coeff:
            result, receipt = guidance.correct(noisy, clean, mean, sigma, observed, edm_coefficient=coefficient)
        else:
            result, receipt = guidance.correct(noisy, clean, mean, sigma, observed)
        trace.append(receipt)
        return result

    token = SAMPLER_CALLBACKS.set((_guided_noise_draw, _physics_proposal))
    try:
        yield dict(
            trace=trace,
            native_source_sha256=sha256_file(sample_diffusion.__code__.co_filename),
            schedule=plan["schedule"],
            lam_prot=plan["lam_prot"],
            lam_pocket=plan["lam_pocket"],
            corr_rho=plan["corr_rho"],
        )
    finally:
        SAMPLER_CALLBACKS.reset(token)


def prepare_backward_features(features: dict[str, torch.Tensor], dt_ns: float) -> dict[str, torch.Tensor]:
    """Reverses temporal conditioning direction so forward rollout predicts backward-in-time (`t - k*dt`) frames.

    If observed future/post-anchor frames are supplied in `core_prefix_xyz` or `core_history_xyz`, their relative
    lags are preserved as positive lookback distances so the signed velocity encoder reconstructs `-v(t)`.
    """
    f = dict(features)
    dev = f["core_current_xyz"].device
    cur = f["core_current_xyz"][0]
    t_now = float(f["core_current_time_ns"][0].item())
    f["core_reference_xyz"] = cur[None].clone()
    f["core_reference_time_ns"] = torch.tensor([t_now], device=dev, dtype=torch.float64)
    if "core_history_valid" in f and bool(f["core_history_valid"].any()):
        # Ensure history timestamps sit strictly below t_now so lags = (t_now - t_hist) > 0
        raw_dt = (f["core_history_time_ns"][0] - t_now).abs()
        f["core_history_time_ns"] = torch.where(
            f["core_history_valid"],
            (t_now - raw_dt)[None],
            torch.zeros_like(f["core_history_time_ns"]),
        )
    f["core_target_dt_ns"] = torch.tensor([float(dt_ns)], device=dev, dtype=torch.float64)
    return f


@torch.no_grad()
def predict_interpolated_window(
    model,
    features: dict[str, torch.Tensor],
    end_xyz: torch.Tensor,
    dt_ns: float,
    plan: dict,
) -> torch.Tensor:
    """Generates a 21-frame transition pathway (`[x_start, x_1..x_19, x_end]`) anchored at both endpoints."""
    from protenix.metrics.rmsd import align_pred_to_true

    model.eval()
    feat = dict(features)
    device = feat["core_current_xyz"].device
    mask = feat["core_atom_mask"][0].bool()
    weight = mask.float()
    x_start = feat["core_current_xyz"][0].float().clone()
    x_end_in = end_xyz.to(device=device, dtype=torch.float32)
    _, rot, translate = align_pred_to_true(
        x_end_in, x_start, atom_mask=None, weight=weight, allowing_reflection=False
    )
    x_end = torch.matmul(x_end_in, rot.reshape(3, 3).transpose(0, 1)) + translate.reshape(1, 3)
    x_start[~mask] = 0.0
    x_end[~mask] = 0.0

    t_now = float(feat["core_current_time_ns"][0].item())
    h = torch.arange(WINDOW_FRAMES, device=device, dtype=torch.float64)[None] * float(dt_ns)
    feat.update(
        time_interval=float(dt_ns),
        core_target_dt_ns=torch.tensor([float(dt_ns)], device=device, dtype=torch.float64),
        core_target_horizons_ns=h,
        core_target_times_ns=t_now + h,
        core_target_valid=torch.ones_like(h, dtype=torch.bool),
        frame0_coordinate=x_start,
        frame0_coordinate_mask=mask,
    )

    n_step = int(plan["n_step"])
    chunk_size = model.configs.infer_setting.chunk_size
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_inputs, s, z = model.get_pairformer_output(
            feat, N_cycle=model.N_cycle, inplace_safe=True, chunk_size=chunk_size
        )
        s_dyn, z_dyn = model.apply_architecture_integration(feat, None, s, z)

    noise_schedule = model.inference_noise_scheduler(
        N_step=n_step, device=device, dtype=torch.float32
    )
    gamma0 = float(model.configs.sample_diffusion["gamma0"])
    gamma_min = float(model.configs.sample_diffusion["gamma_min"])
    eta = float(plan["eta"])
    lam_atom = plan["lam_atom"].view(1, 1, -1, 1)
    first_noise = 4e-4
    cond_t = float(plan["history_t"]) if float(plan["history_t"]) > 0 else first_noise
    n_atom = int(x_start.shape[0])

    x_all = noise_schedule[0] * torch.randn((WINDOW_FRAMES, 1, n_atom, 3), device=device, dtype=torch.float32)
    x_all[0, 0] = x_start
    x_all[-1, 0] = x_end
    cond_mask = torch.zeros(WINDOW_FRAMES, dtype=torch.bool, device=device)
    cond_mask[0] = True
    cond_mask[-1] = True
    gen_idx = torch.where(~cond_mask)[0]
    cond_idx = torch.where(cond_mask)[0]
    t_hat_all = torch.full((WINDOW_FRAMES, 1), first_noise, device=device, dtype=torch.float32)

    for c_tau_last, c_tau in zip(noise_schedule[:-1], noise_schedule[1:]):
        gamma = gamma0 if float(c_tau) > gamma_min else 0.0
        t_hat = c_tau_last * (gamma + 1.0)
        d_sigma = torch.sqrt(torch.clamp(t_hat**2 - c_tau_last**2, min=0.0))

        x_noisy = x_all.clone()
        x_noisy[gen_idx] += (
            lam_atom
            * d_sigma
            * torch.randn((gen_idx.numel(), 1, n_atom, 3), device=device, dtype=torch.float32)
        )
        x_noisy[cond_idx] += first_noise * torch.randn_like(x_noisy[cond_idx])
        t_hat_all[~cond_mask] = t_hat
        t_hat_all[cond_mask] = cond_t

        with torch.autocast("cuda", dtype=torch.bfloat16):
            x_denoised = model.diffusion_module(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat_all.clone(),
                input_feature_dict=feat,
                s_inputs=s_inputs,
                s_trunk=s_dyn,
                z_trunk=z_dyn,
                chunk_size=chunk_size,
                inplace_safe=True,
            ).float()

        delta = (x_noisy - x_denoised) / t_hat
        dt_step = c_tau - t_hat
        x_all[gen_idx] = (x_noisy + eta * dt_step * delta)[gen_idx]
        x_all[0, 0] = x_start
        x_all[-1, 0] = x_end

    out = x_all[:, 0].float()
    out[:, ~mask, :] = x_start[~mask][None, :, :]
    return out
