"""Unified all-atom biomolecular dynamics model (protein, small-molecule ligand, and RNA)."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import copy
import hashlib
import torch
from torch import nn

from protenix.model.protenix import Protenix
from protenix.model.modules.diffusion import DiffusionModule
from protenix.model.modules.transformer import AtomAttentionDecoder, AttentionTime, DiffusionTransformerBlock, broadcast_token_to_atom

from .atom_encoder import EquivariantAtomEncoder
from .fast_slow_memory import FastSlowHorizonGate
from .history_attention import MemoryRefiner
from .kinematics import KinematicHistoryAdapter
from .memory import MemoryContext, PhysicalMemory, SixHistorySingleReader
from .scale import DisplacementScale
from .state_encoder import DynamicStateEncoder
from .time_embedding import HorizonMemoryGate, PhysicalTargetCondition, TemporalAttentionBias, TokenRelaxationClock
from .timeline import PHYSICAL_TIMELINE, PhysicalTimeline
from .torsion_head import RigidTorsionHead

BACKBONE_CONTEXT: ContextVar[MemoryContext | None] = ContextVar("unified_backbone_context", default=None)


def _tensor_sha(x: torch.Tensor) -> str:
    arr = x.detach().cpu().contiguous()
    mv = memoryview(arr.reshape(-1).view(torch.uint8).numpy())
    return hashlib.sha256(mv).hexdigest()


@dataclass(frozen=True)
class TargetSpec:
    target_dt_ns: torch.Tensor
    target_horizons_ns: torch.Tensor
    target_times_ns: torch.Tensor
    target_valid: torch.Tensor

    @property
    def target_stride_ns(self) -> torch.Tensor:
        return self.target_dt_ns

    def horizons(self) -> torch.Tensor:
        return self.target_horizons_ns

    def future_horizons(self) -> torch.Tensor:
        return self.target_horizons_ns[:, 1:]


@dataclass(frozen=True)
class ObservedBatch:
    current_xyz: torch.Tensor
    current_time_ns: torch.Tensor
    reference_xyz: torch.Tensor
    reference_time_ns: torch.Tensor
    history_xyz: torch.Tensor
    history_time_ns: torch.Tensor
    history_valid: torch.Tensor
    atom_mask: torch.Tensor
    token_map: torch.Tensor
    source_cadence_ns: torch.Tensor
    history_dt_ns: torch.Tensor

    @classmethod
    def from_features(cls, f: dict[str, torch.Tensor]) -> ObservedBatch:
        return cls(**{k: f["core_" + k] for k in cls.__dataclass_fields__})


def target_from_features(f: dict[str, torch.Tensor]) -> TargetSpec:
    return TargetSpec(**{k: f["core_" + k] for k in TargetSpec.__dataclass_fields__})


class SharedFrameEncoder:
    """Per-window invocation cache for deterministic equivariant atom embeddings."""

    def __init__(self, atom_encoder: EquivariantAtomEncoder) -> None:
        self.atom_encoder = atom_encoder
        self.calls = 0
        self.hits = 0

    def __call__(self, features: dict, obs: ObservedBatch):
        self.calls = 0
        self.hits = 0
        cache: dict = {}
        mask = obs.atom_mask[0]
        ids = None
        if all(k in features for k in ("core_current_frame_id", "core_reference_frame_id", "core_history_frame_id")):
            ids = [int(features["core_current_frame_id"][0]), int(features["core_reference_frame_id"][0])]
            ids.extend(map(int, features["core_history_frame_id"][0]))

        next_idx = [0]

        def encode(x: torch.Tensor) -> torch.Tensor:
            idx = next_idx[0]
            next_idx[0] += 1
            key = ("id", ids[idx]) if (ids is not None and ids[idx] >= 0) else ("sha", _tensor_sha(x))
            if key in cache:
                self.hits += 1
                return cache[key]
            val = self.atom_encoder.forward_coordinates(features, x, mask)
            cache[key] = val
            self.calls += 1
            return val

        current = encode(obs.current_xyz[0])
        reference = encode(obs.reference_xyz[0])
        history_vals = []
        for x, v in zip(obs.history_xyz[0], obs.history_valid[0]):
            if bool(v):
                history_vals.append(encode(x))
            else:
                next_idx[0] += 1
                history_vals.append(torch.zeros_like(current))
        history = torch.stack(history_vals)
        return current, reference, history


class PairUpdate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sn = nn.LayerNorm(768)
        self.zn = nn.LayerNorm(128)
        self.left = nn.Linear(768, 256, bias=False)
        self.right = nn.Linear(768, 256, bias=False)
        self.z = nn.Linear(128, 256)
        self.out = nn.Linear(256, 128)

    def forward(self, a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        n = a.shape[-2]
        base = z.reshape(-1, n, n, 128)
        token = self.sn(a.reshape(-1, n, 768).mean(0))
        left = self.left(token)
        right = self.right(token)
        delta = torch.cat(
            [
                self.out(torch.nn.functional.silu(left[i : i + 32, None] + right[None] + self.z(self.zn(base[0, i : i + 32]))))
                for i in range(0, n, 32)
            ]
        )
        return z + delta.reshape_as(z).to(z.dtype)


class GatedTemporalBlock(DiffusionTransformerBlock):
    def __init__(self) -> None:
        super().__init__(c_a=768, c_s=384, c_z=128, n_heads=16, time_attn=True, causal_mask=False, beta=0.5)
        self.activation_gate = nn.Parameter(torch.empty(()))

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, **kwargs):
        kwargs["inplace_safe"] = False
        updated, _, _ = super().forward(a, s, z, **kwargs)
        return a + self.activation_gate.to(a.dtype) * (updated - a), s, z


class TemporalKinematicsBundle(nn.Module):
    """Holds token relaxation clock, continuous attention biases, horizon memory gates, and kinematic adapter."""

    def __init__(self, attn_specs: list[tuple[str, torch.Tensor, int, bool]]) -> None:
        super().__init__()
        self.token_clock = TokenRelaxationClock(c_s=384, c_a=768, n_modes=6)
        self.mem_gate_8 = HorizonMemoryGate(init_long_gate=1.0)
        self.mem_gate_24 = HorizonMemoryGate(init_long_gate=1.0)
        self.attn_bank = nn.ModuleDict(
            {
                key: TemporalAttentionBias(slopes, c_s=c_s, is_token_block=is_tok)
                for key, slopes, c_s, is_tok in attn_specs
            }
        )
        self.kin_adapter = KinematicHistoryAdapter()
        self.register_buffer("history_attn_scale", torch.tensor(1.0, dtype=torch.float32))


class WorldBackbone(nn.Module):
    """32-layer spatiotemporal diffusion transformer with interleaved pair updates and memory readers."""

    def __init__(
        self,
        native,
        readers: nn.ModuleDict,
        refiner: MemoryRefiner,
        scale_mode: str = "conditioning",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [native.blocks[i - i // 4] if i % 4 != 3 else GatedTemporalBlock() for i in range(32)]
        )
        self.pair_updates = nn.ModuleDict({str(i): PairUpdate() for i in range(0, 32, 2)})
        self.time_condition = PhysicalTargetCondition()
        object.__setattr__(self, "readers", readers)
        object.__setattr__(self, "refiner", refiner)
        object.__setattr__(self, "temporal_kinematics", None)
        object.__setattr__(self, "horizon_slot_gates", None)
        self.scale_mode = scale_mode

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        n_queries=None,
        n_keys=None,
        inplace_safe: bool = False,
        chunk_size=None,
        time_interval: float = 1.0,
        disable_physical_time: bool = False,
    ) -> torch.Tensor:
        ctx = BACKBONE_CONTEXT.get()
        assert ctx is not None
        tk = self.temporal_kinematics
        slot_gates = self.horizon_slot_gates

        eff_stride = ((ctx.horizons[-1] - ctx.horizons[0]).float() / max(1, len(ctx.horizons) - 1)).clamp_min(0.04).reshape_as(ctx.stride)
        residual = self.time_condition(
            ctx.horizons,
            eff_stride,
            ctx.reference_age,
            ctx.scale,
            self.scale_mode == "conditioning",
            False,
        )[:, None, None].to(a.dtype)
        token_clock_delta = tk.token_clock(ctx.horizons, s, ctx.token_valid).to(a.dtype)
        a = a + residual + token_clock_delta

        for i, block in enumerate(self.blocks):
            key = str(i)
            a, s, z = block(
                a, s, z, n_queries=n_queries, n_keys=n_keys, inplace_safe=False, chunk_size=chunk_size, time_interval=time_interval
            )
            if key in self.pair_updates:
                z = self.pair_updates[key](a, z)
            if key in self.readers:
                a_in = a
                a_out = self.readers[key](a_in, ctx)
                if key == "0" and slot_gates is not None and "block_0" in slot_gates:
                    a_out = slot_gates["block_0"].modulate_reader_output(a_in, a_out, ctx)
                elif key == "8":
                    g8 = tk.mem_gate_8(ctx.horizons, ctx.scale)[:, None, None, None].to(a_out.dtype)
                    a_out = a_out + (g8 - 1.0) * (a_out - a_in)
                elif key == "16":
                    g_scale = float(tk.history_attn_scale.detach().cpu().item())
                    a_out = self.refiner.history_cross_attn(a_out, ctx, gate_scale=g_scale)
                    if slot_gates is not None and "block_16" in slot_gates:
                        a_out = slot_gates["block_16"].modulate_reader_output(a_in, a_out, ctx)
                elif key == "24":
                    g24 = tk.mem_gate_24(ctx.horizons, ctx.scale)[:, None, None, None].to(a_out.dtype)
                    a_out = a_out + (g24 - 1.0) * (a_out - a_in)
                a = a_out
        return a


class TorsionAtomAttentionDecoder(AtomAttentionDecoder):
    """Apply the LQ-molecule torsion head after the native atom transformer."""

    def set_torsion_head(self, head: RigidTorsionHead) -> None:
        # The model owns this head in its existing checkpoint namespace.
        object.__setattr__(self, "_torsion_head", head)

    def forward(
        self,
        input_feature_dict: dict,
        a: torch.Tensor,
        q_skip: torch.Tensor,
        c_skip: torch.Tensor,
        p_skip: torch.Tensor,
        inplace_safe: bool = False,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        tok_idx = input_feature_dict["atom_to_token_idx"]
        if tok_idx.ndim == 1:
            a_atom = a[..., tok_idx, :]
        elif tok_idx.numel() == int(q_skip.shape[-2]):
            a_atom = a[..., tok_idx.reshape(-1), :]
        else:
            a_atom = broadcast_token_to_atom(x_token=a, atom_to_token_idx=tok_idx)

        q = self.linear_no_bias_a(a_atom) + q_skip
        q = self.atom_transformer(
            q,
            c_skip,
            p_skip,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            time_interval=input_feature_dict["time_interval"],
            disable_physical_time=bool(input_feature_dict.get("_operator_only_disable_physical_temporal", False)),
        )
        q_norm = self.layernorm_q(q)
        r_base = self.linear_no_bias_out(q_norm)

        x_noisy = input_feature_dict.get("_denoise_x_noisy")
        t_hat = input_feature_dict.get("_denoise_t_hat")
        if x_noisy is None or t_hat is None:
            return r_base
        atom_mask = input_feature_dict.get("core_atom_mask", input_feature_dict.get("ref_mask"))
        sigma_data = float(input_feature_dict.get("_denoise_sigma_data", 16.0))
        return self._torsion_head(
            a_token=a,
            q_norm=q_norm,
            r_base=r_base,
            x_noisy=x_noisy,
            t_hat=t_hat,
            atom_to_token_idx=tok_idx,
            atom_mask=atom_mask,
            sigma_data=sigma_data,
        )


class CoreDiffusion(DiffusionModule):
    atom_decoder_type = TorsionAtomAttentionDecoder

    def forward(self, *args, **kwargs):
        x_noisy = kwargs["x_noisy"] if "x_noisy" in kwargs else args[0]
        t_hat = kwargs["t_hat_noise_level"] if "t_hat_noise_level" in kwargs else args[1]
        feat = kwargs["input_feature_dict"] if "input_feature_dict" in kwargs else args[2]
        ctx = feat["_core_context"]
        timeline = PhysicalTimeline(
            ctx.horizons, torch.ones_like(ctx.horizons, dtype=torch.bool), ctx.stride
        ).validate()
        for module in self.modules():
            if getattr(module, "use_linear_bias", False):
                module._physical_timeline_snapshot = timeline

        feat_ext = dict(
            feat,
            _denoise_x_noisy=x_noisy.detach(),
            _denoise_t_hat=t_hat.detach(),
            _denoise_sigma_data=float(getattr(self, "sigma_data", 16.0)),
        )
        p_tok = PHYSICAL_TIMELINE.set(timeline)
        c_tok = BACKBONE_CONTEXT.set(ctx)
        try:
            if "input_feature_dict" in kwargs:
                new_kwargs = dict(kwargs, input_feature_dict=feat_ext)
                return super().forward(*args, **new_kwargs)
            new_args = list(args)
            new_args[2] = feat_ext
            return super().forward(*new_args, **kwargs)
        finally:
            BACKBONE_CONTEXT.reset(c_tok)
            PHYSICAL_TIMELINE.reset(p_tok)


class CoreIntegration(nn.Module):
    def __init__(self, arch_cfg: dict, atom_enc_cfg: dict, core_cfg: dict, stats: dict) -> None:
        super().__init__()
        self.atom_encoder = EquivariantAtomEncoder(**atom_enc_cfg)
        self.dynamic_encoder = DynamicStateEncoder(
            alpha_s=arch_cfg["alpha_s"],
            alpha_z=arch_cfg["alpha_z"],
            pooling_dim=arch_cfg["pooling_dim"],
            pair_hidden_dim=arch_cfg["pair_hidden_dim"],
            n_rbf=arch_cfg["n_rbf"],
            rbf_max=arch_cfg["rbf_max"],
            pair_chunk_size=arch_cfg["pair_chunk_size"],
        )
        self.scale_align_detached = bool(arch_cfg.get("scale_align_detached", True))
        self.shared_frames = SharedFrameEncoder(self.atom_encoder)
        self.single_reader = SixHistorySingleReader()
        self.memory = PhysicalMemory()
        self.displacement_scale = DisplacementScale(stats)
        self.single_history_enabled = core_cfg.get("single_history_mode", "six-history") == "six-history"
        object.__setattr__(self, "temporal_kinematics", None)
        self.last: dict = {}

    def forward(self, features: dict, obs: ObservedBatch, target: TargetSpec, s_static: torch.Tensor, z_static: torch.Tensor):
        idx = obs.token_map[0]
        mask = obs.atom_mask[0]
        n = s_static.shape[-2]
        current, reference, history = self.shared_frames(features, obs)
        s, z = self.dynamic_encoder(current, idx, obs.current_xyz[0], mask, n)
        current_single = s
        if self.scale_align_detached:
            z = z * (
                z_static.detach().float().square().mean().sqrt()
                / z.detach().float().square().mean().sqrt().clamp_min(1e-8)
            ).to(z.dtype)
        z = z_static + self.dynamic_encoder.alpha_z * z

        valid = obs.history_valid[0].clone()
        lags = torch.where(valid, obs.current_time_ns[0] - obs.history_time_ns[0], torch.zeros_like(obs.history_time_ns[0]))
        order = torch.argsort(torch.where(valid, lags, torch.full_like(lags, float("inf"))))
        valid = valid[order]
        lags = lags[order]
        history = history[order]
        hist_xyz = obs.history_xyz[0, order]

        stride = target.target_dt_ns[0]
        horizons = target.future_horizons()[0]

        refm, tokvalid = self.memory.pool(reference, idx, mask, n)
        hm = torch.stack([self.memory.pool(x, idx, mask, n)[0] for x in history]) * valid.to(refm.dtype)[:, None, None]
        hs = torch.stack([self.dynamic_encoder.single_only(x, idx, mask, n) for x in history])

        ref_age = obs.current_time_ns[0] - obs.reference_time_ns[0]
        if self.temporal_kinematics is not None:
            s, z, refm, hm, hs = self.temporal_kinematics.kin_adapter.forward_conditioning(
                s=s,
                z=z,
                refm=refm,
                hm=hm,
                hs=hs,
                cur_single=current_single,
                cur_xyz=obs.current_xyz[0],
                ref_xyz=obs.reference_xyz[0],
                hist_xyz=hist_xyz,
                valid=valid,
                lags=lags,
                ref_age=ref_age,
                idx=idx,
                mask=mask,
                tok_valid=tokvalid,
            )

        if self.single_history_enabled:
            s = self.single_reader(s, hs, lags, valid, stride, horizons)

        query_h = target.horizons()[0]
        ctx = MemoryContext(
            refm,
            hm,
            lags,
            valid,
            tokvalid,
            query_h,
            stride,
            ref_age,
            self.displacement_scale(query_h),
            False,
        )
        features["_core_context"] = ctx

        centres = self.memory.centres(obs.current_xyz[0], idx, mask, n)
        refcentres = self.memory.centres(obs.reference_xyz[0], idx, mask, n)
        historycentres = [
            self.memory.centres(torch.where(valid[i], x, torch.zeros_like(x)), idx, mask, n)
            for i, x in enumerate(hist_xyz)
        ]
        memory_single = self.memory.single_out(refm) * tokvalid[:, None]
        s = s + memory_single.to(s.dtype)
        z = z + self.memory.pair_residual(centres, refcentres, historycentres, valid, lags, tokvalid).to(z.dtype)
        self.last = {"atom_encoder_calls": self.shared_frames.calls, "cache_hits": self.shared_frames.hits}
        return s, z


def _temporal_attention_sites(diffusion: CoreDiffusion):
    """Enumerate the three attention stacks and retain their checkpoint keys."""
    stacks = (
        ("diffusion_module.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks",
         diffusion.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks, 128, False),
        ("diffusion_module.diffusion_transformer.blocks", diffusion.diffusion_transformer.blocks, 384, True),
        ("diffusion_module.atom_attention_decoder.atom_transformer.diffusion_transformer.blocks",
         diffusion.atom_attention_decoder.atom_transformer.diffusion_transformer.blocks, 128, False),
    )
    sites = {}
    for path, blocks, channels, is_token in stacks:
        for index, block in enumerate(blocks):
            attention = block.attention_time
            if not isinstance(attention, AttentionTime):
                raise TypeError(f"Expected temporal attention at {path}.{index}")
            key = f"{path}.{index}.attention_time".replace(".", "__")
            sites[key] = (attention, channels, is_token)
    if len(sites) != 38:
        raise ValueError(f"LQ-molecule 1.0.0 requires 38 temporal attention blocks, found {len(sites)}")
    return sites


def _physical_bias_provider(attention: AttentionTime, bias: TemporalAttentionBias):
    def provide(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        timeline = PHYSICAL_TIMELINE.get() or getattr(attention.attention, "_physical_timeline_snapshot", None)
        if timeline is None:
            raise RuntimeError("TIMELINE_CONTEXT_REQUIRED")
        return bias(timeline.tau_ns, a, s).to(dtype=a.dtype, device=a.device)

    return provide


class UnifiedWorldModel(Protenix):
    """Unified all-atom biomolecular dynamics model."""

    diffusion_type = CoreDiffusion

    def __init__(self, full_config: dict) -> None:
        from ml_collections import ConfigDict

        self.core_cfg = dict(full_config["core"])
        backbone_cfg = ConfigDict(copy.deepcopy(full_config["backbone"]))
        arch_cfg = dict(full_config["backbone"]["architecture_integration"])
        atom_enc_cfg = dict(full_config["atom_encoder"])
        stats = dict(full_config["displacement_scale"])

        super().__init__(backbone_cfg)
        self.architecture_integration = CoreIntegration(arch_cfg, atom_enc_cfg, self.core_cfg, stats)
        self.memory_refiner = MemoryRefiner()
        self.diffusion_module.diffusion_transformer = WorldBackbone(
            self.diffusion_module.diffusion_transformer,
            self.architecture_integration.memory.blocks,
            self.memory_refiner,
            self.core_cfg.get("scale_mode", "conditioning"),
        )

        attention_sites = _temporal_attention_sites(self.diffusion_module)
        attn_specs = [
            (key, module.attention.slopes_param.detach().clone(), channels, is_token)
            for key, (module, channels, is_token) in attention_sites.items()
        ]
        self.temporal_kinematics = TemporalKinematicsBundle(attn_specs=attn_specs)
        self.horizon_slot_gates = nn.ModuleDict(
            {
                "block_0": FastSlowHorizonGate(hidden_dim=32),
                "block_16": FastSlowHorizonGate(hidden_dim=32),
            }
        )

        dec = self.diffusion_module.atom_attention_decoder
        c_atom = int(dec.linear_no_bias_out.in_features)
        c_token = int(dec.linear_no_bias_a.in_features)
        self.rigid_torsion_head = nn.ModuleDict(
            {"torsion_decoder": RigidTorsionHead(c_token=c_token, c_atom=c_atom)}
        )

        object.__setattr__(self.architecture_integration, "temporal_kinematics", self.temporal_kinematics)
        object.__setattr__(self.diffusion_module.diffusion_transformer, "temporal_kinematics", self.temporal_kinematics)
        object.__setattr__(self.diffusion_module.diffusion_transformer, "horizon_slot_gates", self.horizon_slot_gates)

        for key, (attention, _, _) in attention_sites.items():
            attention.temporal_bias_provider = _physical_bias_provider(
                attention, self.temporal_kinematics.attn_bank[key]
            )
        dec.set_torsion_head(self.rigid_torsion_head["torsion_decoder"])
        self.eval()
        self.requires_grad_(False)

    def get_pairformer_output(self, input_feature_dict: dict, *args, **kwargs):
        if all(k in input_feature_dict for k in ("s_inputs", "s", "z")):
            n = input_feature_dict["restype"].shape[-2]
            s_in, s, z = input_feature_dict["s_inputs"], input_feature_dict["s"], input_feature_dict["z"]
            assert tuple(s_in.shape) == (n, 449) and tuple(s.shape) == (n, 384) and tuple(z.shape) == (n, n, 128)
            return s_in, s, z
        return super().get_pairformer_output(input_feature_dict, *args, **kwargs)

    def apply_architecture_integration(self, features: dict, labels, s: torch.Tensor, z: torch.Tensor):
        return self.architecture_integration(
            features, ObservedBatch.from_features(features), target_from_features(features), s, z
        )
