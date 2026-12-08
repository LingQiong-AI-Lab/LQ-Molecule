#!/usr/bin/env python3
# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""Command-line interface (`lq-molecule-predict` / `run_online.py`) for LQ-molecule inference and trajectory verification."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

from .hub import resolve_physics_dir, resolve_repo_root


def _move_features_to_device(features: dict, device: str) -> dict:
    import torch

    out = {}
    for k, v in features.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = _move_features_to_device(v, device)
        else:
            out[k] = v
    return out


def _build_features_from_rna_case_dir(
    case_dir: Path,
    anchor_frame: int,
    dt_ns: float,
    direction: str,
) -> dict:
    import numpy as np
    import torch

    cdir = Path(case_dir).resolve()
    if_raw = torch.load(cdir / "input_features.pt", map_location="cpu", weights_only=True)
    coords = np.load(cdir / "canonical_coordinates.npy", mmap_mode="r")
    cmask = np.load(cdir / "coordinate_mask.npy").astype(bool)
    cb = np.load(cdir / "canonical_bonds.npy")[:, :2].astype(np.int64)
    times = (
        np.load(cdir / "times_ns.npy", mmap_mode="r")
        if (cdir / "times_ns.npy").is_file()
        else np.arange(len(coords), dtype=np.float64) * 0.1
    )

    f = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in if_raw.items()}
    f.pop("core_cache_metadata", None)
    n_atom = int(f["atom_to_token_idx"].shape[0])
    bmat = torch.zeros((n_atom, n_atom), dtype=torch.int64)
    if cb.shape[0] > 0:
        ti = torch.from_numpy(cb[:, 0])
        tj = torch.from_numpy(cb[:, 1])
        bmat[ti, tj] = 1
        bmat[tj, ti] = 1
    f["bond_mask"] = bmat
    f["atom_bond_mask"] = bmat

    anchor = max(0, min(int(anchor_frame), len(coords) - 1))
    cur = torch.from_numpy(np.array(coords[anchor], dtype=np.float32, copy=True))
    now_ns = float(times[anchor])
    src_dt = float(times[1] - times[0]) if len(times) > 1 else float(dt_ns)
    stride = max(1, int(round(float(dt_ns) / max(src_dt, 1e-6))))
    lags_6 = (1, 2, 4, 8, 16, 24)
    origin_id = max(anchor, 24)

    step_sign = 1 if direction == "backward" else -1
    avail_indices = [anchor + step_sign * lg * stride for lg in lags_6]
    has_obs_hist = any(0 <= idx_h < len(coords) for idx_h in avail_indices)

    if has_obs_hist:
        h_frames, h_times, h_valid, h_ids = [], [], [], []
        for lg, idx_h in zip(lags_6, avail_indices):
            if 0 <= idx_h < len(coords):
                h_frames.append(torch.from_numpy(np.array(coords[idx_h], dtype=np.float32, copy=True)))
                lag_ns = abs(float(times[idx_h]) - now_ns)
                h_times.append(now_ns - lag_ns)
                h_valid.append(True)
                h_ids.append(origin_id - lg)
            else:
                h_frames.append(torch.zeros_like(cur))
                h_times.append(0.0)
                h_valid.append(False)
                h_ids.append(-1)
        hist_t = torch.stack(h_frames, dim=0)
        ref = cur.clone()
        ref_t = now_ns
        ref_id = origin_id
    else:
        hist_t = torch.zeros_like(cur).expand(6, -1, -1).clone()
        h_times = [0.0] * 6
        h_valid = [False] * 6
        h_ids = [-1] * 6
        ref = cur.clone()
        ref_t = now_ns
        ref_id = origin_id

    mask_t = torch.from_numpy(cmask).bool()
    horizons = torch.arange(21, dtype=torch.float64) * float(dt_ns)
    f.update(
        core_current_xyz=cur[None],
        core_current_time_ns=torch.tensor([now_ns], dtype=torch.float64),
        core_reference_xyz=ref[None],
        core_reference_time_ns=torch.tensor([ref_t], dtype=torch.float64),
        core_history_xyz=hist_t[None],
        core_history_time_ns=torch.tensor([h_times], dtype=torch.float64),
        core_history_valid=torch.tensor([h_valid], dtype=torch.bool),
        core_atom_mask=mask_t[None],
        core_token_map=f["atom_to_token_idx"].long()[None],
        core_source_cadence_ns=torch.tensor([src_dt], dtype=torch.float64),
        core_history_dt_ns=torch.tensor([float(dt_ns) if has_obs_hist else 0.0], dtype=torch.float64),
        core_target_dt_ns=torch.tensor([float(dt_ns)], dtype=torch.float64),
        core_target_horizons_ns=horizons[None],
        core_target_times_ns=torch.tensor([now_ns], dtype=torch.float64)[:, None] + horizons[None],
        core_target_valid=torch.ones(1, 21, dtype=torch.bool),
        core_current_frame_id=torch.tensor([origin_id], dtype=torch.long),
        core_reference_frame_id=torch.tensor([ref_id], dtype=torch.long),
        core_history_frame_id=torch.tensor([h_ids], dtype=torch.long),
        frame0_coordinate=cur.clone(),
        frame0_coordinate_mask=mask_t,
        time_interval=float(dt_ns),
        use_time_attn=torch.tensor(True),
        _core_full_runtime_audit=True,
    )
    return f


def _load_end_xyz(path: Path):
    import numpy as np
    import torch

    p = Path(path).resolve()
    if p.suffix == ".pt":
        d = torch.load(p, map_location="cpu", weights_only=True)
        feat = d["features"] if isinstance(d, dict) and "features" in d else d
        arr = feat["core_current_xyz"][0].detach().cpu().numpy()
    elif p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        key = (
            "positions_all_atoms"
            if "positions_all_atoms" in z.files
            else ("positions" if "positions" in z.files else z.files[0])
        )
        arr = np.asarray(z[key], dtype=np.float32)
    else:
        arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected endpoint coordinates of shape (N_atom, 3), got {arr.shape} from {p}")
    return arr


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lq-molecule-predict",
        description="LQ-molecule 1.0.0 all-atom dynamics, state bridging and force-field guided inference.",
    )
    p.add_argument("case_pos", nargs="?", default=None, help="Optional case ID when --task-root or LQ_MOLECULE_TASK_ROOT is set.")
    p.add_argument(
        "--model-dir",
        default=None,
        help="Local pretrained directory or Hugging Face Hub repo ID (default: local weights/ or LingQiongAILab/LQ-Molecule).",
    )
    p.add_argument("--case", default=None, help="Case ID under <task-root>/tasks/<case>.json.")
    p.add_argument(
        "--task-root",
        default=os.environ.get("LQ_MOLECULE_TASK_ROOT"),
        help="Workspace directory containing tasks/, inputs/, chemistry/, parameters/, and jobs/.",
    )
    p.add_argument("--input-pt", default=None, help="Explicit path to input.pt (single-case mode).")
    p.add_argument(
        "--rna-case-dir",
        default=None,
        help="RNA case directory containing input_features.pt, canonical_coordinates.npy, coordinate_mask.npy, and canonical_bonds.npy.",
    )
    p.add_argument("--anchor-frame", type=int, default=0, help="Starting frame index when using --rna-case-dir (default: 0).")
    p.add_argument("--bundle", default=None, help="Explicit path to chemistry/<case> directory (required for force-field guided mode).")
    p.add_argument("--parameters", default=None, help="Explicit path to parameters/<case>.npz (required for force-field guided mode).")
    p.add_argument("--repair-mapping", default=None, help="Explicit path to repair_mapping.npz (required for force-field guided mode).")
    p.add_argument("--anchor-npz", default=None, help="Optional path to anchor.npz metadata template.")
    p.add_argument("--out-dir", default=None, help="Output directory for trajectory and quality receipts.")
    p.add_argument("--future-frames", type=int, default=None, help="Number of frames to generate (default: task JSON or 40).")
    p.add_argument("--dt-ns", type=float, default=None, help="Frame interval in nanoseconds (default: task JSON or 1.0, or 0.5 for RNA).")
    p.add_argument("--seed", type=int, default=None, help="Random seed (default: task JSON or 101).")
    p.add_argument("--gpu", type=int, default=None, help="GPU index on current host (sets CUDA_VISIBLE_DEVICES if specified).")
    p.add_argument("--workers", type=int, default=8, help="Number of CPU OpenMM worker processes for OpenMM force-field repair (default: 8).")
    p.add_argument("--physics-python", default=None, help="Path to OpenMM Python executable for OpenMM force-field repair workers.")
    p.add_argument("--policy-json", default=None, help="Optional override for WINDOW_POLICY.json.")
    p.add_argument("--guide-json", default=None, help="Optional override for GUIDE_CONFIG.json.")
    p.add_argument(
        "--direction",
        choices=("forward", "backward", "interpolate"),
        default="forward",
        help="Temporal inference mode: forward forecasting, backward retrodiction, or 21-frame endpoint interpolation.",
    )
    p.add_argument(
        "--end-xyz",
        default=None,
        help="Endpoint coordinate file (.npy / .npz / .pt) required when --direction interpolate is selected.",
    )
    p.add_argument(
        "--coldstart-mode",
        choices=("micro_lag", "raw_zero"),
        default="micro_lag",
        help="History conditioning strategy when starting from a single initial structure (default: micro_lag).",
    )
    p.add_argument("--neural-only", dest="no_guidance", action="store_true", help="Run pure neural inference without OpenMM force-field guidance/repair (auto-enabled for RNA).")
    p.add_argument("--no-guidance", dest="no_guidance", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--score-only", default=None, help="Validate an existing trajectory_guided.npz via trajectory_scoring.load_trajectory and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = resolve_repo_root()

    if args.score_only:
        phys_dir = str(resolve_physics_dir().resolve())
        if phys_dir not in sys.path:
            sys.path.insert(0, phys_dir)
        from trajectory_scoring import load_trajectory

        checked = load_trajectory(Path(args.score_only).resolve())
        summary = {
            "status": "VALID_GUIDED_TRAJECTORY",
            "path": str(Path(args.score_only).resolve()),
            "total_frames": int(len(checked["positions"])),
            "accepted_prediction_frames": int(checked["prediction_valid_mask"].sum()),
            "held_frames": int((checked["frame_status"] == "HELD").sum()),
            "dynamics_segments": checked["dynamics_segments"],
            "n_segments": len(checked["dynamics_segments"]),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cid = args.case or args.case_pos
    task_meta: dict = {}
    stop_file: Path | None = None
    input_pt: Path | None = None
    bundle_dir: Path | None = None
    param_path: Path | None = None
    mapping_path: Path | None = None
    anchor_npz: Path | None = None

    if args.rna_case_dir:
        if not args.out_dir:
            raise SystemExit("--out-dir is required when using --rna-case-dir.")
        out_dir = Path(args.out_dir)
        args.no_guidance = True
    elif args.task_root and cid:
        troot = Path(args.task_root).resolve()
        stop_file = troot / "STOP"
        task_json = troot / "tasks" / f"{cid}.json"
        if task_json.is_file():
            task_meta = json.loads(task_json.read_text(encoding="utf-8"))
        inp_dir = troot / "inputs" / cid
        input_pt = Path(args.input_pt) if args.input_pt else (inp_dir / "input.pt")
        bundle_dir = Path(args.bundle) if args.bundle else (troot / "chemistry" / cid)
        param_path = Path(args.parameters) if args.parameters else (troot / "parameters" / f"{cid}.npz")
        mapping_path = Path(args.repair_mapping) if args.repair_mapping else (inp_dir / "repair_mapping.npz")
        anchor_npz = Path(args.anchor_npz) if args.anchor_npz else (inp_dir / "anchor.npz")
        out_dir = Path(args.out_dir) if args.out_dir else (troot / "jobs" / cid)
    else:
        if not args.input_pt or not args.out_dir:
            raise SystemExit(
                "Specify (--task-root <DIR> --case <CID>), (--rna-case-dir <DIR> --out-dir <DIR>), or (--input-pt <FILE> --out-dir <DIR>)."
            )
        input_pt = Path(args.input_pt)
        out_dir = Path(args.out_dir)
        inp_parent = input_pt.resolve().parent
        bundle_dir = Path(args.bundle) if args.bundle else None
        param_path = Path(args.parameters) if args.parameters else None
        mapping_path = Path(args.repair_mapping) if args.repair_mapping else (inp_parent / "repair_mapping.npz")
        anchor_npz = Path(args.anchor_npz) if args.anchor_npz else (inp_parent / "anchor.npz")

    default_dt = 0.5 if args.rna_case_dir else 1.0
    future_frames = int(args.future_frames if args.future_frames is not None else task_meta.get("future_frames", 40))
    dt_ns = float(args.dt_ns if args.dt_ns is not None else task_meta.get("dt_ns", default_dt))
    seed = int(args.seed if args.seed is not None else task_meta.get("seed", 101))
    out_dir = out_dir.resolve()

    import torch
    from .model.assembler import load_pretrained_model
    from .sampler_schedules import prepare_static_features
    from .guided_runtime import (
        run_guided_rollout,
        run_interpolation_rollout,
        run_neural_rollout,
    )

    torch.set_num_threads(2)
    device = "cuda:0"

    model, _ = load_pretrained_model(args.model_dir, device=device, deterministic=True)
    if args.rna_case_dir:
        pack = {}
        cpu_feat = _build_features_from_rna_case_dir(
            Path(args.rna_case_dir),
            anchor_frame=args.anchor_frame,
            dt_ns=dt_ns,
            direction=args.direction,
        )
        features = _move_features_to_device(cpu_feat, device)
    else:
        assert input_pt is not None
        raw_pack = torch.load(input_pt, map_location="cpu", weights_only=True)
        if isinstance(raw_pack, dict) and "features" in raw_pack:
            pack = raw_pack
            features = _move_features_to_device(raw_pack["features"], device)
        else:
            pack = {}
            features = _move_features_to_device(raw_pack, device)
        features.pop("core_cache_metadata", None)

    features = prepare_static_features(model, pack, features)

    if args.direction == "interpolate":
        if not args.end_xyz:
            raise ValueError("--end-xyz <FILE> is required when --direction interpolate is selected.")
        end_xyz = _load_end_xyz(Path(args.end_xyz))
        result = run_interpolation_rollout(
            model=model,
            features=features,
            end_xyz=end_xyz,
            dt_ns=dt_ns,
            out_dir=out_dir,
            seed=seed,
            coldstart_mode=args.coldstart_mode,
        )
    elif args.no_guidance or args.direction == "backward":
        result = run_neural_rollout(
            model=model,
            features=features,
            future_frames=future_frames,
            dt_ns=dt_ns,
            out_dir=out_dir,
            seed=seed,
            coldstart_mode=args.coldstart_mode,
            direction=args.direction,
        )
    else:
        if bundle_dir is None or param_path is None or mapping_path is None:
            raise ValueError(
                "Force-field guided mode requires --bundle, --parameters, and --repair-mapping (or --task-root with standard layout)."
            )
        result = run_guided_rollout(
            model=model,
            features=features,
            future_frames=future_frames,
            dt_ns=dt_ns,
            out_dir=out_dir,
            bundle_dir=bundle_dir,
            parameter_path=param_path,
            repair_mapping_path=mapping_path,
            anchor_npz_path=anchor_npz if (anchor_npz and anchor_npz.is_file()) else None,
            policy_path=Path(args.policy_json) if args.policy_json else None,
            guide_config_path=Path(args.guide_json) if args.guide_json else None,
            release_root=repo_root,
            physics_python=args.physics_python,
            workers=args.workers,
            seed=seed,
            coldstart_mode=args.coldstart_mode,
            stop_file=stop_file,
        )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
