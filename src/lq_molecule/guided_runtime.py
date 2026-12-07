"""Force-field guidance, transactional window recovery, HELD fallback, and segment-safe trajectory export."""
from __future__ import annotations

from functools import wraps
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .hub import resolve_physics_dir, resolve_runtime_assets_dir
from .model.assembler import resolve_release_root
from .model.fast_slow_memory import apply_micro_lag_coldstart
from .sampler_schedules import (
    FUTURE_WINDOW_FRAMES,
    INFERENCE_LOCK,
    RolloutState,
    build_sampling_plan,
    install_guided_sampler,
    predict_interpolated_window,
    predict_window,
    prepare_backward_features,
    seed_all,
)


def atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _isolated_output(run):
    @wraps(run)
    def wrapped(*, out_dir, **kwargs):
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        lock = out_dir / ".inference.lock"
        with lock.open("x"):
            pass
        try:
            stale_outputs = {
                "RESULT.json", "QUALITY.json", "PROGRESS.json", "TRACE.json",
                "INITIAL_ANCHOR.json", "FAILED.json", "trajectory.npz",
                "trajectory_guided.npz", "prediction.npy",
            }
            if any(
                path.name in stale_outputs
                or path.name.startswith(("GUIDANCE_", "FEEDBACK_", "RECOVERY_", "repair_session_"))
                for path in out_dir.iterdir()
            ):
                raise FileExistsError(f"Output directory already contains prior rollout artifacts: {out_dir}")
            with INFERENCE_LOCK, torch.no_grad():
                try:
                    return run(out_dir=out_dir, **kwargs)
                except Exception:
                    atomic_write_json(out_dir / "FAILED.json", {"error": traceback.format_exc()})
                    raise
        finally:
            lock.unlink()

    return wrapped


def resolve_physics_python(release_root: Path, explicit_python: str | None = None) -> Path:
    """Resolves the OpenMM-capable Python interpreter for physics repair workers."""
    candidates: list[Path] = []
    if explicit_python:
        candidates.append(Path(explicit_python))
    for env_key in ("LQ_MOLECULE_PHYSICS_PYTHON",):
        env_py = os.environ.get(env_key)
        if env_py:
            candidates.append(Path(env_py))
    candidates.append(Path(sys.executable))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Could not locate an OpenMM Python interpreter. Pass --physics-python /path/to/python or set LQ_MOLECULE_PHYSICS_PYTHON."
    )


def ensure_physics_imports(release_root: Path, physics_python: Path) -> dict:
    """Configures bundled physics solver and OpenMM environment paths and returns runtime symbols."""
    phys_dir = resolve_physics_dir().resolve()
    shim_dir = (phys_dir / "py_shim").resolve()
    complex_rt_dir = (phys_dir / "runtimes/runtime_complex").resolve()
    phys_env = physics_python.resolve().parents[1]

    ld_parts = [str(p) for p in (phys_env / "lib", phys_env / "targets/x86_64-linux/lib") if p.is_dir()]
    ld_prev = os.environ.get("LD_LIBRARY_PATH", "")
    for part in reversed(ld_parts):
        if part not in ld_prev.split(":"):
            ld_prev = f"{part}:{ld_prev}" if ld_prev else part
    if ld_prev:
        os.environ["LD_LIBRARY_PATH"] = ld_prev

    for plug_cand in (
        phys_env / "lib/plugins",
        phys_env / "lib/python3.11/site-packages/OpenMM.libs/lib/plugins",
        phys_env / "lib/python3.12/site-packages/OpenMM.libs/lib/plugins",
    ):
        if plug_cand.is_dir():
            os.environ["OPENMM_PLUGIN_DIR"] = str(plug_cand)
            break

    os.environ["OPENMM_CPU_THREADS"] = "1"
    os.environ["LQ_PHYSICS_RUNTIME_ROOT"] = str(complex_rt_dir)

    py_prev = os.environ.get("PYTHONPATH", "")
    needed_pp = [str(p) for p in (phys_dir, shim_dir) if str(p) not in py_prev.split(":")]
    if needed_pp:
        os.environ["PYTHONPATH"] = ":".join(needed_pp + ([py_prev] if py_prev else []))
    for p_str in (str(phys_dir), str(shim_dir)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)

    from fast_client import BinaryService
    from final_guide import DenoiseFinalGuide
    from window_policy import NoSafeAnchor, RepairFailure, WindowBudgetExpired, recover_window, scoring_segments
    from trajectory_scoring import load_trajectory
    from repair_session import RepairSession
    from rollout_state import Quality, hold, restore, snapshot

    class ManagedRepairSession(RepairSession):
        """Manages OpenMM repair worker subprocess pool with configurable worker count."""

        def __init__(self, python, server, bundle, out, timeout, workers: int = 8):
            super().__init__(python, server, bundle, out, timeout)
            self.workers = max(2, int(workers))

        def request(self, payload):
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise WindowBudgetExpired("Window wall-time budget exhausted")
            try:
                if self.service is None:
                    self.serial += 1
                    folder = self.out / ("repair_session_%03d" % self.serial)
                    folder.mkdir(parents=True, exist_ok=True)
                    self.service = BinaryService(
                        *self.args,
                        folder,
                        workers=self.workers,
                        timeout=min(self.timeout, remaining),
                    )
                self.service.timeout = min(self.timeout, max(0.001, self.deadline - time.monotonic()))
                if payload.get("operation") == "inspect_anchor":
                    from openmm_runner import OpenMMRepairService

                    return OpenMMRepairService.request(self.service, payload)
                self.service.composite_soft_max_move_A = self.composite_soft_max_move_A
                return self.service.request(payload)
            except (TimeoutError, BrokenPipeError, EOFError) as error:
                self.close()
                raise RepairFailure(str(error)) from error
            except RepairFailure:
                self.close()
                raise
            except RuntimeError as error:
                self.close()
                if str(error).startswith("OpenMM repair service exited unexpectedly"):
                    raise RepairFailure(str(error)) from error
                raise

    return dict(
        ManagedRepairSession=ManagedRepairSession,
        DenoiseFinalGuide=DenoiseFinalGuide,
        recover_window=recover_window,
        RepairFailure=RepairFailure,
        WindowBudgetExpired=WindowBudgetExpired,
        NoSafeAnchor=NoSafeAnchor,
        scoring_segments=scoring_segments,
        snapshot=snapshot,
        restore=restore,
        hold=hold,
        Quality=Quality,
        load_trajectory=load_trajectory,
        paired_service_path=phys_dir / "paired_service.py",
    )


def _adapt_profiles_and_guide(policy: dict, guide_config: dict, n_step: int) -> tuple[list[list[int]], dict]:
    shift = int(n_step) - 20
    profiles = [
        [int(s) + shift for s in prof if int(s) + shift >= 1]
        for prof in policy["profiles"][: policy["max_window_attempts"]]
    ]
    gcfg = dict(guide_config)
    gcfg["steps"] = [int(s) + shift for s in guide_config["steps"] if int(s) + shift >= 1]
    return profiles, gcfg


@_isolated_output
def run_guided_rollout(
    *,
    model,
    features: dict[str, torch.Tensor],
    future_frames: int,
    dt_ns: float,
    out_dir: Path,
    bundle_dir: Path,
    parameter_path: Path,
    repair_mapping_path: Path,
    anchor_npz_path: Path | None = None,
    policy_path: Path | None = None,
    guide_config_path: Path | None = None,
    release_root: Path | None = None,
    physics_python: str | None = None,
    workers: int = 8,
    seed: int = 101,
    coldstart_mode: str = "micro_lag",
    corr_rho: float = 0.0,
    stop_file: Path | None = None,
) -> dict:
    """Runs force-field guided trajectory generation with transactional window rollback and HELD safety."""
    root = resolve_release_root(release_root)
    phys_py = resolve_physics_python(root, physics_python)
    rt = ensure_physics_imports(root, phys_py)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(bundle_dir).resolve()
    parameter_path = Path(parameter_path).resolve()
    repair_mapping_path = Path(repair_mapping_path).resolve()

    if not (bundle_dir / "topology.npz").is_file() or not (bundle_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"Incomplete chemistry bundle (expected topology.npz and metadata.json): {bundle_dir}")
    if not parameter_path.is_file():
        raise FileNotFoundError(f"Missing soft-guidance parameters: {parameter_path}")
    if not repair_mapping_path.is_file():
        raise FileNotFoundError(f"Missing repair_mapping.npz: {repair_mapping_path}")

    assets_dir = resolve_runtime_assets_dir(root)
    policy_file = Path(policy_path) if policy_path else (assets_dir / "WINDOW_POLICY.json")
    guide_file = Path(guide_config_path) if guide_config_path else (assets_dir / "GUIDE_CONFIG.json")
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    guide_config = json.loads(guide_file.read_text(encoding="utf-8"))

    mask_np = features["core_atom_mask"][0].detach().cpu().numpy().astype(bool)
    perm = np.load(repair_mapping_path)["perm"]
    if sorted(perm.tolist()) != list(range(int(mask_np.sum()))):
        raise ValueError("repair_mapping.npz permutation does not match observed atom count in core_atom_mask")
    anchor_meta = dict(np.load(anchor_npz_path)) if (anchor_npz_path and Path(anchor_npz_path).is_file()) else {}

    features = dict(features)
    dev = features["core_current_xyz"].device
    features["core_target_dt_ns"] = torch.tensor([float(dt_ns)], device=dev, dtype=torch.float64)
    state = RolloutState(features, overlap_frames=0, adaptive_history_span=440)
    init_anchor_t = state.outputs[0].detach().clone()
    start_frame = int(state.origin)
    target_out_frames = 1 + int(future_frames)

    service = rt["ManagedRepairSession"](
        str(phys_py),
        rt["paired_service_path"],
        bundle_dir,
        out_dir,
        policy["repair_timeout_s"],
        workers=workers,
    )
    quality = rt["Quality"]()
    safe_anchor = False
    t0 = time.monotonic()
    seed_all(int(seed))

    try:
        service.deadline = time.monotonic() + float(policy["repair_timeout_s"])
        try:
            init_xyz_heavy = state.outputs[0].detach().cpu().numpy()[mask_np][perm].tolist()
            initial_rec = service.request({"operation": "inspect_anchor", "xyz_A": init_xyz_heavy})
            safe_anchor = initial_rec.get("status") == "PASS"
            atomic_write_json(out_dir / "INITIAL_ANCHOR.json", initial_rec)
        except rt["RepairFailure"] as err:
            atomic_write_json(out_dir / "INITIAL_ANCHOR.json", {"status": "UNVERIFIED", "error": str(err)})

        win_idx = 0
        while len(state.outputs) < target_out_frames:
            rem_frames = target_out_frames - len(state.outputs)
            take = min(FUTURE_WINDOW_FRAMES, rem_frames)
            start_index = int(state.index)

            def _check_alive():
                if stop_file is not None and stop_file.exists():
                    raise RuntimeError("USER_STOP")

            def _attempt(profile, deadline):
                service.deadline = deadline
                cond = rt["Quality"].mask_history(quality, state.condition(features))
                if coldstart_mode == "micro_lag" and not bool(cond["core_history_valid"].any()):
                    cond = apply_micro_lag_coldstart(cond)

                plan = build_sampling_plan(
                    cond,
                    init_anchor_xyz=init_anchor_t,
                    cur_xyz=cond["core_current_xyz"][0],
                    dt_ns=float(dt_ns),
                    corr_rho=float(corr_rho),
                    corr_ell_A=8.0,
                )
                n_step = int(plan["n_step"])
                shift = n_step - 20
                prof_shifted = [int(s) + shift for s in profile if int(s) + shift >= 1]
                _, gcfg_shifted = _adapt_profiles_and_guide(policy, guide_config, n_step)

                with model.configs.unlocked():
                    model.configs.coarse_interval = float(dt_ns)
                    model.configs.sample_diffusion.N_step = n_step
                    model.configs.sample_diffusion.noise_scale_lambda = float(plan["lam_prot"])
                    model.configs.sample_diffusion.step_scale_eta = float(plan["eta"])
                    model.configs.history_t = float(plan["history_t"])

                guide = rt["DenoiseFinalGuide"](
                    service,
                    mask_np,
                    prof_shifted,
                    n_step,
                    guidance_mode="full",
                    heavy_order_perm=perm,
                    parameter_path=parameter_path,
                    config=gcfg_shifted,
                )
                guide.reset_window()

                def _on_alarm(signum, frame):
                    raise rt["WindowBudgetExpired"]("Window time budget exhausted")

                prev_sig = signal.signal(signal.SIGALRM, _on_alarm)
                signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
                try:
                    with install_guided_sampler(guide, plan) as rec:
                        pred = predict_window(model, cond, dt_ns=float(dt_ns), n_step=n_step)
                    assert guide.denoise_step == n_step, (guide.denoise_step, n_step)
                    state.append(pred, take)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    signal.signal(signal.SIGALRM, prev_sig)

                atomic_write_json(out_dir / f"GUIDANCE_{win_idx:03d}.json", rec)
                atomic_write_json(
                    out_dir / f"FEEDBACK_{win_idx:03d}.json",
                    {
                        "window": win_idx,
                        "current_frame": start_index,
                        "history_ids": cond["core_history_frame_id"].cpu().tolist(),
                        "history_valid": cond["core_history_valid"].cpu().tolist(),
                        "future_reference_access": False,
                        "context_degraded": bool(quality.had_gap),
                    },
                )
                return rec

            events: list[dict] = []

            def _on_event(record):
                events.append(record)
                atomic_write_json(out_dir / f"RECOVERY_{win_idx:03d}.json", {"window": win_idx, "events": events})
                if record.get("status") == "REPAIR_FAILED":
                    service.close()

            outcome = rt["recover_window"](
                policy["profiles"][: policy["max_window_attempts"]],
                lambda: rt["snapshot"](state),
                lambda saved: rt["restore"](state, saved),
                _attempt,
                lambda: rt["hold"](state, take, safe_anchor),
                _check_alive,
                float(policy["window_timeout_s"]),
                on_event=_on_event,
            )
            quality.append(outcome["status"], take, start_index)
            if outcome["status"] != "HELD":
                safe_anchor = True

            xyz_now = torch.stack(state.outputs).float().cpu().numpy()
            pos_masked = xyz_now[:, mask_np]
            traj_dict = dict(anchor_meta)
            traj_dict.update(
                positions=pos_masked,
                time_ns=(float(start_frame) + np.arange(len(pos_masked), dtype=np.float64)) * float(dt_ns),
                **quality.arrays(),
            )
            tmp_npz = out_dir / "trajectory_guided.tmp.npz"
            np.savez_compressed(tmp_npz, **traj_dict)
            tmp_npz.replace(out_dir / "trajectory_guided.npz")

            dyn_segs = rt["scoring_segments"](quality.valid, quality.segment, quality.context)
            atomic_write_json(
                out_dir / "QUALITY.json",
                {
                    "schema": "LQ-molecule/1",
                    "version": policy["version"],
                    "frame_status": quality.status,
                    "prediction_valid_mask": quality.valid,
                    "segment_id": quality.segment,
                    "context_degraded": quality.context,
                    "default_dynamics_segments": dyn_segs,
                    "held_frames": int(quality.status.count("HELD")),
                    "recovered_frames": int(quality.status.count("RECOVERED")),
                    "accepted_frames": int(sum(quality.valid)),
                    "initial_is_prediction": False,
                },
            )
            atomic_write_json(
                out_dir / "PROGRESS.json",
                {
                    "windows": win_idx + 1,
                    "frames": len(pos_masked),
                    "future_frames": len(pos_masked) - 1,
                    "target_future_frames": int(future_frames),
                    "accepted_frames": int(sum(quality.valid)),
                    "held_frames": int(quality.status.count("HELD")),
                    "seconds": round(time.monotonic() - t0, 2),
                },
            )
            print(f"WINDOW_COMPLETE window={win_idx + 1} status={outcome['status']}", flush=True)
            win_idx += 1

        atomic_write_json(out_dir / "TRACE.json", state.trace)
        checked = rt["load_trajectory"](out_dir / "trajectory_guided.npz")
        xyz_full = torch.stack(state.outputs).float().cpu().numpy()
        if int(quality.status.count("HELD")) == 0:
            np.save(out_dir / "prediction.npy", xyz_full)

        case_status = (
            "COMPLETED_WITH_GAPS"
            if quality.had_gap
            else ("COMPLETED_RECOVERED" if "RECOVERED" in quality.status else "COMPLETED")
        )
        result = {
            "status": case_status,
            "future_frames": int(future_frames),
            "accepted_frames": int(sum(quality.valid)),
            "recovered_frames": int(quality.status.count("RECOVERED")),
            "held_frames": int(quality.status.count("HELD")),
            "dynamics_segments": checked["dynamics_segments"],
            "dt_ns": float(dt_ns),
            "seed": int(seed),
            "seconds": round(time.monotonic() - t0, 2),
            "trajectory_npz": str(out_dir / "trajectory_guided.npz"),
            "quality_json": str(out_dir / "QUALITY.json"),
            "prediction_npy": None if quality.had_gap else str(out_dir / "prediction.npy"),
        }
        atomic_write_json(out_dir / "RESULT.json", result)
        return result
    finally:
        service.close()


@_isolated_output
def run_neural_rollout(
    *,
    model,
    features: dict[str, torch.Tensor],
    future_frames: int,
    dt_ns: float,
    out_dir: Path,
    seed: int = 101,
    coldstart_mode: str = "micro_lag",
    corr_rho: float = 0.0,
    direction: str = "forward",
) -> dict:
    """Runs pure neural multi-window rollout (supports forward/backward directions across protein, ligand, and RNA)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if direction == "backward":
        features = prepare_backward_features(features, dt_ns=float(dt_ns))
    else:
        features = dict(features)
        dev = features["core_current_xyz"].device
        features["core_target_dt_ns"] = torch.tensor([float(dt_ns)], device=dev, dtype=torch.float64)

    state = RolloutState(features, overlap_frames=0, adaptive_history_span=440)
    init_anchor_t = state.outputs[0].detach().clone()
    start_time_ns = float(features["core_current_time_ns"][0].item())
    target_out_frames = 1 + int(future_frames)
    mask_np = features["core_atom_mask"][0].detach().cpu().numpy().astype(bool)

    seed_all(int(seed))
    t0 = time.monotonic()
    win_idx = 0
    last_schedule = "auto"
    while len(state.outputs) < target_out_frames:
        rem_frames = target_out_frames - len(state.outputs)
        take = min(FUTURE_WINDOW_FRAMES, rem_frames)
        cond = state.condition(features)
        if coldstart_mode == "micro_lag" and not bool(cond["core_history_valid"].any()):
            cond = apply_micro_lag_coldstart(cond)

        plan = build_sampling_plan(
            cond,
            init_anchor_xyz=init_anchor_t,
            cur_xyz=cond["core_current_xyz"][0],
            dt_ns=float(dt_ns),
            corr_rho=float(corr_rho),
            corr_ell_A=8.0,
        )
        last_schedule = plan["schedule"]
        n_step = int(plan["n_step"])
        with model.configs.unlocked():
            model.configs.coarse_interval = float(dt_ns)
            model.configs.sample_diffusion.N_step = n_step
            model.configs.sample_diffusion.noise_scale_lambda = float(plan["lam_prot"])
            model.configs.sample_diffusion.step_scale_eta = float(plan["eta"])
            model.configs.history_t = float(plan["history_t"])

        with install_guided_sampler(None, plan):
            pred = predict_window(model, cond, dt_ns=float(dt_ns), n_step=n_step)
        state.append(pred, take)
        win_idx += 1

    xyz_full = torch.stack(state.outputs).float().cpu().numpy()
    step_sign = -1.0 if direction == "backward" else 1.0
    rel_times = step_sign * np.arange(len(xyz_full), dtype=np.float64) * float(dt_ns)
    np.save(out_dir / "prediction.npy", xyz_full)
    np.savez_compressed(
        out_dir / "trajectory.npz",
        positions=xyz_full[:, mask_np],
        positions_all_atoms=xyz_full,
        atom_mask=mask_np,
        time_ns=start_time_ns + rel_times,
        direction=np.asarray(direction),
    )
    result = {
        "status": "COMPLETED",
        "mode": "neural_only",
        "direction": direction,
        "schedule": last_schedule,
        "windows": win_idx,
        "future_frames": int(future_frames),
        "dt_ns": float(dt_ns),
        "seed": int(seed),
        "seconds": round(time.monotonic() - t0, 2),
        "prediction_npy": str(out_dir / "prediction.npy"),
        "trajectory_npz": str(out_dir / "trajectory.npz"),
    }
    atomic_write_json(out_dir / "RESULT.json", result)
    return result


@_isolated_output
def run_interpolation_rollout(
    *,
    model,
    features: dict[str, torch.Tensor],
    end_xyz: np.ndarray | torch.Tensor,
    dt_ns: float,
    out_dir: Path,
    seed: int = 101,
    coldstart_mode: str = "micro_lag",
    corr_rho: float = 0.0,
) -> dict:
    """Generates a 21-frame endpoint-anchored transition pathway (`19` interpolated inner frames)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    features = dict(features)
    dev = features["core_current_xyz"].device
    features["core_target_dt_ns"] = torch.tensor([float(dt_ns)], device=dev, dtype=torch.float64)

    state = RolloutState(features, overlap_frames=0)
    cond = state.condition(features)
    if coldstart_mode == "micro_lag" and not bool(cond["core_history_valid"].any()):
        cond = apply_micro_lag_coldstart(cond)

    init_anchor_t = state.outputs[0].detach().clone()
    plan = build_sampling_plan(
        cond,
        init_anchor_xyz=init_anchor_t,
        cur_xyz=cond["core_current_xyz"][0],
        dt_ns=float(dt_ns),
        corr_rho=float(corr_rho),
        corr_ell_A=8.0,
    )
    end_t = torch.as_tensor(end_xyz, dtype=torch.float32, device=dev)
    mask_np = features["core_atom_mask"][0].detach().cpu().numpy().astype(bool)
    start_time_ns = float(features["core_current_time_ns"][0].item())

    seed_all(int(seed))
    t0 = time.monotonic()
    xyz_t = predict_interpolated_window(model, cond, end_t, dt_ns=float(dt_ns), plan=plan)
    xyz_full = xyz_t.detach().cpu().numpy()

    np.save(out_dir / "prediction.npy", xyz_full)
    np.savez_compressed(
        out_dir / "trajectory.npz",
        positions=xyz_full[:, mask_np],
        positions_all_atoms=xyz_full,
        atom_mask=mask_np,
        time_ns=start_time_ns + np.arange(len(xyz_full), dtype=np.float64) * float(dt_ns),
        direction=np.asarray("interpolate"),
    )
    result = {
        "status": "COMPLETED",
        "mode": "endpoint_interpolation",
        "schedule": plan["schedule"],
        "total_frames": int(len(xyz_full)),
        "interpolated_inner_frames": int(len(xyz_full) - 2),
        "dt_ns": float(dt_ns),
        "seed": int(seed),
        "seconds": round(time.monotonic() - t0, 2),
        "prediction_npy": str(out_dir / "prediction.npy"),
        "trajectory_npz": str(out_dir / "trajectory.npz"),
    }
    atomic_write_json(out_dir / "RESULT.json", result)
    return result
