#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Certified OpenMM GAFF-2.11 / Amber ff14SB subprocess service and step guidance."""
from __future__ import annotations

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

DEFAULT_PHYSICS_RUNTIME_ROOT = Path(
    os.environ.get("LQ_PHYSICS_RUNTIME_ROOT", str(Path(__file__).resolve().parent / "runtimes/runtime_complex"))
)


def detect_physics_python(explicit_python: str | Path | None = None) -> str:
    """Locate a Python interpreter with OpenMM >= 8.0 installed."""
    candidates = []
    if explicit_python:
        candidates.append(str(explicit_python))
    if os.environ.get("LQ_MOLECULE_PHYSICS_PYTHON"):
        candidates.append(os.environ["LQ_MOLECULE_PHYSICS_PYTHON"])
    candidates.extend([
        sys.executable,
        shutil.which("python3") or "",
    ])
    seen = set()
    for cand in candidates:
        if not cand or cand in seen or not Path(cand).is_file():
            continue
        seen.add(cand)
        rc = subprocess.run(
            [cand, "-c", "import openmm, numpy, scipy"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0:
            return cand
    raise RuntimeError(
        "Could not auto-detect a Python environment with 'openmm', 'numpy', and 'scipy'. "
        "Please pass --physics-python /path/to/openmm_env/bin/python (or set LQ_MOLECULE_PHYSICS_PYTHON)."
    )


class OpenMMRepairService:
    """JSON-RPC subprocess client for the persistent OpenMM repair worker pool."""

    def __init__(
        self,
        physics_python: str,
        server_py: Path,
        bundle: Path,
        out_dir: Path,
        workers: int = 8,
        physics_runtime_root: Path = DEFAULT_PHYSICS_RUNTIME_ROOT,
        timeout: int = 7200,
    ):
        self.timeout = timeout
        self.proc = None
        self.buffer = b""
        logs = out_dir / "physics_logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.log_path = logs / f"physics_service_{os.getpid()}_{time.time_ns()}.log"
        env = dict(os.environ)
        env["GEOMETRY_JOB"] = str(out_dir.resolve())
        env["LQ_PHYSICS_RUNTIME_ROOT"] = str(physics_runtime_root.resolve())
        cmd = [
            str(physics_python),
            "-u",
            str(server_py),
            "--bundle",
            str(bundle),
            "--backend",
            "gaff2",
            "--device",
            "cpu",
            "--workers",
            str(workers),
            "--physics-runtime-root",
            str(physics_runtime_root),
        ]
        try:
            self.log_fh = self.log_path.open("wb")
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log_fh,
                env=env,
                start_new_session=True,
                bufsize=0,
            )
            resp = self._read()
            if resp.get("status") != "READY":
                raise RuntimeError(f"OpenMM repair service failed to start: {resp}")
        except BaseException:
            self.close()
            raise

    def _read(self) -> dict:
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self.buffer:
            rem = deadline - time.monotonic()
            if rem <= 0 or not select.select([self.proc.stdout], [], [], rem)[0]:
                raise TimeoutError(f"OpenMM repair service timeout; check log {self.log_path}")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"OpenMM repair service exited unexpectedly; check log {self.log_path}")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        val = json.loads(line)
        if val.get("status") == "ERROR":
            if val.get("recoverable") is True:
                from window_policy import RepairFailure

                raise RepairFailure(val.get("error", "repair infeasible"))
            raise RuntimeError(f"OpenMM repair server error: {val.get('error')}\n{val.get('traceback', '')}")
        return val

    def request(self, payload: dict) -> dict:
        data = (json.dumps(payload, allow_nan=False) + "\n").encode()
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        return self._read()

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for s in (self.proc.stdin, self.proc.stdout):
                if s:
                    s.close()
        if getattr(self, "log_fh", None):
            self.log_fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class StrictStepGuide:
    """Applies certified OpenMM geometry and force-field repair on designated terminal denoising steps."""

    def __init__(
        self,
        service: OpenMMRepairService,
        mask: np.ndarray,
        active_steps: Iterable[int],
        n_step: int,
        guidance_mode: str = "full",
        heavy_order_perm: np.ndarray | None = None,
    ):
        self.service = service
        self.mask = np.asarray(mask, dtype=bool)
        self.active_steps = frozenset(int(s) for s in active_steps)
        self.n_step = int(n_step)
        self.guidance_mode = guidance_mode
        self.perm = heavy_order_perm
        self.inv_perm = np.argsort(heavy_order_perm) if heavy_order_perm is not None else None
        self.denoise_step = 0

    def reset_window(self) -> None:
        self.denoise_step = 0

    def correct(self, noisy, clean, proposed, sigma, observed_frame_mask=None):
        self.denoise_step += 1
        assert self.denoise_step <= self.n_step, (self.denoise_step, self.n_step)
        if self.denoise_step not in self.active_steps:
            return proposed, {"active": False, "step": self.denoise_step, "sigma": float(sigma)}

        ids = torch.as_tensor(self.mask, device=proposed.device)
        sub = proposed[..., ids, :]
        shape = sub.shape
        x = sub.detach().float().reshape(-1, shape[-2], 3).cpu().numpy()
        if self.perm is not None:
            x_in = x[:, self.perm, :]
        else:
            x_in = x

        indices = [
            i for i in range(len(x_in))
            if observed_frame_mask is None or not observed_frame_mask[i]
        ]
        use_physical = True if self.guidance_mode == "full" else (self.denoise_step == self.n_step)
        reply = self.service.request(
            {
                "xyz_A": x_in[indices].tolist(),
                "sigma": float(sigma),
                "physical": bool(use_physical),
                "method": "final",
            }
        )
        corr = np.asarray(reply["coordinates_A"], dtype=np.float32)
        assert corr.shape == x_in[indices].shape and np.isfinite(corr).all()
        budgets = np.array([r.get("chosen_heavy_budget_A", 0.15) for r in reply["receipt"]["frames"]])
        assert np.all(np.linalg.norm(corr - x_in[indices], axis=-1).max(axis=1) <= budgets + 1e-5)

        y_in = x_in.copy()
        y_in[indices] = corr
        y = y_in[:, self.inv_perm, :] if self.inv_perm is not None else y_in

        out = proposed.clone()
        out[..., ids, :] = torch.as_tensor(y, device=proposed.device, dtype=proposed.dtype).reshape(shape)
        return out, {"active": True, "step": self.denoise_step, **reply["receipt"]}
