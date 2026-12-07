"""Persistent multiprocess OpenMM geometry and energy certification worker pool."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from multiprocessing import get_context
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
import orjson

CERT = None
CAP = None


def initialize(bundle, ready):
    global CERT, CAP
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    from solver_factory import create

    CERT, CAP = create(bundle)
    ready.put(dict(pid=os.getpid(), threads=len(list(Path("/proc/self/task").iterdir()))))


def ping():
    return os.getpid()


def solve(item):
    frame, margin = item
    if not 0 <= margin <= 0.4001:
        raise ValueError("Invalid guidance displacement margin")
    CERT._composite_cap = 16.0 - float(margin) - 0.0002
    x = CAP.complete(frame) if CAP else frame
    before = CERT.geometry.quality(x)
    y, r = CERT.project_certified(x, physical=True)
    after = CERT.geometry.quality(y)
    if not (after["passed"] and after["local_physics_passed"]):
        raise RuntimeError("INFEASIBLE: geometry certification failed")
    r.update(
        composite_soft_max_move_A=float(margin),
        composite_strict_cap_A=CERT._composite_cap,
        status="PASS",
        before=before,
        after=after,
        version="1.0.0",
        release_version="1.0.0",
    )
    if CAP:
        y = y[CAP.observed]
    if not np.isfinite(y).all():
        raise RuntimeError("INFEASIBLE: nonfinite repaired coordinates")
    max_move = np.linalg.norm(y - frame, axis=1).max()
    if not (max_move <= r["chosen_heavy_budget_A"] + 1e-5 and max_move + margin <= 16.0 - 0.0001):
        raise RuntimeError("INFEASIBLE: repair displacement limit exceeded")
    return y, r


def inspect_anchor(frame):
    import torch

    x = CAP.complete(frame) if CAP else frame
    q = CERT.geometry.quality(x)
    if not (q["passed"] and q["local_physics_passed"]):
        return dict(status="UNSAFE_INITIAL_ANCHOR", quality=q)
    full = CERT.completion(torch.tensor(x, dtype=torch.float64)).numpy()
    full, _ = CERT.hydrogen_prepare(full)
    if not np.allclose(full[CERT.heavy], x, atol=1e-7, rtol=0):
        return dict(status="UNSAFE_INITIAL_ANCHOR", quality=q, heavy_coordinates_unchanged=False)
    energy, gradient = CERT.evaluate(full, verify=True)
    passed = bool(np.isfinite(energy) and np.isfinite(gradient).all())
    return dict(
        status="PASS" if passed else "UNSAFE_INITIAL_ANCHOR",
        quality=q,
        energy_eV=energy,
        heavy_coordinates_unchanged=True,
        meaning="unchanged initial structure stereochemical screen and finite full-force-field energy; not a generated prediction",
    )


def default(v):
    return v.tolist() if isinstance(v, np.ndarray) else v.item()


def main():
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--backend")
    ap.add_argument("--device")
    ap.add_argument("--physics-runtime-root")
    a = ap.parse_args()
    count = a.workers or 8
    folder = Path(os.environ["GEOMETRY_JOB"])
    out = folder / "proposals"
    out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    ready = ctx.Queue()
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=count, mp_context=ctx, initializer=initialize, initargs=(a.bundle, ready)) as pool:
        futures = [pool.submit(ping) for _ in range(count)]
        workers = [ready.get(timeout=600) for _ in range(count)]
        for f in futures:
            f.result()
        startup = dict(workers=workers, worker_count=count, seconds=time.monotonic() - start, method="spawn_eager")
        (folder / "REPAIR_STARTUP.json").write_text(json.dumps(startup, indent=2))
        print(json.dumps(dict(status="READY", startup=startup)), flush=True)
        for call, line in enumerate(sys.stdin, 1):
            req = json.loads(line)
            if req.get("stop"):
                break
            tic = time.monotonic()
            try:
                if req.get("operation") == "inspect_anchor":
                    result = pool.submit(inspect_anchor, np.asarray(req["xyz_A"], float)).result()
                    print(json.dumps(result, default=default), flush=True)
                    continue
                if req["physical"] is not True:
                    raise ValueError("Physical verification is required")
                x = (
                    np.load(req["input_npy"], allow_pickle=False).astype(float, copy=False)
                    if "input_npy" in req
                    else np.asarray(req["xyz_A"], float)
                )
                margins = req["composite_soft_max_move_A"]
                if len(margins) != len(x):
                    raise ValueError("Expected one displacement margin per frame")
                pairs = list(pool.map(solve, zip(x, margins)))
                y = np.asarray([p[0] for p in pairs])
                receipts = [p[1] for p in pairs]
                np.savez_compressed(out / f"coordinates_{call:04d}.npz", before=x, after=y)
                record = dict(
                    call=call,
                    version="1.0.0",
                    release_version="1.0.0",
                    frames=receipts,
                    seconds=time.monotonic() - tic,
                    physical_requested=True,
                    sigma=req["sigma"],
                )
                path = out / f"receipt_{call:04d}.json"
                path.write_bytes(orjson.dumps(record, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2))
                output = folder / "transport_output.npy"
                np.save(output, y, allow_pickle=False)
                brief = {
                    **record,
                    "frames": [
                        {k: f[k] for k in ["status", "chosen_heavy_budget_A", "max_move_A", "energy_evaluated", "projection_applied"]}
                        for f in receipts
                    ],
                    "full_receipt": str(path),
                }
                print(orjson.dumps(dict(output_npy=str(output), receipt=brief), option=orjson.OPT_SERIALIZE_NUMPY).decode(), flush=True)
            except BaseException as error:
                failure = dict(
                    status="ERROR",
                    call=call,
                    error=traceback.format_exc(),
                    recoverable=isinstance(error, RuntimeError)
                    and ("INFEASIBLE" in str(error) or str(error) in ("NO_VALID_PHYSICAL_CANDIDATE", "NONFINITE_INITIAL_REAL_ENERGY")),
                    automatic_retry=False,
                )
                (out / f"FAILED_{call:04d}.json").write_text(json.dumps(failure, indent=2))
                print(json.dumps(failure), flush=True)
                raise


if __name__ == "__main__":
    main()
