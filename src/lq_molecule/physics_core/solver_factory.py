import json
import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent


def create(bundle):
    import torch

    torch.set_num_threads(1)
    meta = json.loads((Path(bundle) / "metadata.json").read_text())
    kind = meta.get("repair_runtime")
    is_protein_only = (
        bool(meta.get("protein_only_verified"))
        or (kind == "protein")
        or (meta.get("ligand_forcefield") is None and kind is None)
    )
    if kind == "protein_phospho":
        runtime = R / "runtimes/runtime_phospho"
    elif is_protein_only:
        runtime = R / "runtimes/runtime_protein"
    else:
        runtime = R / "runtimes/runtime_complex"

    sys.path[:0] = [str(R), str(R / "runtimes/common"), str(runtime)]
    from cap_completion import CapCompletion
    from certified_solver import CertifiedPhysicsSolver
    from fast_angle import install_angle_kernel
    from fast_coupled import cross3, scatter_add
    from fast_geometry import install_clash_lookup

    scatter_add(np.zeros((1, 3)), np.zeros(1, dtype=int), np.zeros((1, 3)))
    cross3(np.zeros((1, 3)), np.zeros((1, 3)))
    cert = CertifiedPhysicsSolver(str(bundle))
    install_clash_lookup(cert.geometry)
    install_angle_kernel(cert.geometry)
    initial = cert.data["reference_A"][cert.heavy].copy()
    cert.objective(initial, initial, 2.0)
    cap = CapCompletion(bundle) if (Path(bundle) / "cap_completion.json").exists() else None
    return cert, cap
