# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""Model loader and runtime environment setup for LQ-molecule."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

from ..hub import resolve_pretrained_dir, resolve_repo_root, resolve_weights_and_ccd
from ..integrity import CIF_SHA256, RDKIT_SHA256, WEIGHT_SHA256, verify_file
from ..safetensors_io import load_safetensors


def resolve_release_root(explicit_root: str | Path | None = None) -> Path:
    if explicit_root is not None and Path(explicit_root).exists():
        return Path(explicit_root).resolve()
    env_root = os.environ.get("LQ_MOLECULE_HOME")
    if env_root and Path(env_root).exists():
        return Path(env_root).resolve()
    return resolve_repo_root()


def _ensure_vendor_path(ccd_dir: Path) -> None:
    vendor_dir = str((Path(__file__).resolve().parents[1] / "_vendor").resolve())
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    if (ccd_dir / "components.v20240608.cif").is_file():
        os.environ.setdefault("LQ_MOLECULE_CCD_CIF", str(ccd_dir / "components.v20240608.cif"))
    if (ccd_dir / "components.v20240608.cif.rdkit_mol.pkl").is_file():
        os.environ.setdefault("LQ_MOLECULE_CCD_RDKIT_PKL", str(ccd_dir / "components.v20240608.cif.rdkit_mol.pkl"))

    try:
        from biotite.structure.io.pdbx import convert as _pdbx_convert

        if not hasattr(_pdbx_convert, "PDBX_COVALENT_TYPES"):
            _pdbx_convert.PDBX_COVALENT_TYPES = ["covale", "disulf", "metalc"]
    except ImportError:
        pass


def load_pretrained_model(
    pretrained_model_name_or_path: str | Path | None = None,
    device: str = "cuda:0",
    deterministic: bool = True,
    verify_sha256: bool = True,
):
    """Instantiates LQ-molecule from `config.json` and loads `model.safetensors` (local or Hugging Face Hub)."""
    root = resolve_pretrained_dir(pretrained_model_name_or_path)
    st_path, cfg_path, ccd_dir = resolve_weights_and_ccd(root)

    _ensure_vendor_path(ccd_dir)
    if deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if verify_sha256:
        if config.get("weights_sha256") != WEIGHT_SHA256:
            raise ValueError("Expected the LQ-molecule 1.0.0 weight digest")
        verify_file(st_path, WEIGHT_SHA256)
    for key, digest in (("LQ_MOLECULE_CCD_CIF", CIF_SHA256), ("LQ_MOLECULE_CCD_RDKIT_PKL", RDKIT_SHA256)):
        if os.environ.get(key):
            verify_file(os.environ[key], digest)

    from .core import UnifiedWorldModel

    model = UnifiedWorldModel(config)
    state_dict = load_safetensors(st_path, device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, config


load_unified_model = load_pretrained_model
