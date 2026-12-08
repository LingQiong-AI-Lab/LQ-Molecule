# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""Model weight and chemical dictionary resolution (Local directory or Hugging Face Hub)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

DEFAULT_HF_REPO_ID = os.environ.get("LQ_MOLECULE_HF_REPO", "LingQiongAILab/LQ-Molecule")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_physics_dir() -> Path:
    """Return the bundled solver directory in editable and wheel installs."""
    return Path(__file__).resolve().parent / "physics_core"


def resolve_runtime_assets_dir(root: Path | None = None) -> Path:
    """Use checkout assets when present, otherwise bundled package assets."""
    if root is not None and (root / "assets/WINDOW_POLICY.json").is_file():
        return root / "assets"
    return Path(__file__).resolve().parent / "assets"


def resolve_pretrained_dir(pretrained_model_name_or_path: str | Path | None = None) -> Path:
    """Resolve a local directory containing `weights/model.safetensors` (or download from Hugging Face Hub)."""
    repo_id = DEFAULT_HF_REPO_ID
    explicit = pretrained_model_name_or_path
    if explicit is not None:
        p = Path(explicit).expanduser()
        if p.exists() or isinstance(explicit, Path) or str(explicit).startswith(("/", ".", "~")):
            return _require_local_model(p)
        if str(explicit).count("/") != 1:
            raise FileNotFoundError(f"Local model directory does not exist: {p}")
        repo_id = str(explicit)
    elif os.environ.get("LQ_MOLECULE_HOME"):
        return _require_local_model(Path(os.environ["LQ_MOLECULE_HOME"]).expanduser())
    else:
        checkout = resolve_repo_root()
        if (checkout / "weights/model.safetensors").exists() or (checkout / "model.safetensors").exists():
            return _require_local_model(checkout)

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise FileNotFoundError(
            f"Pretrained weights were not found locally (checked {pretrained_model_name_or_path!r} and local checkout), "
            "and `huggingface_hub` is not installed. Run `pip install huggingface-hub` for automatic download from "
            f"Hugging Face Hub ({repo_id}), or place `model.safetensors` under `weights/`."
        ) from exc

    downloaded = Path(snapshot_download(
        repo_id=repo_id,
        revision=os.environ.get("LQ_MOLECULE_HF_REVISION") or None,
        allow_patterns=[
            "weights/config.json", "weights/model.safetensors",
            "assets/ccd/components.v20240608.cif",
            "assets/ccd/components.v20240608.cif.rdkit_mol.pkl",
        ],
    ))
    root = _require_local_model(downloaded)
    if sha256_file(root / "weights/config.json") not in {
        "0b1ab66e0d3124e41345dd363309f511e4ffe2b97a3703dc0a08ebc100ac7330",  # Original release configuration
        "9aef2cd6f60927d4738d7a7c448e73e1876c3438cae47ef9031204bcf76ba849",  # Published weight license
        "13d1d5cd948358d7091c9e54a36b31e8d224a6cc96106018a63df2f6a6844bf9",  # Manuscript display name
    }:
        raise ValueError("Downloaded configuration does not match LQ-Molecule 1.0.0")
    return root


def _require_local_model(root: Path) -> Path:
    for folder in (root / "weights", root):
        if (folder / "model.safetensors").is_file() and (folder / "config.json").is_file():
            return root.resolve()
    raise FileNotFoundError(f"Incomplete local model directory {root}: expected model.safetensors and config.json together")


def resolve_weights_and_ccd(root: Path) -> tuple[Path, Path, Path]:
    """Return `(safetensors_path, config_path, ccd_dir)` from a resolved model root."""
    if (root / "weights/model.safetensors").is_file() and (root / "weights/config.json").is_file():
        st_path = root / "weights/model.safetensors"
        cfg_path = root / "weights/config.json"
    elif (root / "model.safetensors").is_file() and (root / "config.json").is_file():
        st_path = root / "model.safetensors"
        cfg_path = root / "config.json"
    else:
        raise FileNotFoundError(f"Missing `model.safetensors` under {root}")

    ccd_candidates = [
        Path(os.environ["LQ_MOLECULE_CCD_DIR"]) if os.environ.get("LQ_MOLECULE_CCD_DIR") else None,
        root / "assets/ccd",
        resolve_repo_root() / "assets/ccd",
    ]
    for ccd in ccd_candidates:
        if ccd and (ccd / "components.v20240608.cif").is_file():
            return st_path, cfg_path, ccd.resolve()

    return st_path, cfg_path, (root / "assets/ccd")
