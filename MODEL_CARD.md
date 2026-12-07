---
license: other
license_name: lq-molecule-academic-noncommercial-1.0
license_link: LICENSE
library_name: lq-molecule
pipeline_tag: other
tags:
  - biology
  - chemistry
  - molecular-dynamics
  - protein-ligand
  - rna
  - state-bridging
  - diffusion
  - safetensors
---

# LQ-molecule 1.0.0 Model Card

**LQ-molecule** (developed by **LingQiong AI Lab**) is a unified all-atom biomolecular dynamics diffusion model supporting **apo proteins, protein–ligand complexes, and RNA**, paired with **online force-field guidance, transactional window recovery, and segment-safe kinetic evaluation**.

**LQ-Molecule: Modeling all-atom biomolecular dynamics**  
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉  
LingQiong AI Lab · † Equal contribution · ✉ [Correspondence](mailto:jason.zhixiang.ren@outlook.com)

---

## Inference and benchmark protocols

This release provides general-purpose inference. With a single structure and no history, the default uses micro-lag initialization. The manuscript benchmarks used a separate protocol with conditional backward initialization, dataset-specific sampling settings and additional geometry processing. The default command does not reproduce the published benchmark tables. This package contains neither the benchmark splits nor the dedicated evaluation pipeline.

## Input and download safety

Use trusted input bundles. The loader checks the published weight and chemical dictionary hashes. The weights are SafeTensors. The separate RDKit dictionary is a pickle and is verified before decoding. Tensor input files and caches use restricted loading. For a legacy input containing custom Python objects, convert it to a plain tensor dictionary in a trusted environment. The inference package does not submit sequences to an online MSA service. To run offline, provide a local model directory.

## Model Summary

- **Developed by:** LingQiong AI Lab
- **Code Repository:** [`https://github.com/LingQiong-AI-Lab/LQ-Molecule`](https://github.com/LingQiong-AI-Lab/LQ-Molecule)
- **Architecture:** `LQ-molecule` (SE(3)-equivariant all-atom geometric encoder + 32-layer spatiotemporal diffusion transformer + adaptive 6-slot fast–slow non-Markovian memory pool + signed kinematic velocity adapter + local rigid-frame torsion decoder)
- **Weights Format:** Pure `SafeTensors` (`weights/model.safetensors`, `6,228` tensors, `2.23 GB`, tensor weights only)
- **Weights SHA-256:** `fddb0c55b27e8a1bc3c826f783cca60ae738b6161d328350fb0a0be94aded213`
- **Supported Biomolecules:** Single/multi-chain proteins, protein–small-molecule complexes, and RNA
- **Supported Inference Modes:** Forward trajectory rollout (`forward`), time-reversed retrodiction (`backward`), and endpoint-anchored two-state pathway bridging (`interpolate`)
- **License:** [LQ-molecule Non-Commercial Academic Research License v1.0](LICENSE) (original code and model weights). Bundled third-party components keep their upstream licenses. See [NOTICE](NOTICE)

---

## Implementation

LQ-molecule uses vendored Protenix and OpenFold backbone components. Its
extensions encode dynamic state and history, condition denoising on physical
time, decode torsional coordinate updates, and provide optional force-field
guidance and window recovery. See the [architecture and code entry points](https://github.com/LingQiong-AI-Lab/LQ-Molecule#architecture-and-extension-points).

## Repository Contents

```text
LQ-molecule/
├── README.md                                  # Hugging Face Model Card
├── LICENSE                                    # LQ-molecule Non-Commercial Academic Research License v1.0
├── NOTICE                                     # Third-party attributions
├── CITATION.cff                               # Citation metadata
├── config.json                                # Root model configuration
├── weights/
│   ├── model.safetensors                      # Pretrained weights (6,228 tensors, SafeTensors)
│   └── config.json                            # Architecture & inference configuration
└── assets/
    ├── WINDOW_POLICY.json                         # Window recovery & timeout policy
    ├── GUIDE_CONFIG.json                      # Late-denoising soft guidance settings
    └── ccd/
        ├── components.v20240608.cif           # Chemical Component Dictionary
        └── components.v20240608.cif.rdkit_mol.pkl
```

---

## Prepared inputs

The commands below require preprocessed `input.pt` model features. Force-field guidance additionally requires a verified chemistry bundle, soft-guidance parameters and atom mapping for the same system. This release does not include a raw-structure preprocessing or force-field bundle generator; see the companion code repository [INPUTS.md](https://github.com/LingQiong-AI-Lab/LQ-Molecule/blob/main/INPUTS.md).

## Quick Usage

Clone the [LQ-Molecule inference code](https://github.com/LingQiong-AI-Lab/LQ-Molecule) and install it from the checkout:

```bash
git clone https://github.com/LingQiong-AI-Lab/LQ-Molecule.git
cd LQ-Molecule
pip install ".[hub]"
```

For force-field guided inference, install `pip install ".[hub,physics]"` and prepare a Python environment with OpenMM, NumPy, SciPy, PyTorch, and Numba. The checkout includes `environment.yml` for Conda installation. If OpenMM runs in a separate environment, pass `--physics-python /path/to/openmm_env/bin/python` to the CLI.

The inference package downloads and verifies the weights from this Hugging Face model repository:

```python
from lq_molecule import LQMoleculePredictor

predictor = LQMoleculePredictor.from_pretrained("LingQiong-Lab/LQ-molecule", device="cuda:0")

# 1. Forward trajectory rollout
res = predictor.predict_rollout(
    features_or_path="/path/to/input.pt",
    out_dir="outputs/rollout",
    future_frames=40,
    dt_ns=1.0,
    seed=101,
)

# 2. Two-state pathway bridging (interpolation)
bridge = predictor.predict_interpolation(
    start_features_or_path="/path/to/stateA_input.pt",
    end_xyz=stateB_coordinates_np,  # (N_atom, 3) in Angstroms
    out_dir="outputs/bridge",
    dt_ns=0.2,
)
```

Or via the command-line interface:

```bash
# Force-field guided protein / protein-ligand rollout
lq-molecule-predict --task-root /path/to/task_root --case <CASE_ID> --gpu 0 --workers 8

# All-atom RNA rollout
lq-molecule-predict --rna-case-dir /path/to/rna_case_dir --future-frames 40 --dt-ns 0.5 --gpu 0 --out-dir outputs/rna
```

---

## Intended Use, License & Restrictions

- **Permitted Use:** Non-commercial academic, educational, and scientific research on biomolecular conformational ensembles, state bridging, binding-pocket dynamics, and RNA dynamics at accredited academic and non-profit research institutions.
- **Prohibited Use:** Commercial drug discovery, CRO/consulting services, paid API/SaaS hosting, commercial model distillation, or any for-profit corporate use without a separate prior written commercial license from **LingQiong AI Lab**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms.
- **Release Scope:** Pretrained weights, inference configuration and chemical dictionaries.

---

## Citation

```bibtex
@misc{wang2026lqmolecule,
  author = {Wang, Yi and Zeng, Xincheng and Yuan, Sihao and Li, Shimian and Zhao, Tianyu and Han, Yilin and Ren, Zhixiang},
  title  = {{LQ-Molecule}: Modeling all-atom biomolecular dynamics},
  year   = {2026},
  note   = {Manuscript}
}
```
