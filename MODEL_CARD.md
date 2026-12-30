# LQ-Molecule 1.0.0 Model Card

**LQ-Molecule** (developed by **LingQiong AI Lab**) is a unified all-atom biomolecular dynamics diffusion model supporting **apo proteins, protein–ligand complexes, and RNA**, paired with **online force-field guidance, transactional window recovery, and segment-safe kinetic evaluation**.

**LQ-Molecule: Modeling all-atom biomolecular dynamics**  
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉  
LingQiong AI Lab, Shanghai Smart Logic Technology, Shanghai, China · † Equal contribution · ✉ [Correspondence](mailto:jason.zhixiang.ren@outlook.com)

[![Graphical abstract showing ensemble fidelity across five matched benchmarks and throughput on one NVIDIA GPU.](assets/ensemble-fidelity-throughput.png)](assets/ensemble-fidelity-throughput.pdf)

[Paper on arXiv](https://arxiv.org/abs/2612.11317) · [PDF](https://arxiv.org/pdf/2612.11317)

## Abstract

Advances in biomolecular structure prediction have transformed structural biology, yet understanding the finite-temperature dynamics underlying molecular recognition, conformational transitions and biological function remains a central challenge. Here we introduce **LQ-Molecule**, a non-Markovian generative model of all-atom dynamics for proteins, non-covalent protein–ligand complexes and nucleic acids. Inspired by the history dependence arising from integrating out solvent degrees of freedom, LQ-Molecule incorporates a multiscale memory mechanism into a dual-track spatiotemporal diffusion architecture. Trained on explicit-solvent solute trajectories, LQ-Molecule generates multi-hundred-nanosecond trajectories from a single structure—without external equilibration or user-supplied multiple sequence alignments—or from multi-lag conformations. **Across five matched benchmarks (262 systems), LQ-Molecule achieves state-of-the-art overall performance in conformational distributions, temporal correlations and local geometry relative to leading trajectory, sampling and structure-prediction models.** In a single-GPU benchmark spanning 22 models, LQ-Molecule achieves **over 100-fold acceleration** relative to explicit-solvent enhanced sampling. Generated ensembles also improve agreement with experimental observables over static structures. Beyond forward simulation, unified temporal conditioning enables collective-variable-free transition-pathway generation, sparse trajectory reconstruction and velocity-free retrodiction. Applications to cryptic pockets, transient intermediates, binding kinetics and mutation-dependent functional responses connect biomolecular dynamics with biological function.

---

## Inference and benchmark protocols

This release provides general-purpose inference. With a single structure and no history, the default uses micro-lag initialization. The manuscript benchmarks used a separate protocol with conditional backward initialization, dataset-specific sampling settings and additional geometry processing. The default command does not reproduce the manuscript benchmark tables. This package contains neither the benchmark splits nor the dedicated evaluation pipeline.

## Input and download safety

Use trusted input bundles. The loader checks the published weight and chemical dictionary hashes. The weights are SafeTensors. The separate RDKit dictionary is a pickle and is verified before decoding. Tensor input files and caches use restricted loading. For a legacy input containing custom Python objects, convert it to a plain tensor dictionary in a trusted environment. The inference package does not submit sequences to an online MSA service. To run offline, provide a local model directory.

## Model Summary

- **Developed by:** LingQiong AI Lab
- **Code Repository:** [`https://github.com/LingQiong-AI-Lab/LQ-Molecule`](https://github.com/LingQiong-AI-Lab/LQ-Molecule)
- **Architecture:** `LQ-Molecule` (SE(3)-equivariant all-atom geometric encoder + 32-layer spatiotemporal diffusion transformer + adaptive 6-slot fast–slow non-Markovian memory pool + signed kinematic velocity adapter + local rigid-frame torsion decoder)
- **Weights Format:** Pure `SafeTensors` (`weights/model.safetensors`, `6,228` tensors, `2.23 GB`, tensor weights only)
- **Weights SHA-256:** `fddb0c55b27e8a1bc3c826f783cca60ae738b6161d328350fb0a0be94aded213`
- **Supported Biomolecules:** Single/multi-chain proteins, protein–small-molecule complexes, and RNA
- **Supported Inference Modes:** Forward trajectory rollout (`forward`), time-reversed retrodiction (`backward`), and endpoint-anchored two-state pathway bridging (`interpolate`)
- **License:** [CC BY-NC-SA 4.0](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/LICENSE) (model weights and original materials in this repository). Bundled third-party components keep their upstream licenses. See [NOTICE](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/NOTICE)

---

## Implementation

LQ-Molecule uses vendored Protenix and OpenFold backbone components. Its
extensions encode dynamic state and history, condition denoising on physical
time, decode torsional coordinate updates, and provide optional force-field
guidance and window recovery.

## Repository Contents

```text
LQ-Molecule/
├── README.md                                  # Hugging Face Model Card
├── LICENSE                                    # Model repository license (CC BY-NC-SA 4.0)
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

The commands below require preprocessed `input.pt` model features. Force-field guidance additionally requires a verified chemistry bundle, soft-guidance parameters and atom mapping for the same system. The [examples](https://github.com/LingQiong-AI-Lab/LQ-Molecule/tree/main/examples) prepare neural inputs from PDB or mmCIF. Prepare force-field bundles separately. See the [input formats](https://github.com/LingQiong-AI-Lab/LQ-Molecule/blob/main/INPUTS.md).

## Quick Usage

The examples below require the companion inference package. Clone the [code repository](https://github.com/LingQiong-AI-Lab/LQ-Molecule) and install it from the checkout with `pip install ".[hub]"`. For force-field guidance, use `pip install ".[hub,physics]"` and the [environment instructions](https://github.com/LingQiong-AI-Lab/LQ-Molecule#quickstart).

```python
from lq_molecule import LQMoleculePredictor

predictor = LQMoleculePredictor.from_pretrained("LingQiongAILab/LQ-Molecule", device="cuda:0")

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

## License and scope

The pretrained weights and original materials in this repository are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). You may share and adapt them for noncommercial purposes with appropriate attribution. Indicate changes and share adaptations under the same or a compatible license. See the [full license](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/LICENSE) for details.

The companion code is licensed separately. Third-party materials, including the wwPDB Chemical Component Dictionary, retain their upstream terms. See [NOTICE](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/NOTICE).

- **Release Scope:** Pretrained weights, inference configuration and chemical dictionaries.

---

## Citation

```bibtex
@misc{wang2026lqmolecule,
  author = {Wang, Yi and Zeng, Xincheng and Yuan, Sihao and Li, Shimian and Zhao, Tianyu and Han, Yilin and Ren, Zhixiang},
  title  = {{LQ-Molecule}: Modeling all-atom biomolecular dynamics},
  year   = {2026},
  eprint = {2612.11317},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.BM},
  doi    = {10.48550/arXiv.2612.11317},
  url    = {https://arxiv.org/abs/2612.11317}
}
```
