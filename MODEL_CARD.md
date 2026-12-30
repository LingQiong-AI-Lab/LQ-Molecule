# LQ-Molecule 1.0.0 Model Card

**LQ-Molecule** (developed by **LingQiong AI Lab**) is a unified all-atom biomolecular dynamics diffusion model supporting **apo proteins, protein–ligand complexes, and RNA**, paired with **online force-field guidance, transactional window recovery, and segment-safe kinetic evaluation**.

**LQ-Molecule: Modeling all-atom biomolecular dynamics**  
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉  
LingQiong AI Lab, Shanghai Smart Logic Technology, Shanghai, China · † Equal contribution · ✉ [Correspondence](mailto:jason.zhixiang.ren@outlook.com)

[![Graphical abstract showing ensemble fidelity across five matched benchmarks and throughput on one NVIDIA GPU.](assets/ensemble-fidelity-throughput.png)](assets/ensemble-fidelity-throughput.pdf)

[Paper on arXiv](https://arxiv.org/abs/2612.11317) · [PDF](https://arxiv.org/pdf/2612.11317)

## Inference scope

The examples demonstrate inference with the released weights. They do not reproduce the paper’s benchmark tables.

Use trusted input files. The loader verifies the model weights and chemical dictionaries. For offline use, point `--model-dir` to a local model directory.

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

The [examples](https://github.com/LingQiong-AI-Lab/LQ-Molecule/tree/main/examples) prepare neural inputs from PDB or mmCIF. Prepare force-field bundles separately. See the [input formats](https://github.com/LingQiong-AI-Lab/LQ-Molecule/blob/main/INPUTS.md).

## Quick Usage

Install the package and set `MODEL_DIR` using the [quickstart](https://github.com/LingQiong-AI-Lab/LQ-Molecule#quickstart). Run this RNA example from the code repository root:

```bash
python examples/prepare_rna.py examples/rna.cif --model-dir "$MODEL_DIR" --out rna.pt
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt rna.pt \
  --out-dir outputs/rna --future-frames 1 --dt-ns 0.5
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
