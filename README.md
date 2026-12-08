# LQ-Molecule

[![arXiv:2612.11317](https://img.shields.io/badge/arXiv-2612.11317-b31b1b.svg)](https://arxiv.org/abs/2612.11317)
[![Organization](https://img.shields.io/badge/Organization-LingQiong%20AI%20Lab-0A66C2.svg)](https://github.com/LingQiong-AI-Lab)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LingQiongAILab%2FLQ--Molecule-ffcc00.svg)](https://huggingface.co/LingQiongAILab/LQ-Molecule)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Weights: SafeTensors](https://img.shields.io/badge/Weights-SafeTensors-brightgreen.svg)](https://huggingface.co/docs/safetensors)
[![License: Academic Non-Commercial](https://img.shields.io/badge/License-Academic%20Non--Commercial-8A2BE2.svg)](LICENSE)

Predict how a biomolecule moves from a starting structure, reconstruct an earlier conformation from later observations, or sample a path between two known states.

**LQ-Molecule: Modeling all-atom biomolecular dynamics**  
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉  
LingQiong AI Lab, Shanghai Smart Logic Technology, Shanghai, China · † Equal contribution · ✉ [Correspondence](mailto:jason.zhixiang.ren@outlook.com)

[Paper PDF](https://arxiv.org/pdf/2612.11317) · [Benchmarks](#benchmark-results) · [Citation](#citation) · [Model weights](https://huggingface.co/LingQiongAILab/LQ-Molecule) · [Quickstart](#quickstart) · [Use cases](#use-cases) · [Architecture](#architecture-and-extension-points) · [Input contract](INPUTS.md) · [中文](README_CN.md)

<p align="center">
  <a href="assets/ensemble-fidelity-throughput.pdf"><img src="assets/ensemble-fidelity-throughput.png" width="920" alt="Ensemble fidelity across five matched test sets (262 systems) and throughput versus fidelity on a single NVIDIA GPU."></a>
</p>

<details>
<summary>Read the paper abstract</summary>

Advances in biomolecular structure prediction have transformed structural biology, yet understanding the finite-temperature dynamics underlying molecular recognition, conformational transitions and biological function remains a central challenge. Here we introduce **LQ-Molecule**, a non-Markovian generative model of all-atom dynamics for proteins, non-covalent protein–ligand complexes and nucleic acids. Inspired by the history dependence arising from integrating out solvent degrees of freedom, LQ-Molecule incorporates a multiscale memory mechanism into a dual-track spatiotemporal diffusion architecture. Trained on explicit-solvent solute trajectories, LQ-Molecule generates multi-hundred-nanosecond trajectories from a single structure—without external equilibration or user-supplied multiple sequence alignments—or from multi-lag conformations. **Across five matched benchmarks (262 systems), LQ-Molecule achieves state-of-the-art overall performance in conformational distributions, temporal correlations and local geometry relative to leading trajectory, sampling and structure-prediction models.** In a single-GPU benchmark spanning 22 models, LQ-Molecule achieves **over 100-fold acceleration** relative to explicit-solvent enhanced sampling. Generated ensembles also improve agreement with experimental observables over static structures. Beyond forward simulation, unified temporal conditioning enables collective-variable-free transition-pathway generation, sparse trajectory reconstruction and velocity-free retrodiction. Applications to cryptic pockets, transient intermediates, binding kinetics and mutation-dependent functional responses connect biomolecular dynamics with biological function.

</details>

## Benchmark results

The five matched test sets comprise 86 mdCATH proteins, 82 ATLAS proteins, 32 MISATO complexes, 32 PDBbind complexes with reference MD generated for this study, and 30 structured RNAs from RNADynBench. LQ-Molecule ranked first by point estimate on all ten ensemble metrics in Table 1. For the two protein flexibility rankings, the paired 95% bootstrap intervals for the difference from BioKinema included zero.

| Measure | Systems | LQ-Molecule | Reference or comparator |
| --- | ---: | ---: | --- |
| Outputs with a local geometry alert (Fig. 2b) | 262 | **5.32%** | 3.67% in reference MD |
| Median ligand heavy-atom RMWD on PDBbind (Fig. 2e) | 32 | **2.15 Å** | 2.23 Å for BioEmu2 propagation |
| Mean autocorrelation (ACF) area error across the first three reference principal components (Fig. 3b) | 262 | **0.2392** | 0.2519 for BioEmu2 propagation |

For local geometry, each cohort contributed equally after averaging the fraction of flagged outputs across its systems. Of the eight methods with full coverage, LQ-Molecule came closest to reference MD.

Ligand root-mean-Wasserstein distance (RMWD) compares predicted and reference MD distributions of ligand heavy-atom coordinates after alignment of the full complex. Lower values indicate closer agreement. The ACF error is averaged equally across systems.

<details>
<summary>Compare ligand ensembles across methods on MISATO and PDBbind (Fig. 2d,e)</summary>

![Ligand distribution distances and binding-state occupancy errors on 32 MISATO and 32 PDBbind complexes.](assets/ligand-ensembles.png)

</details>

In a separate single-GPU benchmark (Fig. 1d), generating 20 future frames took **2.6 s** with neural sampling alone and **18.9 s** with local relaxation. Backbone Cα RMSF correlations with the 200 ns MD reference were 0.85 and 0.86, respectively. With local relaxation, throughput was **132–585 times** that of the 18–100 ns explicit-water OpenMM GaMD runs.

## Highlights

- **One model for proteins, protein–ligand complexes and structured RNA.** A static structural representation is computed once per rollout window. A temporal backbone uses that representation and a multiscale memory of preceding conformations to predict motion.
- **Three ways to condition on time.** Supply a starting structure for a forward rollout, later coordinate observations for precursor inference, or two endpoints for a 21-frame bridge.
- **Quality-aware protein rollouts.** Optional force-field guidance checks the initial anchor and can retry a window. The trajectory records which frames were accepted, recovered or held so that downstream analyses can account for gaps.

## Quickstart

From the inference source checkout, create the Python 3.11 environment and check the command-line entry point:

```bash
conda env create -f environment.yml
conda activate lq-molecule
lq-molecule-predict --help
```

Alternatively, install via `pip` into an existing environment (`pip install ".[hub]"` for neural inference, or `pip install ".[hub,physics]"` for force-field guided inference; pass `--physics-python /path/to/openmm_env/bin/python` if OpenMM is installed in a separate environment).

For a first CUDA run, supply a trusted packed feature file (`input.pt`) and either a local model directory (`--model-dir` or `LQ_MOLECULE_HOME` containing `weights/model.safetensors`, `weights/config.json` and `assets/ccd/`) or omit `--model-dir` to download and SHA-256-verify weights automatically from [`LingQiongAILab/LQ-Molecule`](https://huggingface.co/LingQiongAILab/LQ-Molecule). See [INPUTS.md](INPUTS.md) for the prepared feature contract; this release does not bundle raw PDB/mmCIF/SMILES preprocessing or example test data. Use a new output directory for each run:

```bash
INPUT_PT=/path/to/input.pt
MODEL_DIR=/path/to/local/model
lq-molecule-predict --model-dir "$MODEL_DIR" --input-pt "$INPUT_PT" \
  --neural-only --future-frames 20 --dt-ns 1.0 --gpu 0 --out-dir outputs/first-run
```

This forward rollout writes the starting frame and 20 predicted frames at 1 ns intervals. Inspect the coordinates and timestamps together:

```python
import numpy as np

with np.load("outputs/first-run/trajectory.npz") as trajectory:
    print(trajectory["positions"].shape)   # (21, observed atoms, 3)
    print(trajectory["time_ns"][[0, -1]])
```

## Use cases

### Predict a ligand-binding pocket opening

In daunomycin-bound LmrR (**3F8F**), the distance across the pocket mouth increased between the 45–68 ns and 215–238 ns windows. The increase in median pocket width between the two windows was **9.7 Å** for LQ-Molecule and **12.8 Å** for reference MD. The shaded intervals mark the two comparison windows alongside representative pocket snapshots. The short guided-run example below requests 40 future frames at 1 ns intervals and uses a packed input, chemistry bundle, force-field parameters and repair mapping.

<p align="center">
  <img src="assets/3f8f.png" width="880" alt="LmrR pocket width over time and matched MD and LQ-Molecule structures at 57, 169 and 224 ns, with daunomycin shown as spheres.">
</p>

```bash
# Workspace layout (tasks/<CASE>.json, inputs/<CASE>/, chemistry/<CASE>/, parameters/<CASE>.npz)
lq-molecule-predict --task-root /path/to/task_root --case <CASE_ID> --gpu 0 --workers 8

# Explicit single-system files
lq-molecule-predict \
  --input-pt /path/to/input.pt \
  --bundle /path/to/chemistry/<CASE_ID> \
  --parameters /path/to/parameters/<CASE_ID>.npz \
  --repair-mapping /path/to/repair_mapping.npz \
  --future-frames 40 --dt-ns 1.0 --seed 101 --gpu 0 \
  --out-dir outputs/guided_case
```

### Measure RNA motion

Across 30 structured RNAs from RNADynBench (Fig. 2f), the mean C1′ RMSF absolute error was **1.25 Å** for LQ-Molecule and **2.97 Å** for BioEmu2 propagation. The mean Wasserstein distance (W₂) in reference principal-component space was **3.70 Å** and **5.09 Å**, respectively.

For **1Y26, chain A**, the multi-lag MSD error was **0.108** for LQ-Molecule and **0.860** for BioEmu2 propagation. The RNA temporal benchmark used a 1 ns interval. The short example below uses 0.5 ns and reads the feature file, canonical coordinates, coordinate mask and bonds from `--rna-case-dir`.

<p align="center">
  <img src="assets/rna.png" width="880" alt="Nucleotide flexibility (C1' RMSF MAE) and ensemble spread (reference PCA W2) across 30 structured RNAs">
</p>

```bash
lq-molecule-predict \
  --rna-case-dir /path/to/rna_case_dir \
  --anchor-frame 0 --future-frames 40 --dt-ns 0.5 --gpu 0 \
  --out-dir outputs/rna_rollout
```

### Reconstruct a binding pocket 20 ns earlier

For **6PI5**, the paper conditions on the anchor and subsequent coordinate observations, withholding the earlier structure. At −20 ns, pocket RMSD was **0.87 Å** and ligand RMSD was **0.61 Å**. The site profile shows the lower error of the two reported retrodiction conditions at each site. Use `--direction backward` with a feature pack carrying the appropriate temporal context:

<p align="center">
  <img src="assets/6pi5.png" width="760" alt="Withheld precursor structure overlay and site-level RMSD profile for 6PI5 at -20 ns">
</p>

```bash
lq-molecule-predict \
  --neural-only --direction backward \
  --input-pt /path/to/input.pt \
  --future-frames 40 --dt-ns 1.0 --gpu 0 \
  --out-dir outputs/backward_rollout
```

### Bridge two experimentally resolved states

For adenylate kinase (**AdK**), **4AKE** and **1AKE** specify the open and closed endpoints. A third crystal structure, **1E4Y**, was withheld to assess the intermediate. With five sampled paths, the reported RMSD to the withheld 1E4Y structure was **0.95 Å** (Fig. 5a). The plot below shows LID and NMP domain angles. Its **0.75 Å** annotation measures the difference between Cα transition paths generated over 1.6, 20 and 200 ns (Fig. 5c and Supplementary Fig. 4a). Use `--direction interpolate` with the starting feature pack and endpoint coordinates in matching atom order:

<p align="center">
  <img src="assets/adk.png" width="840" alt="Adenylate kinase domain arrangement and transition pathways between 4AKE and 1AKE">
</p>

```bash
lq-molecule-predict \
  --direction interpolate \
  --input-pt /path/to/stateA_input.pt \
  --end-xyz /path/to/stateB_coords.npy \
  --dt-ns 0.2 --gpu 0 \
  --out-dir outputs/bridge_A_to_B
```

### Python SDK (`LQMoleculePredictor`)

[CLI examples](examples/quickstart_cli.sh) · [Python SDK example](examples/quickstart_sdk.py)

```python
from lq_molecule import LQMoleculePredictor

predictor = LQMoleculePredictor.from_pretrained("LingQiongAILab/LQ-Molecule", device="cuda:0")

# Forward or backward trajectory rollout
res = predictor.predict_rollout(
    features_or_path="/path/to/input.pt",
    out_dir="outputs/sdk_rollout",
    future_frames=40,
    dt_ns=1.0,
    seed=101,
)

# Two-state pathway bridging (21 frames: [start, 19 inner frames, end])
bridge = predictor.predict_interpolation(
    start_features_or_path="/path/to/stateA_input.pt",
    end_xyz=end_coordinates_np,  # shape (N_atom, 3) in Angstroms
    out_dir="outputs/sdk_bridge",
    dt_ns=0.2,
)

# Segment-safe verification for guided trajectories (or CLI: lq-molecule-predict --score-only ...)
traj = LQMoleculePredictor.load_guided_trajectory("outputs/guided_case/trajectory_guided.npz")
valid_xyz = traj["positions"][traj["prediction_valid_mask"]]
for seg in traj["dynamics_segments"]:
    seg_xyz = traj["positions"][seg]
```

## Reading the outputs

| Output | How to use it |
| :--- | :--- |
| `trajectory.npz` | Read `positions` in ångströms and `time_ns` in nanoseconds. A two-endpoint bridge contains the start, 19 interior frames and the end. |
| `trajectory_guided.npz` | For a guided run, select `prediction_valid_mask` for conformational observables. A held frame repeats the safe anchor. Use `load_guided_trajectory(...)[ "dynamics_segments" ]` (or `--score-only`) for contiguous gap-free time correlations. |
| `RESULT.json` | Check completion status and output paths before passing the trajectory to downstream analysis. |

### Inference, benchmark protocols and input safety

The figures above describe **paper evaluations**. This release provides general-purpose inference: for a single structure without history, the CLI defaults to micro-lag initialization. The manuscript benchmarks used a separate protocol with conditional backward initialization, dataset-specific sampling settings and additional geometry processing; the default command does not reproduce the published benchmark tables, and the benchmark splits and dedicated evaluation pipeline are outside this inference release.

Use trusted input bundles. The loader checks the published weight (`fddb0c55b27e8a1bc3c826f783cca60ae738b6161d328350fb0a0be94aded213`), configuration and chemical dictionary hashes. Model weights are pure `SafeTensors` (`6,228` tensors); the separate RDKit dictionary is a pickle and is verified against its release SHA-256 before decoding. Tensor input files and caches use restricted loading (`weights_only=True`). The inference package never submits sequences to an online MSA service. Set `LQ_MOLECULE_HF_REVISION` to pin a specific Hub tag or commit SHA, or pass `--model-dir` to run completely offline.

## Architecture and extension points

The vendored Protenix and OpenFold code provides the static Pairformer, atom attention, and diffusion backbone primitives. LQ-Molecule extends these components through the following entry points:

| Stage | Code entry | LQ-Molecule contribution |
| :--- | :--- | :--- |
| Observed state and prediction target | [CoreIntegration](src/lq_molecule/model/core.py) | Encodes the current structure, reads observed history and combines physical memory with a horizon-dependent displacement scale. |
| Temporal denoising | [WorldBackbone and CoreDiffusion](src/lq_molecule/model/core.py) | Interleaves gated temporal blocks and memory readers with the backbone. The temporal attention blocks accept a continuous physical-time bias. |
| Coordinate decoding | [TorsionAtomAttentionDecoder](src/lq_molecule/model/core.py) | Runs the native atom transformer and applies the LQ-Molecule torsion head to the coordinate update. |
| Rollout and sampling | [RolloutState and sampler callbacks](src/lq_molecule/sampler_schedules.py) | Selects history for each trajectory and supplies the sampler with noise and optional guidance callbacks for the current request. |
| Force-field guidance and recovery | [Guided rollout](src/lq_molecule/guided_runtime.py) and [CertifiedPhysicsSolver](src/lq_molecule/physics_core/certified_solver.py) | Screens the initial anchor, guides proposals during denoising, and certifies repaired geometry in the backend selected by [solver_factory.py](src/lq_molecule/physics_core/solver_factory.py) under [window_policy.py](src/lq_molecule/physics_core/window_policy.py). |

```text
LQ-Molecule/
├── run_online.py            # Standalone CLI entry point (equivalent to `lq-molecule-predict`)
├── INPUTS.md                # Prepared feature & chemistry bundle contract
├── weights/config.json      # Model architecture & inference configuration (+ weights SHA-256)
├── assets/                  # Window recovery policy, soft-guidance config & README figures
├── src/lq_molecule/         # SDK, model architecture, bundled physics solver & runtime policies
└── examples/                # CLI and Python SDK quickstart scripts
```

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

## License and acknowledgments

The inference code is distributed under the [academic research license](LICENSE). The [model weights on Hugging Face](https://huggingface.co/LingQiongAILab/LQ-Molecule) are released under [CC BY-NC-SA 4.0](https://huggingface.co/LingQiongAILab/LQ-Molecule/blob/main/LICENSE). We acknowledge Protenix and OpenFold for structural modeling primitives, TorchMD-Net for equivariant graph components, and the OpenMM and OpenFF communities for the molecular mechanics tools used by the guidance pipeline. Bundled third-party components retain their upstream terms; see the [third-party notices](NOTICE).
