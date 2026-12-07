# LQ-Molecule

[![Organization](https://img.shields.io/badge/Organization-LingQiong%20AI%20Lab-0A66C2.svg)](https://github.com/LingQiong-AI-Lab)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LingQiong--Lab%2FLQ--molecule-ffcc00.svg)](https://huggingface.co/LingQiong-Lab/LQ-molecule)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Weights: SafeTensors](https://img.shields.io/badge/Weights-SafeTensors-brightgreen.svg)](https://huggingface.co/docs/safetensors)
[![License: Academic Non-Commercial](https://img.shields.io/badge/License-Academic%20Non--Commercial-8A2BE2.svg)](LICENSE)

Predict how a biomolecule moves from a starting structure, reconstruct an earlier conformation from later observations, or sample a path between two known states.

**LQ-Molecule: Modeling all-atom biomolecular dynamics**  
Yi Wang†, Xincheng Zeng†, Sihao Yuan, Shimian Li, Tianyu Zhao, Yilin Han, Zhixiang Ren✉  
LingQiong AI Lab · † Equal contribution · ✉ [Correspondence](mailto:jason.zhixiang.ren@outlook.com)

[Paper](#citation) · [Model weights](https://huggingface.co/LingQiong-Lab/LQ-molecule) · [Quickstart](#quickstart) · [Use cases](#use-cases) · [Architecture](#architecture-and-extension-points) · [Input contract](INPUTS.md) · [中文](README_CN.md)

<p align="center">
  <a href="assets/ensemble-fidelity-throughput.png"><img src="assets/ensemble-fidelity-throughput.png" width="920" alt="Ensemble fidelity across five matched test sets (262 systems) and throughput versus fidelity on a single NVIDIA GPU."></a>
</p>

<details>
<summary>Read the paper abstract</summary>

Advances in biomolecular structure prediction have transformed structural biology, yet understanding the finite-temperature dynamics underlying molecular recognition, conformational transitions and biological function remains a central challenge. Here we introduce LQ-Molecule, a unified non-Markovian generative model for all-atom biomolecular dynamics across proteins, non-covalent protein–ligand complexes and structured RNAs. Motivated by the history dependence that arises when solvent degrees of freedom are integrated out, LQ-Molecule incorporates a multiscale memory mechanism into a dual-track spatiotemporal diffusion architecture trained on solute trajectories from explicit-solvent molecular dynamics simulations. Starting from a single structure—without external equilibration or multiple sequence alignments—or from multi-lag conformations, LQ-Molecule generates trajectories spanning hundreds of nanoseconds at substantially reduced computational cost, reproducing key features of reference conformational distributions, local geometry and temporal correlations while improving agreement with selected experimental observables relative to static structures. Beyond forward trajectory generation, LQ-Molecule enables conformational transition-pathway generation without predefined collective variables, reconstruction of sparsely sampled trajectories, and inference of earlier conformations from subsequent coordinate observations without velocity inputs. We further demonstrate applications in exploring cryptic binding pockets, resolving candidate transient intermediates and kinetic readouts, and characterizing mutation-dependent conformational responses associated with drug resistance and protein function. By unifying trajectory generation and reconstruction, LQ-Molecule provides a general framework for connecting biomolecular dynamics to biological function.

</details>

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

For a first CUDA run, supply a trusted packed feature file (`input.pt`) and either a local model directory (`--model-dir` or `LQ_MOLECULE_HOME` containing `weights/model.safetensors`, `weights/config.json` and `assets/ccd/`) or omit `--model-dir` to download and SHA-256-verify weights automatically from [`LingQiong-Lab/LQ-molecule`](https://huggingface.co/LingQiong-Lab/LQ-molecule). See [INPUTS.md](INPUTS.md) for the prepared feature contract; this release does not bundle raw PDB/mmCIF/SMILES preprocessing or example test data. Use a new output directory for each run:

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

In daunomycin-bound LmrR (**3F8F**), the distance across the pocket mouth increased between the 45–68 ns and 215–238 ns windows. The median opening was **9.7 Å** in the model trajectory and **12.8 Å** in reference MD. The shaded intervals mark the two comparison windows alongside representative pocket snapshots. For guided inference on your own complex, supply the packed input, chemistry bundle, force-field parameters and repair mapping:

<p align="center">
  <img src="assets/3f8f.png" width="880" alt="Pocket opening trajectory and representative conformational snapshots for daunomycin-bound LmrR (3F8F)">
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

For structured RNA **1Y26, chain A**, LQ-Molecule had an MSD error of **0.108**, compared with **0.860** for BioEmu-2 propagation against the same MD reference. This case-level readout measures displacement over time. The paper separately reports nucleotide flexibility and ensemble spread across 30 structured RNAs in Fig. 2f (shown below, including 1Y26). Use `--rna-case-dir` with the feature file, canonical coordinates, coordinate mask and bonds:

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

For adenylate kinase (**AdK**), **4AKE** and **1AKE** specify the open and closed endpoints. A third crystal structure, **1E4Y**, was withheld to assess the intermediate. The paper reports **0.95 Å RMSD** to that intermediate at a five-path sampling budget (down to **0.75 Å** across physical horizons). The plot follows the mean path in LID and NMP domain angles. Use `--direction interpolate` with the starting feature pack and endpoint coordinates in matching atom order:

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

predictor = LQMoleculePredictor.from_pretrained("LingQiong-Lab/LQ-molecule", device="cuda:0")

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
LQ-molecule/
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
  note   = {Manuscript}
}
```

## License and acknowledgments

Original **LQ-Molecule** inference code and pretrained model weights are released for **Non-Commercial Academic Research** under the [LQ-molecule Non-Commercial Academic Research License v1.0](LICENSE). We acknowledge Protenix and OpenFold for structural modeling primitives, TorchMD-Net for equivariant graph components, and the OpenMM and OpenFF communities for the molecular mechanics tools used by the guidance pipeline. Bundled third-party components retain their upstream terms; see the [third-party notices](NOTICE).
