# Inference inputs

## Neural inference

Use the [preparation scripts](examples/README.md) to convert a PDB or mmCIF structure to `input.pt`. Run from the repository root with a local model directory containing `weights/` and `assets/ccd/`.

```bash
MODEL_DIR=/path/to/local/model
python examples/prepare_rna.py examples/rna.cif --model-dir "$MODEL_DIR" --out input.pt
```

Pass a trusted file to `--input-pt`. Use `--dt-ns 0.5` for the RNA example and `--dt-ns 1` for the protein and complex examples. See the [quickstart](README.md#quickstart) for the prediction command.

## Force-field guided inference

The following inputs must describe the same atom ordering and chemical system:

- `--input-pt`: the prepared model features above.
- `--bundle`: a directory containing `metadata.json`, `topology.npz` and `complex.xml`. The metadata must document verified atom mapping and charges; the selected OpenMM force-field runtime also checks its force-field identity. `topology.npz` contains atomic numbers, reference coordinates, bonds and heavy-atom indices. The serialized OpenMM system must be nonperiodic and match those coordinates.
- `--parameters`: a NumPy `.npz` file with soft-guidance geometry parameters (bond, angle, chirality, peptide and interaction-radius arrays) for that atom ordering.
- `--repair-mapping`: a NumPy `.npz` file containing a `perm` integer permutation from observed heavy atoms to the chemistry bundle's heavy-atom order. The CLI rejects a non-permutation or atom-count mismatch.
- `--anchor-npz`: optional initial-anchor metadata.

Prepare the force-field bundle, parameters and atom mapping separately for the same system.

The `--physics-python` interpreter used for guided inference must have OpenMM, NumPy, SciPy, PyTorch and Numba installed. The Conda environment includes them; if you use a separate OpenMM environment, install these dependencies there as well.
